#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace wizza::runtime {

// Fast GPU-side BF16 -> GGML Q8_0 (34B / 32 elems) converter.
// 1 warp per 32-element block, 4 warps/CTA -> quantizes 600 MiB in ~2 ms instead of 7-10s on CPU!
__global__ void k_bf16_to_q8_0(const uint16_t *__restrict__ src, uint8_t *__restrict__ dst,
                               size_t n_blocks, int *__restrict__ bad_flag) {
    const size_t blk = size_t(blockIdx.x) * 4u + size_t(threadIdx.x >> 5);
    if (blk >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const uint16_t raw = src[blk * 32u + size_t(lane)];
    const float v = __uint_as_float(uint32_t(raw) << 16);
    if (!isfinite(v)) atomicOr(bad_flag, 1);
    float peak = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, off));
    }
    const float d = peak * (1.0f / 127.0f);
    if (lane == 0 && (d > 65504.0f || (peak > 0.0f && d < 5.97e-8f))) {
        atomicOr(bad_flag, 1);
    }
    uint8_t *out = dst + blk * 34u;
    if (lane == 0) {
        half hd = __float2half(d);
        uint16_t hbits = __half_as_ushort(hd);
        out[0] = uint8_t(hbits & 0xFFu);
        out[1] = uint8_t(hbits >> 8);
    }
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int qi = (d > 0.0f) ? int(roundf(v * inv_d)) : 0;
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    out[2 + lane] = uint8_t(int8_t(qi));
}

// Only the four BF16 HC projections per block are eligible. Repack on
// upload without changing the GGUF, on-disk pack or original source offsets.
struct HcUpload {
    struct Block { size_t src, bytes, dst; bool q8; };
    std::vector<Block> plan;
    std::unordered_map<size_t, Block> by_offset;
    size_t bytes = 0;

    template<class Pack> size_t layout(const Pack &p) {
        const auto *flag = getenv("WIZZA_HC_Q8");
        // Default ON (GPU-side k_bf16_to_q8_0 takes ~2 ms at load, saves 300-560 MiB VRAM for hot experts,
        // and passes JSON64 64/64 on both Qwen4 & Flash Next). Disable via WIZZA_HC_Q8=0.
        if (flag && strcmp(flag, "0") == 0) return p.pool_bytes;
        std::vector<Block> sorted;
        for (auto &kv : p.dense_map) {
            const auto &entry = kv.second;
            if (entry.ggml_type < 0 || !entry.nbytes) continue;
            const std::string &key = kv.first;
            bool project = entry.ggml_type == 30 && entry.cols % 32 == 0 &&
                entry.nbytes == size_t(entry.cols) * entry.rows * 2 && key.compare(0, 4, "blk.") == 0 &&
                (key.find(".hc_attn_up.") != key.npos || key.find(".hc_attn_down.") != key.npos ||
                 key.find(".hc_ffn_up.") != key.npos || key.find(".hc_ffn_down.") != key.npos);
            sorted.push_back({size_t(entry.off), size_t(entry.nbytes), 0, project});
        }
        std::sort(sorted.begin(), sorted.end(), [](auto a, auto b) { return a.src < b.src; });
        size_t end = 0, needed = 0;
        for (auto &b : sorted) {
            if (b.src < end || b.src > p.pool_bytes || b.bytes > p.pool_bytes - b.src) return p.pool_bytes;
            end = b.src + b.bytes;
            b.dst = needed = (needed + 255) & ~size_t(255);
            needed += b.q8 ? (b.bytes / 64u) * 34u : b.bytes;
        }
        if (!needed || needed >= p.pool_bytes) return p.pool_bytes;
        plan.swap(sorted);
        for (auto b : plan) by_offset.emplace(b.src, b);
        return bytes = needed;
    }

    size_t offset(size_t off, int *ty = nullptr) const {
        if (plan.empty()) return off;
        const auto &b = by_offset.at(off);
        if (b.q8 && ty) *ty = 8;
        return b.dst;
    }

    bool upload(uint8_t *dst, const uint8_t *src, size_t size) const {
        if (plan.empty()) return cudaMemcpy(dst, src, size, cudaMemcpyHostToDevice) == cudaSuccess;
        // GPU-side quantization path: stage BF16 blocks through one small reusable scratch buffer (~8-16 MiB).
        size_t max_q8_src = 0;
        for (const auto &b : plan) {
            if (b.q8 && b.bytes > max_q8_src) max_q8_src = b.bytes;
        }
        uint16_t *d_tmp = nullptr;
        int *d_bad = nullptr;
        bool gpu_ok = (max_q8_src > 0 &&
                       cudaMalloc(&d_tmp, max_q8_src) == cudaSuccess &&
                       cudaMalloc(&d_bad, sizeof(int)) == cudaSuccess &&
                       cudaMemset(d_bad, 0, sizeof(int)) == cudaSuccess);
        if (!gpu_ok) {
            if (d_tmp) cudaFree(d_tmp);
            if (d_bad) cudaFree(d_bad);
            cudaGetLastError();
            d_tmp = nullptr; d_bad = nullptr;
        }

        bool ok = true;
        std::vector<uint8_t> buf;
        size_t idx = 0;
        while (idx < plan.size() && ok) {
            const auto &b = plan[idx];
            if (!b.q8) {
                // Coalesce contiguous non-Q8 runs whose src/dst deltas stay equal!
                size_t run_end = b.src + b.bytes;
                size_t dst_end = b.dst + b.bytes;
                size_t j = idx + 1;
                while (j < plan.size() && !plan[j].q8 &&
                       plan[j].src - b.src == plan[j].dst - b.dst &&
                       plan[j].src - run_end <= 4096u) {
                    run_end = plan[j].src + plan[j].bytes;
                    dst_end = plan[j].dst + plan[j].bytes;
                    ++j;
                }
                const size_t copy_bytes = dst_end - b.dst;
                if (cudaMemcpyAsync(dst + b.dst, src + b.src, copy_bytes, cudaMemcpyHostToDevice, 0) != cudaSuccess) {
                    ok = false;
                }
                idx = j;
                continue;
            }
            if (d_tmp && d_bad) {
                const size_t n_blocks = b.bytes / 64u;
                if (cudaMemcpyAsync(d_tmp, src + b.src, b.bytes, cudaMemcpyHostToDevice, 0) != cudaSuccess) {
                    ok = false;
                    break;
                }
                const unsigned grid = static_cast<unsigned>((n_blocks + 3u) / 4u);
                k_bf16_to_q8_0<<<grid, 128, 0, 0>>>(d_tmp, dst + b.dst, n_blocks, d_bad);
                if (cudaGetLastError() != cudaSuccess) {
                    ok = false;
                    break;
                }
            } else {
                // Host fallback if GPU scratch malloc failed
                const uint8_t *data = src + b.src;
                size_t n = (b.bytes / 64u) * 34u;
                buf.resize(n);
                for (size_t i = 0; i < b.bytes / 64u; ++i) {
                    float a[32], peak = 0;
                    for (int j = 0; j < 32; ++j) {
                        uint16_t raw = uint16_t(data[i * 64u + j * 2] | (unsigned(data[i * 64u + j * 2 + 1]) << 8));
                        uint32_t u = uint32_t(raw) << 16;
                        memcpy(&a[j], &u, 4);
                        if (!std::isfinite(a[j])) { ok = false; break; }
                        peak = std::max(peak, fabsf(a[j]));
                    }
                    if (!ok) break;
                    float d = peak / 127.f;
                    if (d > 65504.f || (peak && d < 5.97e-8f)) { ok = false; break; }
                    half hd = __float2half(d);
                    memcpy(buf.data() + 34u * i, &hd, 2);
                    for (int j = 0; j < 32; ++j) {
                        int qi = d ? int(std::round(a[j] / d)) : 0;
                        if (qi > 127) qi = 127;
                        if (qi < -127) qi = -127;
                        buf[34u * i + 2 + j] = uint8_t(int8_t(qi));
                    }
                }
                if (ok && cudaMemcpy(dst + b.dst, buf.data(), n, cudaMemcpyHostToDevice) != cudaSuccess) ok = false;
            }
            ++idx;
        }

        if (ok && cudaStreamSynchronize(0) != cudaSuccess) ok = false;
        if (d_bad) {
            int h_bad = 0;
            if (ok && cudaMemcpy(&h_bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess) {
                if (h_bad != 0) ok = false;
            } else {
                ok = false;
            }
            cudaFree(d_bad);
        }
        if (d_tmp) cudaFree(d_tmp);
        return ok;
    }
};

} // namespace wizza::runtime
