#pragma once
// Wizza Native Runtime Core v5 — Built-in Native MTP (`blk.N.nextn.*`) Speculative Draft Runner
// 100% Wizza clean-room CUDA. Auto-detects embedded Multi-Token Prediction (`nextn_predict_layers >= 1`)
// tensors inside Qwen4 / DeepSeek / compatible GGUFs and drafts token `t+2` natively with ZERO external
// DFlash2 pack files! Automatically stays dormant (0 bytes VRAM) whenever a DFlash2 pack is active.
#include "../kernels/wizza_quants.cuh"
#include "../loader/gguf_loader.cuh"
#include <cuda_runtime.h>
#include <stdint.h>
#include <string>
#include <vector>

namespace wizza {
namespace spec {

// Fused Dual RMSNorm + Concat + Inline QAct32 Pack for MTP `[enorm(emb) || hnorm(hidden)]` (`2*H`).
// Grid = 1, Block = 256 (8 warps). Eliminates 3 separate kernel launches.
__global__ void k_mtp_dual_rmsnorm_pack(
    const float *__restrict__ emb, const float *__restrict__ enorm,
    const float *__restrict__ hid, const float *__restrict__ hnorm,
    float *__restrict__ out_2h, quant::QAct32 *__restrict__ out_act,
    int H, float eps) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ float smem[16];

    float ss_e = 0.0f, ss_h = 0.0f;
    for (int base = wid * 32; base < H; base += 256) {
        const float ve = emb[base + lane];
        const float vh = hid[base + lane];
        ss_e = fmaf(ve, ve, ss_e);
        ss_h = fmaf(vh, vh, ss_h);
    }
    ss_e = quant::d_warp_sum(ss_e);
    ss_h = quant::d_warp_sum(ss_h);
    if (lane == 0) { smem[wid] = ss_e; smem[8 + wid] = ss_h; }
    __syncthreads();
    if (wid == 0) {
        const float te = quant::d_warp_sum(lane < 8 ? smem[lane] : 0.0f);
        const float th = quant::d_warp_sum(lane < 8 ? smem[8 + lane] : 0.0f);
        if (lane == 0) {
            smem[0] = rsqrtf(te / float(H) + eps);
            smem[1] = rsqrtf(th / float(H) + eps);
        }
    }
    __syncthreads();
    const float inv_e = smem[0];
    const float inv_h = smem[1];
    const int blk_h = H >> 5;
    for (int base = wid * 32; base < H; base += 256) {
        const int i = base + lane;
        const float ye = emb[i] * inv_e * enorm[i];
        const float yh = hid[i] * inv_h * hnorm[i];
        out_2h[i] = ye;
        out_2h[H + i] = yh;
        if (out_act) {
            quant::quantize_warp_32(ye, out_act + (base >> 5), lane);
            quant::quantize_warp_32(yh, out_act + blk_h + (base >> 5), lane);
        }
    }
}

// Single-vector RMSNorm + inline QAct32 pack (`[H]`). Grid = 1, Block = 256.
__global__ void k_mtp_rmsnorm_pack(
    const float *__restrict__ x, const float *__restrict__ w,
    float *__restrict__ y, quant::QAct32 *__restrict__ out_act,
    int H, float eps) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ float smem[8];
    float ss = 0.0f;
    for (int base = wid * 32; base < H; base += 256) {
        const float v = x[base + lane];
        ss = fmaf(v, v, ss);
    }
    ss = quant::d_warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        const float t = quant::d_warp_sum(lane < 8 ? smem[lane] : 0.0f);
        if (lane == 0) smem[0] = rsqrtf(t / float(H) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int base = wid * 32; base < H; base += 256) {
        const int i = base + lane;
        const float yv = x[i] * inv * (w ? w[i] : 1.0f);
        y[i] = yv;
        if (out_act) quant::quantize_warp_32(yv, out_act + (base >> 5), lane);
    }
}

struct MtpHead {
    bool loaded = false;
    int H = 0;
    int eh_ty = 0;
    float eps = 1e-6f;
    void *d_eh_proj = nullptr;      // [H, 2*H]
    float *d_enorm = nullptr;       // [H]
    float *d_hnorm = nullptr;       // [H]
    float *d_head_norm = nullptr;   // optional [H]
    float *d_concat = nullptr;      // [2*H]
    float *d_proj = nullptr;        // [H]
    quant::QAct32 *d_act = nullptr; // [2*H / 32]

    // Auto-detect MTP layer `blk.<layer_idx>.nextn.*` in GGUF (zero allocations if absent).
    static bool available_in_gguf(const loader::GgufModel &gm, int layer_idx) {
        const std::string p = "blk." + std::to_string(layer_idx) + ".nextn.";
        return gm.find(p + "eh_proj.weight") != nullptr &&
               gm.find(p + "enorm.weight") != nullptr &&
               gm.find(p + "hnorm.weight") != nullptr;
    }

    bool load_from_gguf(const loader::GgufModel &gm, int layer_idx, int hidden_dim, float rms_eps) {
        destroy();
        if (!available_in_gguf(gm, layer_idx) || hidden_dim <= 0 || (hidden_dim & 31) != 0) return false;
        const std::string p = "blk." + std::to_string(layer_idx) + ".nextn.";
        const auto *t_eh = gm.find(p + "eh_proj.weight");
        const auto *t_en = gm.find(p + "enorm.weight");
        const auto *t_hn = gm.find(p + "hnorm.weight");
        const auto *t_sn = gm.find(p + "shared_head_norm.weight");
        if (!t_eh || !t_en || !t_hn) return false;
        if (int(t_eh->dims[0]) != 2 * hidden_dim || int(t_eh->dims[1]) != hidden_dim) return false;

        auto upload_raw = [&](const loader::TensorEntry *t, void **dst) -> bool {
            if (cudaMalloc(dst, size_t(t->nbytes)) != cudaSuccess) return false;
            const auto &mf = gm.shards[t->shard_idx];
            if (mf.mapped) {
                return cudaMemcpy(*dst, mf.mapped + t->abs_offset, size_t(t->nbytes), cudaMemcpyHostToDevice) == cudaSuccess;
            }
            std::vector<uint8_t> tmp(size_t(t->nbytes));
            if (!mf.pread_exact(t->abs_offset, tmp.data(), tmp.size())) return false;
            return cudaMemcpy(*dst, tmp.data(), tmp.size(), cudaMemcpyHostToDevice) == cudaSuccess;
        };
        auto upload_f32 = [&](const loader::TensorEntry *t, float **dst) -> bool {
            std::vector<float> f32(static_cast<size_t>(hidden_dim));
            const auto &mf = gm.shards[t->shard_idx];
            std::vector<uint8_t> raw(static_cast<size_t>(t->nbytes));
            if (!mf.pread_exact(t->abs_offset, raw.data(), raw.size())) return false;
            quant::host_dequant_row(t->type_id, raw.data(), f32.data(), hidden_dim);
            if (cudaMalloc(dst, size_t(hidden_dim) * sizeof(float)) != cudaSuccess) return false;
            return cudaMemcpy(*dst, f32.data(), size_t(hidden_dim) * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        };

        H = hidden_dim;
        eh_ty = t_eh->type_id;
        eps = rms_eps;
        if (!upload_raw(t_eh, &d_eh_proj) || !upload_f32(t_en, &d_enorm) || !upload_f32(t_hn, &d_hnorm)) {
            destroy();
            return false;
        }
        if (t_sn && !upload_f32(t_sn, &d_head_norm)) {
            destroy();
            return false;
        }
        if (cudaMalloc(&d_concat, size_t(2 * H) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_proj, size_t(H) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_act, size_t((2 * H) / 32) * sizeof(quant::QAct32)) != cudaSuccess) {
            destroy();
            return false;
        }
        loaded = true;
        return true;
    }

    // Produce MTP hidden representation `[H]` + packed `QAct32` ready for LM head projection.
    bool project_hidden(const float *d_emb, const float *d_hidden, cudaStream_t st) {
        if (!loaded || !d_emb || !d_hidden) return false;
        k_mtp_dual_rmsnorm_pack<<<1, 256, 0, st>>>(
            d_emb, d_enorm, d_hidden, d_hnorm, d_concat, d_act, H, eps);
        quant::launch_gemv(eh_ty, d_eh_proj, H, 2 * H, 1,
                           d_concat, 2 * H, d_act, (2 * H) / 32, d_proj, H, false, 1.0f, st);
        k_mtp_rmsnorm_pack<<<1, 256, 0, st>>>(d_proj, d_head_norm, d_proj, d_act, H, eps);
        return cudaGetLastError() == cudaSuccess;
    }

    void destroy() {
        if (d_eh_proj)   { cudaFree(d_eh_proj);   d_eh_proj = nullptr; }
        if (d_enorm)     { cudaFree(d_enorm);     d_enorm = nullptr; }
        if (d_hnorm)     { cudaFree(d_hnorm);     d_hnorm = nullptr; }
        if (d_head_norm) { cudaFree(d_head_norm); d_head_norm = nullptr; }
        if (d_concat)    { cudaFree(d_concat);    d_concat = nullptr; }
        if (d_proj)      { cudaFree(d_proj);      d_proj = nullptr; }
        if (d_act)       { cudaFree(d_act);       d_act = nullptr; }
        loaded = false;
        H = 0;
    }

    ~MtpHead() { destroy(); }
};

} // namespace spec
} // namespace wizza
