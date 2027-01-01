// Wizza Native Qwen4 / Flash Next Engine — DFlash2 Block-Diffusion Drafter (`DF2P`)
// Loads `dflash2-q4.pack` (`DF2P` v1) + optional `draft_vocab.bin` directly with zero
// Strata or llama.cpp dependencies.
// Features:
//   - Supports BOTH Qwen4 (H=2048, 5L, 16H/2KV, taps 19,23,27,31,35, block=8) and
//     Flash Next (H=2560, 5L, 32H/8KV, taps 5,15,25,35,45, block=8) dynamically from `DF2P` cfg!
//   - Exact `GroupedDynamicCausalConv` around Attention & MLP sublayers
//   - Exact DFlash2 `CandidateSelector` (`Score(a,b) = Unary(b) + <A(a) * H(h_t), B(b)>`)
//     with optional GPU codebooks and an mmap host fallback.
//   - Universal multi-row `draft_vocab` subset LM-head support across ALL fast DP4A quant types!
// 100% Wizza-authored.
#pragma once

#include "../runtime/src/kernels/wizza_quants.cuh"
#include "../runtime/src/loader/gguf_loader.cuh"
#include "qwen4_kernels.cuh"
#include "qwen4_selector.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace wizza {
namespace qwen4 {

struct Df2Tensor {
    int type_id = 0; // 0=F32, 2=Q4_0, 8=Q8_0
    int rows = 0;
    int cols = 0;
    void *d_ptr = nullptr;
};

struct Df2HostTensor {
    int type_id = 0;
    int rows = 0;
    int cols = 0;
    uint64_t abs_off = 0;
    uint64_t nbytes = 0;
    size_t row_bytes = 0;
    bool valid() const { return nbytes > 0 && rows > 0 && cols > 0; }
};

struct Df2Layer {
    Df2Tensor q_proj, k_proj, v_proj, o_proj;
    Df2Tensor gate_proj, up_proj, down_proj;
    Df2Tensor in_norm, post_norm, q_norm, k_norm;
    Df2Tensor attn_conv_base, attn_conv_proj;
    Df2Tensor mlp_conv_base, mlp_conv_proj;
};

// RMSNorm (standard weight, NOT 1+w, for DFlash2 Qwen3 layers) with optional fused QAct32 pack.
// Grid = (M), Block = 256 (8 warps, each warp processes contiguous 32-element QAct32 chunks!).
template<bool Pack = false>
__global__ void k_df2_rmsnorm(
    const float *__restrict__ x, const float *__restrict__ w, float *__restrict__ y,
    int H, int stride, float eps,
    quant::QAct32 *__restrict__ act = nullptr, int act_stride = 0) {
    const int m = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float *xm = x + size_t(m) * stride;
    float *ym = y + size_t(m) * stride;
    float ss = 0.0f;
    for (int base = wid * 32; base < H; base += 256) {
        const float v = xm[base + lane];
        ss = fmaf(v, v, ss);
    }
    __shared__ float smem[8];
    ss = quant::d_warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        t = quant::d_warp_sum(t);
        if (lane == 0) smem[0] = rsqrtf(t / float(H) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int base = wid * 32; base < H; base += 256) {
        const int i = base + lane;
        const float yv = xm[i] * inv * w[i];
        ym[i] = yv;
        if constexpr (Pack) {
            quant::quantize_warp_32(yv, act + size_t(m) * act_stride + (base >> 5), lane);
        }
    }
}

// Per-head Q/K RMSNorm + full NeoX RoPE (head_dim=128) for DFlash2.
// Grid = (n_heads, M), Block = 128.
template<bool Append=false>
__global__ void k_df2_qk_norm_rope(
    float *x, const float *nw, int n_heads, int D, QsaPosition pos0, float theta, float eps, int stride,
    const float *values=nullptr, half *kc=nullptr, half *vc=nullptr, int window=0) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int j = threadIdx.x;
    if (j >= D) return;
    float *ptr = x + size_t(m) * stride + h * D;
    float v = ptr[j];
    float s2 = quant::d_warp_sum(v * v);
    __shared__ float smem[4], sv[128];
    int wid = j >> 5, lane = j & 31;
    if (lane == 0) smem[wid] = s2;
    __syncthreads();
    float inv = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / float(D) + eps);
    sv[j] = v * inv * nw[j];
    __syncthreads();
    apply_partial_neox_rope(sv, j, D, pos0 + m, theta);
    __syncthreads();
    if constexpr(Append) {
        // Write the normalized key straight from shared memory. Only
        // accepted context rows enter the circular draft history.
        int slot=(pos0+m)%window;
        size_t dst=(size_t(slot)*n_heads+h)*D+j;
        kc[dst]=__float2half(sv[j]);
        vc[dst]=__float2half(values[size_t(m)*stride+h*D+j]);
    } else ptr[j]=sv[j];
}

// DFlash2 Cross + Block-Self Attention.
// Block-diffusion DFlash2 uses non-causal (`is_causal == 0`) block attention across `0..B-1`.
// Grid = (n_heads, B), Block = 128.
__global__ void k_df2_block_attn(
    const float *q_blk, const float *k_blk, const float *v_blk,
    const half *k_ctx, const half *v_ctx,
    float *out, int n_heads, int kv_heads, int D, int window,
    QsaPosition sequence, int B, int q_stride, int kv_stride, int is_causal) {
    const int ctx_len=sequence;
    int h = blockIdx.x;
    int m = blockIdx.y;
    int j = threadIdx.x;
    if (j >= D) return;
    int kvh = h / (n_heads / kv_heads);
    float scale = rsqrtf(float(D));
    float qj = q_blk[size_t(m) * q_stride + h * D + j] * scale;

    float max_s = -1e30f, sum_e = 0.0f, acc_v = 0.0f;
    // Each warp produces its 32-column partial for eight positions. Load
    // adjacent keys and values before reductions, then reuse the same two
    // CTA barriers across the tile. Keep the original FP32 summation order.
    constexpr int tile = 8;
    __shared__ float dots[tile][4];
    int wid = j >> 5, lane = j & 31;
    // The query itself consumes one position of the sliding window. Later
    // block rows see fewer old keys, even for noncausal block diffusion.
    const int first = max(0, ctx_len + m + 1 - window);
    const int history = max(0, ctx_len - first);
    const int count = history + (is_causal ? m + 1 : B);
    int slot = first % window;
    for (int t = 0; t < count; t += tile) {
        float keys[tile], values[tile];
        #pragma unroll
        for (int i = 0; i < tile; ++i) {
            if (t + i < history) {
                const int physical = slot + i >= window ? slot + i - window : slot + i;
                const size_t off = (size_t(physical) * kv_heads + kvh) * D + j;
                keys[i] = __half2float(k_ctx[off]);
                values[i] = __half2float(v_ctx[off]);
            } else if (t + i < count) {
                const size_t off = size_t(t + i - history) * kv_stride + kvh * D + j;
                keys[i] = k_blk[off];
                values[i] = v_blk[off];
            } else {
                keys[i] = values[i] = 0.0f;
            }
        }
        #pragma unroll
        for (int i = 0; i < tile; ++i) {
            float d = quant::d_warp_sum(qj * keys[i]);
            if (lane == 0) dots[i][wid] = d;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < tile; ++i) {
            if (t + i < count) {
                const float s = dots[i][0] + dots[i][1] + dots[i][2] + dots[i][3];
                const float nm = fmaxf(max_s, s);
                const float a = expf(max_s - nm);
                const float p = expf(s - nm);
                sum_e = sum_e * a + p;
                acc_v = acc_v * a + p * values[i];
                max_s = nm;
            }
        }
        __syncthreads();
        slot += tile;
        if (slot >= window) slot -= window;
    }
    out[size_t(m) * q_stride + h * D + j] = (sum_e > 0.0f) ? (acc_v / sum_e) : 0.0f;
}

// SM80+ GQA-Shared Tensor-Core Split-KV Block FlashAttention for DFlash2 (B=8, D=128, non-causal).
// Packs 32 queries (4 heads x 8 block rows) sharing 1 KV head per CTA -> 32x less KV DRAM traffic!
// Splits context into `kDf2Chunks=8` parallel chunks to saturate all SMs at 2K window.
static constexpr int kDf2Chunks = 8;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void df2_mma_bf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t df2_f2bf16x2(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&h);
}
#endif

// Grid = dim3(n_heads / 4, kDf2Chunks), Block = 128 (4 warps).
__global__ void __launch_bounds__(128) k_df2_block_attn_tc_part(
    const float *__restrict__ q_blk, const float *__restrict__ k_blk, const float *__restrict__ v_blk,
    const half *__restrict__ k_ctx, const half *__restrict__ v_ctx,
    float *__restrict__ part, int n_heads, int kv_heads, int window,
    QsaPosition sequence, int q_stride, int kv_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int HD = 128;
    constexpr int AS = 136; // +8 bf16 padding (bank-conflict-free)
    constexpr int VS = 36;
    __shared__ __align__(16) uint16_t s_Q[32 * AS];
    __shared__ __align__(16) union {
        uint16_t K[32 * AS];
        uint16_t VT[HD * VS];
    } s_KV;
    __shared__ __align__(16) uint16_t s_P[32 * VS];
    __shared__ float s_S[32 * 33];
    __shared__ float s_m[32], s_l[32], s_corr[32];

    const int grp = blockIdx.x;
    const int chunk = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wq = wid >> 1; // 0..1 (16 queries each)
    const int wk = wid & 1;  // 0..1 (16 keys for S, 64 dims for PV)
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int n_grp = n_heads >> 2;
    const int kvh = grp / ((n_heads / kv_heads) >> 2);

    const int s = int(sequence);
    const int lo = max(0, s + 1 - window);
    const int nctx = s - lo;
    const int nkeys = nctx + 8;
    const int chunk_sz = (((window + 8 + kDf2Chunks - 1) / kDf2Chunks) + 31) & ~31;
    const int k_begin = chunk * chunk_sz;
    float *pbase = part + (size_t(chunk) * n_grp + grp) * 32u * 130u;
    if (k_begin >= nkeys) {
        for (int i = tid; i < 32 * 130; i += 128) pbase[i] = (i % 130 == 0) ? -INFINITY : 0.0f;
        return;
    }

    const float qscale = rsqrtf(float(HD));
    for (int i = tid; i < 32 * (HD / 4); i += 128) {
        const int a = i >> 5, d4 = i & 31;
        const int row = a >> 2, gq = a & 3;
        const float4 v = *reinterpret_cast<const float4 *>(q_blk + size_t(row) * q_stride + (grp * 4 + gq) * HD + d4 * 4);
        *reinterpret_cast<uint2 *>(&s_Q[a * AS + d4 * 4]) = make_uint2(
            df2_f2bf16x2(v.x * qscale, v.y * qscale),
            df2_f2bf16x2(v.z * qscale, v.w * qscale));
    }
    if (tid < 32) { s_m[tid] = -INFINITY; s_l[tid] = 0.0f; }

    float O[8][4] = {};
    const int k_end = min(k_begin + chunk_sz, nkeys);

    auto load_kv_tile = [&](int k0, bool is_v) {
        for (int i = tid; i < 32 * (HD / 4); i += 128) {
            const int t = i >> 5, d4 = i & 31;
            const int k = k0 + t;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (k < nctx) {
                const int phys = (lo + k) % window;
                const half *src = (is_v ? v_ctx : k_ctx) + (size_t(phys) * kv_heads + kvh) * HD + d4 * 4;
                const uint2 raw = *reinterpret_cast<const uint2 *>(src);
                const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
                v = make_float4(f0.x, f0.y, f1.x, f1.y);
            } else if (k < nkeys) {
                v = *reinterpret_cast<const float4 *>((is_v ? v_blk : k_blk) + size_t(k - nctx) * kv_stride + kvh * HD + d4 * 4);
            }
            if (!is_v) {
                *reinterpret_cast<uint2 *>(&s_KV.K[t * AS + d4 * 4]) = make_uint2(
                    df2_f2bf16x2(v.x, v.y), df2_f2bf16x2(v.z, v.w));
            } else {
                const int d0 = d4 * 4;
                const uint32_t p0 = df2_f2bf16x2(v.x, v.y);
                const uint32_t p1 = df2_f2bf16x2(v.z, v.w);
                s_KV.VT[(d0 + 0) * VS + t] = uint16_t(p0 & 0xFFFFu);
                s_KV.VT[(d0 + 1) * VS + t] = uint16_t(p0 >> 16);
                s_KV.VT[(d0 + 2) * VS + t] = uint16_t(p1 & 0xFFFFu);
                s_KV.VT[(d0 + 3) * VS + t] = uint16_t(p1 >> 16);
            }
        }
    };

    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        load_kv_tile(k0, false);
        __syncthreads();

        float sc0[4] = {}, sc1[4] = {};
        const int q0 = wq * 16;
        const int kb0 = wk * 16;
#pragma unroll
        for (int d = 0; d < HD; d += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t *>(&s_Q[(q0 + g) * AS + d + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t *>(&s_Q[(q0 + g + 8) * AS + d + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t *>(&s_Q[(q0 + g) * AS + d + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t *>(&s_Q[(q0 + g + 8) * AS + d + 8 + 2 * tig]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&s_KV.K[(kb0 + g) * AS + d + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&s_KV.K[(kb0 + g) * AS + d + 8 + 2 * tig]);
            df2_mma_bf16(sc0, a0, a1, a2, a3, b0, b1);
            const uint32_t b2 = *reinterpret_cast<const uint32_t *>(&s_KV.K[(kb0 + 8 + g) * AS + d + 2 * tig]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t *>(&s_KV.K[(kb0 + 8 + g) * AS + d + 8 + 2 * tig]);
            df2_mma_bf16(sc1, a0, a1, a2, a3, b2, b3);
        }
        auto store_sc = [&](int qi, int t, float val) {
            const int k = k0 + t, row = qi >> 2;
            bool ok = k < nkeys;
            if (ok && k < nctx) ok = (lo + k) > (s + row - window);
            s_S[qi * 33 + t] = ok ? val : -INFINITY;
        };
        store_sc(q0 + g,     kb0 + 2 * tig,     sc0[0]);
        store_sc(q0 + g,     kb0 + 2 * tig + 1, sc0[1]);
        store_sc(q0 + g + 8, kb0 + 2 * tig,     sc0[2]);
        store_sc(q0 + g + 8, kb0 + 2 * tig + 1, sc0[3]);
        store_sc(q0 + g,     kb0 + 8 + 2 * tig,     sc1[0]);
        store_sc(q0 + g,     kb0 + 8 + 2 * tig + 1, sc1[1]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig,     sc1[2]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig + 1, sc1[3]);
        __syncthreads();

        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = s_S[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float m_old = s_m[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f, pf[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                pf[u] = (v[u] == -INFINITY) ? 0.0f : __expf(v[u] - mn);
                psum += pf[u];
            }
            uint32_t *pdst = reinterpret_cast<uint32_t *>(&s_P[qi * VS + sub * 8]);
            pdst[0] = df2_f2bf16x2(pf[0], pf[1]);
            pdst[1] = df2_f2bf16x2(pf[2], pf[3]);
            pdst[2] = df2_f2bf16x2(pf[4], pf[5]);
            pdst[3] = df2_f2bf16x2(pf[6], pf[7]);
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            if (sub == 0) { s_l[qi] = s_l[qi] * corr + psum; s_m[qi] = mn; s_corr[qi] = corr; }
        }
        __syncthreads();

        load_kv_tile(k0, true);
        __syncthreads();

        const float cr0 = s_corr[q0 + g], cr1 = s_corr[q0 + g + 8];
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            O[nd][0] *= cr0; O[nd][1] *= cr0;
            O[nd][2] *= cr1; O[nd][3] *= cr1;
        }
        const int d_base = wk * 64;
#pragma unroll
        for (int t = 0; t < 32; t += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t *>(&s_P[(q0 + g) * VS + t + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t *>(&s_P[(q0 + g + 8) * VS + t + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t *>(&s_P[(q0 + g) * VS + t + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t *>(&s_P[(q0 + g + 8) * VS + t + 8 + 2 * tig]);
#pragma unroll
            for (int nd = 0; nd < 8; ++nd) {
                const int d_row = d_base + nd * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&s_KV.VT[d_row * VS + t + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&s_KV.VT[d_row * VS + t + 8 + 2 * tig]);
                df2_mma_bf16(O[nd], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    if (tid < 32) { pbase[tid * 130] = s_m[tid]; pbase[tid * 130 + 1] = s_l[tid]; }
    const int q0 = wq * 16;
    const int d_base = wk * 64;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        const int d_off = 2 + d_base + nd * 8 + 2 * tig;
        *reinterpret_cast<float2 *>(pbase + size_t(q0 + g) * 130 + d_off)     = make_float2(O[nd][0], O[nd][1]);
        *reinterpret_cast<float2 *>(pbase + size_t(q0 + g + 8) * 130 + d_off) = make_float2(O[nd][2], O[nd][3]);
    }
#endif
}

// Grid = (n_heads / 4 * 32), Block = 128.
__global__ void k_df2_block_attn_tc_merge(
    const float *__restrict__ part, float *__restrict__ out, int n_heads, int q_stride) {
    const int n_grp = n_heads >> 2;
    const int a = blockIdx.x;
    const int grp = a >> 5, qi = a & 31, d = threadIdx.x;
    float M = -INFINITY;
    for (int c = 0; c < kDf2Chunks; ++c) M = fmaxf(M, part[((size_t(c) * n_grp + grp) * 32u + qi) * 130u]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < kDf2Chunks; ++c) {
        const float *p = part + ((size_t(c) * n_grp + grp) * 32u + qi) * 130u;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    const int row = qi >> 2, gq = qi & 3;
    out[size_t(row) * q_stride + (grp * 4 + gq) * 128 + d] = (L > 0.0f) ? (o / L) : 0.0f;
}

// DFlash2 GroupedDynamicCausalConv (`prepare` stage=0 / `finish` stage=1, K=2 taps).
// Core v5 fused variants:
//   - Pack=true (stage 0): writes `y` AND quantizes directly into `act` in-register (saves 10 launches!)
//   - AddRes=true (stage 1): adds directly into `y` (`d_h += conv_out`, saves 10 `k_df2_add_res` launches!)
// Grid = ((H + 255) / 256, B), Block = 256.
template<bool Pack = false, bool AddRes = false>
__global__ void k_df2_dyn_conv(
    const float *__restrict__ x, const float *__restrict__ base_kernel,
    const float *__restrict__ dyn, float *__restrict__ y,
    int H, int n_groups, int group_size, int B, int stage,
    quant::QAct32 *__restrict__ act = nullptr, int act_stride = 0) {
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H || m >= B) return;
    const int g = i / group_size;
    const int dyn_stride = 4 * n_groups;
    const float *dm = dyn + size_t(m) * dyn_stride;
    const int r0 = stage * 2 + 0;
    const int r1 = stage * 2 + 1;
    const float w0 = base_kernel[size_t(r0) * H + i] + dm[r0 * n_groups + g];
    const float w1 = base_kernel[size_t(r1) * H + i] + dm[r1 * n_groups + g];
    const float cur = x[size_t(m) * H + i];
    const float prv = (m > 0) ? x[size_t(m - 1) * H + i] : 0.0f;
    const float yv = fmaf(w0, cur, w1 * prv);
    if constexpr (AddRes) {
        y[size_t(m) * H + i] += yv;
    } else {
        y[size_t(m) * H + i] = yv;
    }
    if constexpr (Pack) {
        quant::quantize_warp_32(yv, act + size_t(m) * act_stride + (i >> 5), threadIdx.x & 31);
    }
}

__global__ void k_df2_add_res(float *dst, const float *src, int H, int M, int stride) {
    int m = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) dst[size_t(m) * stride + i] += src[size_t(m) * stride + i];
}

class DFlash2Drafter {
public:
    bool loaded = false;
    int H = 0, n_layers = 0, n_heads = 0, kv_heads = 0, head_dim = 128;
    int inter = 0, window = 2048, block_size = 8, conv_group = 16, conv_kernel = 2;
    int mask_token = 248077, vocab_size = 248320;
    int sel_rank = 256, sel_top_k = 16;
    int is_causal = 0; // Block-diffusion DFlash2 defaults to non-causal (0); env override supported
    float rope_theta = 10000000.0f, eps = 1e-6f;
    std::vector<int> tap_layers;

    Df2Tensor fc_weight, hidden_norm, final_norm;
    Df2Tensor sel_hidden_proj; // [sel_rank, H] Q4_0 on GPU (~294 KB)
    Df2HostTensor sel_pred_cb; // [vocab, sel_rank] host fallback
    Df2HostTensor sel_succ_cb; // [vocab, sel_rank] host fallback
    loader::MappedFile pack_mf;
    std::vector<Df2Layer> layers;

    // Context KV cache (sliding window per draft layer)
    std::vector<half *> d_k_cache, d_v_cache;
    int ctx_len = 0;

    // Optional compact draft vocabulary mapping (draft_vocab.bin)
    std::vector<int> h_draft_vocab;
    int *d_draft_vocab = nullptr;

    // Scratch buffers for block of up to 8 tokens + context tap feature `[n_taps * H]`
    void *d_weight_arena = nullptr;
    int context_span = 8;
    float *d_ctx_feat = nullptr; // [8, n_taps * H]
    float *d_ctx_proj = nullptr; // [8, H]
    float *d_h = nullptr;        // [8, H]
    float *d_hn = nullptr;       // [8, H]
    float *d_q = nullptr;        // [8, n_heads * head_dim]
    float *d_k = nullptr;        // [8, kv_heads * head_dim]
    float *d_v = nullptr;        // [8, kv_heads * head_dim]
    float *d_attn_out = nullptr; // [8, n_heads * head_dim]
    float *d_tmp = nullptr;      // [8, H]
    float *d_conv_out = nullptr; // [8, H]
    float *d_conv_dyn = nullptr; // [8, 4 * (H / conv_group)]
    float *d_gate = nullptr;     // [8, inter]
    float *d_up = nullptr;       // [8, inter]
    float *d_sel_h = nullptr;    // [8, sel_rank]
    float *d_attn_part = nullptr; // [kDf2Chunks, n_heads/4, 32, 130] for SM80+ Split-KV TC attention
    bool use_tc_attn = false;
    quant::QAct32 *d_act = nullptr; // [8, max(inter, n_taps*H)/32]

    DeviceSelector gpu_selector;

    void prepare_gpu_selector() {
        const char *ev = getenv("WIZZA_DF2_GPU_SELECTOR");
        if ((ev && ev[0] == '0') || !has_candidate_selector() || sel_top_k != 16 || sel_rank != 256 ||
            sel_pred_cb.type_id != 2 || sel_succ_cb.type_id != 2 ||
            sel_pred_cb.rows != vocab_size || sel_succ_cb.rows != vocab_size) return;
        gpu_selector.reserve(pack_mf.mapped + sel_pred_cb.abs_off,
                             pack_mf.mapped + sel_succ_cb.abs_off, vocab_size,
            (!getenv("WIZZA_Q4_COMPACT_DRAFT") || atoi(getenv("WIZZA_Q4_COMPACT_DRAFT"))) ? &h_draft_vocab : nullptr);
    }

    bool gpu_selector_ready() const { return gpu_selector.tables != nullptr; }

    int select_device(int anchor, int rows, int k, bool subset, const int *ids, const float *logits,
                      int *tokens, float minimum, cudaStream_t stream) const {
        if (k != 16 || (subset && !d_draft_vocab)) return 0;
        return gpu_selector.select(anchor, rows, ids, logits, subset ? d_draft_vocab : nullptr,
            static_cast<int>(h_draft_vocab.size()), d_sel_h, tokens, minimum, stream);
    }

    bool has_candidate_selector() const {
        return sel_hidden_proj.d_ptr != nullptr && sel_pred_cb.valid() && sel_succ_cb.valid() && pack_mf.mapped != nullptr;
    }

    bool load(const std::string &pack_path, const std::string &vocab_path, std::string &err) {
        destroy();
        if (!pack_mf.open_ro(pack_path, true)) {
            destroy();
            err = "Cannot open DF2P pack: " + pack_path;
            return false;
        }
        if (!pack_mf.mapped || pack_mf.size < 16 || memcmp(pack_mf.mapped, "DF2P", 4) != 0) {
            destroy();
            err = "Invalid DF2P magic";
            return false;
        }
        uint32_t ver = 0, hdr_len = 0;
        memcpy(&ver, pack_mf.mapped + 4, 4);
        memcpy(&hdr_len, pack_mf.mapped + 8, 4);
        if (ver != 1 || hdr_len > (2u << 20) || 12ULL + hdr_len > pack_mf.size) {
            destroy();
            err = "Invalid DF2P header";
            return false;
        }
        std::string hdr(reinterpret_cast<const char *>(pack_mf.mapped + 12), hdr_len);
        const uint64_t data_base = 12ULL + hdr_len;

        struct RawEntry {
            std::string name, kind;
            int r, c;
            uint64_t off, sz;
        };
        std::vector<RawEntry> entries;
        uint64_t total_alloc = 0;
        int cfg_causal = -1;

        std::istringstream iss(hdr);
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line == "end") continue;
            std::istringstream ls(line);
            std::string tag;
            ls >> tag;
            if (tag == "cfg") {
                std::string k, v;
                ls >> k >> v;
                if (k == "hidden") H = atoi(v.c_str());
                else if (k == "layers") n_layers = atoi(v.c_str());
                else if (k == "heads") n_heads = atoi(v.c_str());
                else if (k == "kv_heads") kv_heads = atoi(v.c_str());
                else if (k == "head_dim") head_dim = atoi(v.c_str());
                else if (k == "inter") inter = atoi(v.c_str());
                else if (k == "window") window = atoi(v.c_str());
                else if (k == "rope_theta") rope_theta = float(atof(v.c_str()));
                else if (k == "eps") eps = float(atof(v.c_str()));
                else if (k == "block") block_size = atoi(v.c_str());
                else if (k == "conv_group") conv_group = atoi(v.c_str());
                else if (k == "conv_kernel") conv_kernel = atoi(v.c_str());
                else if (k == "mask_token") mask_token = atoi(v.c_str());
                else if (k == "vocab") vocab_size = atoi(v.c_str());
                else if (k == "rank") sel_rank = atoi(v.c_str());
                else if (k == "top_k") sel_top_k = atoi(v.c_str());
                else if (k == "causal") cfg_causal = atoi(v.c_str());
                else if (k == "taps") {
                    tap_layers.clear();
                    std::istringstream ts(v);
                    std::string tok;
                    while (std::getline(ts, tok, ',')) tap_layers.push_back(atoi(tok.c_str()));
                }
            } else if (tag == "t") {
                RawEntry e{};
                if (!(ls >> e.name >> e.kind >> e.r >> e.c >> e.off >> e.sz) ||
                    e.r <= 0 || e.c <= 0 || e.off > pack_mf.size - data_base ||
                    e.sz > pack_mf.size - data_base - e.off) {
                    destroy();
                    err = "Invalid DF2P tensor bounds";
                    return false;
                }
                int tid = (e.kind == "q4_0") ? 2 : ((e.kind == "q8_0") ? 8 : 0);
                const uint64_t stride = loader::row_bytes(tid, e.c);
                if ((tid == 0 && e.kind != "f32") || stride == 0 ||
                    e.sz / uint64_t(e.r) != stride || e.sz % uint64_t(e.r) != 0 ||
                    total_alloc > UINT64_MAX - 255u || e.sz > UINT64_MAX - (total_alloc + 255u)) {
                    destroy();
                    err = "Unsupported or malformed DF2P tensor " + e.name;
                    return false;
                }
                // Retain mappings for the low-memory path.
                if (e.name == "candidate_selector.predecessor_codebook") {
                    sel_pred_cb = {tid, e.r, e.c, data_base + e.off, e.sz, size_t(loader::row_bytes(tid, e.c))};
                    continue;
                }
                if (e.name == "candidate_selector.successor_codebook") {
                    sel_succ_cb = {tid, e.r, e.c, data_base + e.off, e.sz, size_t(loader::row_bytes(tid, e.c))};
                    continue;
                }
                total_alloc = (total_alloc + 255ULL) & ~255ULL;
                entries.push_back(e);
                total_alloc += e.sz;
            }
        }
        if (H <= 0 || H > 65536 || H % 32 || n_layers <= 0 || n_layers > 256 ||
            tap_layers.empty() || tap_layers.size() > 64 || head_dim != 128 ||
            inter <= 0 || inter > 1048576 || inter % 32 ||
            kv_heads <= 0 || n_heads <= 0 || n_heads > 1024 || n_heads % kv_heads != 0 ||
            window < 8 || window > 1048576 || conv_group <= 0 || H % conv_group || conv_kernel != 2 ||
            vocab_size <= 0 || mask_token < 0 || mask_token >= vocab_size ||
            sel_top_k < 1 || sel_top_k > 64 || !std::isfinite(eps) || eps <= 0 ||
            !std::isfinite(rope_theta) || rope_theta <= 0 || block_size < 2 || block_size > 8) {
            destroy();
            err = "Incomplete DF2P configuration";
            return false;
        }

        auto valid_book = [&](const Df2HostTensor &book) {
            if (!book.valid()) return true;
            return book.rows == vocab_size && book.cols == sel_rank && book.row_bytes > 0 &&
                   book.row_bytes <= book.nbytes / size_t(book.rows);
        };
        if (sel_rank < 1 || sel_rank > 512 || !valid_book(sel_pred_cb) || !valid_book(sel_succ_cb)) {
            destroy();
            err = "Invalid DFlash2 selector geometry";
            return false;
        }

        // DFlash2 block-diffusion is non-causal (0) by default; allow WIZZA_DF2_CAUSAL override
        is_causal = (cfg_causal >= 0) ? cfg_causal : 0;
        if (const char *ev = getenv("WIZZA_DF2_CAUSAL")) {
            if (ev[0] == '1') is_causal = 1;
            else if (ev[0] == '0') is_causal = 0;
        }

        if (cudaMalloc(&d_weight_arena, total_alloc) != cudaSuccess) {
            destroy();
            err = "OOM allocating DFlash2 weight arena";
            return false;
        }

        layers.resize(n_layers);
        uint64_t cursor = 0;

        auto bind_tensor = [&](const std::string &nm, const Df2Tensor &dt) {
            if (nm == "fc.weight") fc_weight = dt;
            else if (nm == "hidden_norm.weight") hidden_norm = dt;
            else if (nm == "norm.weight") final_norm = dt;
            else if (nm == "candidate_selector.hidden_projection.weight") sel_hidden_proj = dt;
            else if (nm.rfind("layers.", 0) == 0) {
                size_t dot = nm.find('.', 7);
                if (dot == std::string::npos) return;
                int l = atoi(nm.substr(7, dot - 7).c_str());
                if (l < 0 || l >= n_layers) return;
                std::string sub = nm.substr(dot + 1);
                auto &L = layers[l];
                if (sub == "self_attn.q_proj.weight") L.q_proj = dt;
                else if (sub == "self_attn.k_proj.weight") L.k_proj = dt;
                else if (sub == "self_attn.v_proj.weight") L.v_proj = dt;
                else if (sub == "self_attn.o_proj.weight") L.o_proj = dt;
                else if (sub == "mlp.gate_proj.weight") L.gate_proj = dt;
                else if (sub == "mlp.up_proj.weight") L.up_proj = dt;
                else if (sub == "mlp.down_proj.weight") L.down_proj = dt;
                else if (sub == "input_layernorm.weight") L.in_norm = dt;
                else if (sub == "post_attention_layernorm.weight") L.post_norm = dt;
                else if (sub == "self_attn.q_norm.weight") L.q_norm = dt;
                else if (sub == "self_attn.k_norm.weight") L.k_norm = dt;
                else if (sub == "attention_conv.base_kernel") L.attn_conv_base = dt;
                else if (sub == "attention_conv.kernel_projection.weight") L.attn_conv_proj = dt;
                else if (sub == "mlp_conv.base_kernel") L.mlp_conv_base = dt;
                else if (sub == "mlp_conv.kernel_projection.weight") L.mlp_conv_proj = dt;
            }
        };

        for (const auto &e : entries) {
            cursor = (cursor + 255ULL) & ~255ULL;
            if (data_base + e.off + e.sz > pack_mf.size) {
                destroy();
                err = "Truncated DF2P tensor " + e.name;
                return false;
            }
            uint8_t *dst = static_cast<uint8_t *>(d_weight_arena) + cursor;
            if (cudaMemcpy(dst, pack_mf.mapped + data_base + e.off, static_cast<size_t>(e.sz),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                destroy();
                err = "Failed to upload DF2P tensor " + e.name;
                return false;
            }
            Df2Tensor dt;
            dt.type_id = (e.kind == "q4_0") ? 2 : ((e.kind == "q8_0") ? 8 : 0);
            dt.rows = e.r;
            dt.cols = e.c;
            dt.d_ptr = dst;
            bind_tensor(e.name, dt);
            cursor += e.sz;
        }

        // No projection or normalization may read a missing or undersized row.
        auto fits = [](const Df2Tensor &t, int rows, int cols, bool fp32 = false) {
            return t.d_ptr && t.rows == rows && t.cols == cols && (!fp32 || t.type_id == 0);
        };
        auto conv_ok = [&](const Df2Tensor &base, const Df2Tensor &projection) {
            if (!base.d_ptr && !projection.d_ptr) return true;
            return fits(base, 4, H, true) && fits(projection, 4 * (H / conv_group), H);
        };
        bool selector = sel_pred_cb.valid() || sel_succ_cb.valid() || sel_hidden_proj.d_ptr;
        if (!fits(fc_weight, H, int(tap_layers.size()) * H) ||
            !fits(hidden_norm, H, 1, true) || !fits(final_norm, H, 1, true) ||
            (selector && (!has_candidate_selector() || !fits(sel_hidden_proj, sel_rank, H)))) {
            destroy();
            err = "Missing or incompatible DF2P global projection, norm or selector";
            return false;
        }
        const int q_size = n_heads * head_dim, kv_size = kv_heads * head_dim;
        for (int l = 0; l < n_layers; ++l) {
            const auto &w = layers[l];
            if (!fits(w.in_norm, H, 1, true) || !fits(w.post_norm, H, 1, true) ||
                !fits(w.q_norm, head_dim, 1, true) || !fits(w.k_norm, head_dim, 1, true) ||
                !fits(w.q_proj, q_size, H) || !fits(w.k_proj, kv_size, H) ||
                !fits(w.v_proj, kv_size, H) || !fits(w.o_proj, H, q_size) ||
                !fits(w.gate_proj, inter, H) || !fits(w.up_proj, inter, H) ||
                !fits(w.down_proj, H, inter) || !conv_ok(w.attn_conv_base, w.attn_conv_proj) ||
                !conv_ok(w.mlp_conv_base, w.mlp_conv_proj)) {
                destroy();
                err = "Missing or incompatible DF2P tensor in layer " + std::to_string(l);
                return false;
            }
        }

        // Allocate sliding-window KV caches.
        d_k_cache.resize(n_layers, nullptr);
        d_v_cache.resize(n_layers, nullptr);
        size_t kv_bytes = size_t(window) * kv_heads * head_dim * sizeof(half);
        for (int l = 0; l < n_layers; ++l) {
            if (cudaMalloc(&d_k_cache[l], kv_bytes) != cudaSuccess ||
                cudaMalloc(&d_v_cache[l], kv_bytes) != cudaSuccess) {
                destroy();
                err = "OOM allocating DFlash2 KV cache";
                return false;
            }
        }

        // Scratch buffers
        int tap_dim = static_cast<int>(tap_layers.size()) * H;
        int max_act_dim = std::max({tap_dim, inter, n_heads * head_dim, H});
        size_t avail=0, total=0;
        int span=64;
        if(const char *flag=getenv("WIZZA_Q4_TAP_BATCH")) span=atoi(flag);
        if(cudaMemGetInfo(&avail,&total)==cudaSuccess && avail>(384ull<<20) && window>=64 && span>=64)
            context_span=64;
        if (cudaMalloc(&d_ctx_feat, sizeof(float) * (context_span+16) * tap_dim) != cudaSuccess ||
            cudaMalloc(&d_ctx_proj, sizeof(float) * context_span * H) != cudaSuccess ||
            cudaMalloc(&d_h,        sizeof(float) * 8 * H) != cudaSuccess ||
            cudaMalloc(&d_hn,       sizeof(float) * 8 * H) != cudaSuccess ||
            cudaMalloc(&d_q,        sizeof(float) * 8 * n_heads * head_dim) != cudaSuccess ||
            cudaMalloc(&d_k,        sizeof(float) * context_span * kv_heads * head_dim) != cudaSuccess ||
            cudaMalloc(&d_v,        sizeof(float) * context_span * kv_heads * head_dim) != cudaSuccess ||
            cudaMalloc(&d_attn_out, sizeof(float) * 8 * n_heads * head_dim) != cudaSuccess ||
            cudaMalloc(&d_tmp,      sizeof(float) * 8 * H) != cudaSuccess ||
            cudaMalloc(&d_conv_out, sizeof(float) * 8 * H) != cudaSuccess ||
            cudaMalloc(&d_conv_dyn, sizeof(float) * 8 * 4 * std::max(1, H / std::max(1, conv_group))) != cudaSuccess ||
            cudaMalloc(&d_gate,     sizeof(float) * 8 * inter) != cudaSuccess ||
            cudaMalloc(&d_up,       sizeof(float) * 8 * inter) != cudaSuccess ||
            cudaMalloc(&d_sel_h,    sizeof(float) * 8 * std::max(1, sel_rank)) != cudaSuccess ||
            cudaMalloc(&d_act,      sizeof(quant::QAct32) * context_span * (max_act_dim / 32)) != cudaSuccess) {
            destroy();
            err = "OOM allocating DFlash2 scratch";
            return false;
        }
        {
            int dev = 0, maj = 0;
            bool sm80 = (cudaGetDevice(&dev) == cudaSuccess &&
                         cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                         maj >= 8);
            const char *tca = getenv("WIZZA_DF2_TC_ATTN");
            if (sm80 && (!tca || atoi(tca) != 0) && head_dim == 128 && block_size == 8 &&
                (n_heads % 4) == 0 && ((n_heads / kv_heads) % 4) == 0) {
                size_t part_floats = size_t(kDf2Chunks) * size_t(n_heads / 4) * 32u * 130u;
                if (cudaMalloc(&d_attn_part, part_floats * sizeof(float)) == cudaSuccess) {
                    use_tc_attn = true;
                } else {
                    cudaGetLastError();
                    d_attn_part = nullptr;
                }
            }
        }

        // The compact vocabulary is optional. Ignore a malformed or unavailable
        // subset and keep the full target head. Never upload untrusted row IDs.
        if (!vocab_path.empty()) {
            FILE *vf = fopen(vocab_path.c_str(), "rb");
            if (vf) {
                const long sz = fseek(vf, 0, SEEK_END) == 0 ? ftell(vf) : -1;
                if (sz >= 8 && sz % 4 == 0 && uint64_t(sz) <= 4ULL * vocab_size + 8 &&
                    fseek(vf, 0, SEEK_SET) == 0) {
                    uint32_t words[2]{};
                    if (fread(words, sizeof(uint32_t), 2, vf) == 2) {
                        const bool header = words[0] >= uint32_t(vocab_size) &&
                                            4ULL * words[1] + 8 == uint64_t(sz);
                        const size_t count = header ? size_t(words[1]) : size_t(sz / 4);
                        if (count >= size_t(sel_top_k) && count <= size_t(vocab_size) &&
                            (header || fseek(vf, 0, SEEK_SET) == 0)) {
                            h_draft_vocab.resize(count);
                            if (fread(h_draft_vocab.data(), sizeof(int), count, vf) != count ||
                                std::any_of(h_draft_vocab.begin(), h_draft_vocab.end(),
                                            [&](int id) { return id < 0 || id >= vocab_size; }))
                                h_draft_vocab.clear();
                        }
                    }
                }
                fclose(vf);
            }
            if (!h_draft_vocab.empty()) {
                const size_t bytes = h_draft_vocab.size() * sizeof(int);
                if (cudaMalloc(&d_draft_vocab, bytes) != cudaSuccess ||
                    cudaMemcpy(d_draft_vocab, h_draft_vocab.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    if (d_draft_vocab) cudaFree(d_draft_vocab);
                    d_draft_vocab = nullptr;
                    h_draft_vocab.clear();
                    cudaGetLastError();
                }
            }
        }

        ctx_len = 0;
        loaded = true;
        return true;
    }

    void reset() { ctx_len = 0; }

    void append_context(int M, cudaStream_t stream, const float *input=nullptr) {
        if(!input) input=d_ctx_feat;
        if (!loaded || M <= 0) return;
        const int tap_dim = static_cast<int>(tap_layers.size()) * H;
        const int act_stride = std::max({tap_dim, inter, n_heads * head_dim, H}) / 32;
        const int kv_stride = kv_heads * head_dim;

        dim3 qg((tap_dim + 255) / 256, M);
        quant::k_quantize_acts<<<qg, 256, 0, stream>>>(input, d_act, tap_dim, tap_dim, act_stride);
        quant::launch_gemv(fc_weight.type_id, fc_weight.d_ptr, H, tap_dim, M,
                           input, tap_dim, d_act, act_stride, d_ctx_proj, H, false, 1.0f, stream);
        k_df2_rmsnorm<true><<<M, 256, 0, stream>>>(
            d_ctx_proj, static_cast<const float *>(hidden_norm.d_ptr), d_ctx_proj, H, H, eps, d_act, act_stride);
        for (int l = 0; l < n_layers; ++l) {
            const auto &L = layers[l];
            quant::launch_gemv(L.k_proj.type_id, L.k_proj.d_ptr, kv_stride, H, M,
                               d_ctx_proj, H, d_act, act_stride, d_k, kv_stride, false, 1.0f, stream);
            quant::launch_gemv(L.v_proj.type_id, L.v_proj.d_ptr, kv_stride, H, M,
                               d_ctx_proj, H, d_act, act_stride, d_v, kv_stride, false, 1.0f, stream);
            k_df2_qk_norm_rope<true><<<dim3(kv_heads,M),head_dim,0,stream>>>(
                d_k,static_cast<const float *>(L.k_norm.d_ptr),kv_heads,head_dim,ctx_len,
                rope_theta,eps,kv_stride,d_v,d_k_cache[l],d_v_cache[l],window);
        }
        ctx_len += M;
    }

    void forward_block(int B, cudaStream_t stream, const int *cursor=nullptr) {
        QsaPosition start(ctx_len,cursor);
        if (!loaded || B <= 0) return;
        const int tap_dim = static_cast<int>(tap_layers.size()) * H;
        const int act_stride = std::max({tap_dim, inter, n_heads * head_dim, H}) / 32;
        const int q_stride = n_heads * head_dim;
        const int kv_stride = kv_heads * head_dim;

        const int n_groups = std::max(1, H / std::max(1, conv_group));
        const int dyn_dim = 4 * n_groups;

        for (int l = 0; l < n_layers; ++l) {
            const auto &L = layers[l];
            k_df2_rmsnorm<true><<<B, 256, 0, stream>>>(
                d_h, static_cast<const float *>(L.in_norm.d_ptr), d_hn, H, H, eps, d_act, act_stride);

            const float *attn_in = d_hn;
            const bool has_aconv = (L.attn_conv_base.d_ptr != nullptr && L.attn_conv_proj.d_ptr != nullptr);
            if (has_aconv) {
                quant::launch_gemv(L.attn_conv_proj.type_id, L.attn_conv_proj.d_ptr, dyn_dim, H, B,
                                   d_hn, H, d_act, act_stride, d_conv_dyn, dyn_dim, false, 1.0f, stream);
                k_df2_dyn_conv<true, false><<<dim3((H + 255) / 256, B), 256, 0, stream>>>(
                    d_hn, static_cast<const float *>(L.attn_conv_base.d_ptr), d_conv_dyn, d_conv_out,
                    H, n_groups, conv_group, B, 0, d_act, act_stride);
                attn_in = d_conv_out;
            }

            quant::launch_gemv(L.q_proj.type_id, L.q_proj.d_ptr, q_stride, H, B,
                               attn_in, H, d_act, act_stride, d_q, q_stride, false, 1.0f, stream);
            quant::launch_gemv(L.k_proj.type_id, L.k_proj.d_ptr, kv_stride, H, B,
                               attn_in, H, d_act, act_stride, d_k, kv_stride, false, 1.0f, stream);
            quant::launch_gemv(L.v_proj.type_id, L.v_proj.d_ptr, kv_stride, H, B,
                               attn_in, H, d_act, act_stride, d_v, kv_stride, false, 1.0f, stream);

            k_df2_qk_norm_rope<<<dim3(n_heads, B), head_dim, 0, stream>>>(
                d_q, static_cast<const float *>(L.q_norm.d_ptr), n_heads, head_dim, start, rope_theta, eps, q_stride);
            k_df2_qk_norm_rope<<<dim3(kv_heads, B), head_dim, 0, stream>>>(
                d_k, static_cast<const float *>(L.k_norm.d_ptr), kv_heads, head_dim, start, rope_theta, eps, kv_stride);

            if (use_tc_attn && d_attn_part && B == 8 && !is_causal) {
                const int n_grp = n_heads >> 2;
                k_df2_block_attn_tc_part<<<dim3(n_grp, kDf2Chunks), 128, 0, stream>>>(
                    d_q, d_k, d_v, d_k_cache[l], d_v_cache[l], d_attn_part,
                    n_heads, kv_heads, window, start, q_stride, kv_stride);
                k_df2_block_attn_tc_merge<<<n_grp * 32, 128, 0, stream>>>(
                    d_attn_part, d_attn_out, n_heads, q_stride);
            } else {
                k_df2_block_attn<<<dim3(n_heads, B), head_dim, 0, stream>>>(
                    d_q, d_k, d_v, d_k_cache[l], d_v_cache[l], d_attn_out,
                    n_heads, kv_heads, head_dim, window, start, B, q_stride, kv_stride, is_causal);
            }

            quant::k_quantize_acts<<<dim3((q_stride + 255) / 256, B), 256, 0, stream>>>(d_attn_out, d_act, q_stride, q_stride, act_stride);
            quant::launch_gemv(L.o_proj.type_id, L.o_proj.d_ptr, H, q_stride, B,
                               d_attn_out, q_stride, d_act, act_stride, d_tmp, H, false, 1.0f, stream);
            if (has_aconv) {
                k_df2_dyn_conv<false, true><<<dim3((H + 255) / 256, B), 256, 0, stream>>>(
                    d_tmp, static_cast<const float *>(L.attn_conv_base.d_ptr), d_conv_dyn, d_h,
                    H, n_groups, conv_group, B, 1);
            } else {
                k_df2_add_res<<<dim3((H + 255) / 256, B), 256, 0, stream>>>(d_h, d_tmp, H, B, H);
            }

            // MLP
            k_df2_rmsnorm<true><<<B, 256, 0, stream>>>(
                d_h, static_cast<const float *>(L.post_norm.d_ptr), d_hn, H, H, eps, d_act, act_stride);

            const float *mlp_in = d_hn;
            const bool has_mconv = (L.mlp_conv_base.d_ptr != nullptr && L.mlp_conv_proj.d_ptr != nullptr);
            if (has_mconv) {
                quant::launch_gemv(L.mlp_conv_proj.type_id, L.mlp_conv_proj.d_ptr, dyn_dim, H, B,
                                   d_hn, H, d_act, act_stride, d_conv_dyn, dyn_dim, false, 1.0f, stream);
                k_df2_dyn_conv<true, false><<<dim3((H + 255) / 256, B), 256, 0, stream>>>(
                    d_hn, static_cast<const float *>(L.mlp_conv_base.d_ptr), d_conv_dyn, d_conv_out,
                    H, n_groups, conv_group, B, 0, d_act, act_stride);
                mlp_in = d_conv_out;
            }

            if (L.gate_proj.type_id == L.up_proj.type_id &&
                quant::launch_gemv_dual_swiglu(L.gate_proj.type_id, L.gate_proj.d_ptr, L.up_proj.d_ptr,
                                               inter, H, B, d_act, act_stride, d_gate, inter, stream)) {
                // fused gate+up+SwiGLU done
            } else {
                quant::launch_gemv(L.gate_proj.type_id, L.gate_proj.d_ptr, inter, H, B,
                                   mlp_in, H, d_act, act_stride, d_gate, inter, false, 1.0f, stream);
                quant::launch_gemv(L.up_proj.type_id, L.up_proj.d_ptr, inter, H, B,
                                   mlp_in, H, d_act, act_stride, d_up, inter, false, 1.0f, stream);
                k_swiglu_mul<<<dim3((inter + 255) / 256, B), 256, 0, stream>>>(d_gate, d_up, d_gate, inter, inter);
            }
            quant::k_quantize_acts<<<dim3((inter + 255) / 256, B), 256, 0, stream>>>(d_gate, d_act, inter, inter, act_stride);
            quant::launch_gemv(L.down_proj.type_id, L.down_proj.d_ptr, H, inter, B,
                               d_gate, inter, d_act, act_stride, d_tmp, H, false, 1.0f, stream);
            if (has_mconv) {
                k_df2_dyn_conv<false, true><<<dim3((H + 255) / 256, B), 256, 0, stream>>>(
                    d_tmp, static_cast<const float *>(L.mlp_conv_base.d_ptr), d_conv_dyn, d_h,
                    H, n_groups, conv_group, B, 1);
            } else {
                k_df2_add_res<<<dim3((H + 255) / 256, B), 256, 0, stream>>>(d_h, d_tmp, H, B, H);
            }
        }
        k_df2_rmsnorm<false><<<B, 256, 0, stream>>>(d_h, static_cast<const float *>(final_norm.d_ptr), d_hn, H, H, eps);
    }

    // Rank candidate transitions in order.
    // `h_sel_proj`: `[n_prop, sel_rank]` computed on GPU from `hidden_projection(d_hn[1..n_prop])`.
    // `cand_ids`, `cand_logits`: `[n_prop, top_k]` real vocab IDs & logits.
    int run_candidate_selector(
        int anchor_token, int n_prop, int top_k,
        const float *h_sel_proj, const int *cand_ids, const float *cand_logits,
        int *out_tokens, float minimum) const {
        if (!has_candidate_selector() || sel_rank > 512 || top_k > 64) {
            for (int m = 0; m < n_prop; ++m) out_tokens[m] = cand_ids[m * top_k];
            return n_prop;
        }
        DraftConfidence confidence;
        float scores[64];
        float pred_vec[512], succ_vec[512], query_vec[512];
        int prev_tok = anchor_token;
        for (int m = 0; m < n_prop; ++m) {
            if (prev_tok >= 0 && prev_tok < sel_pred_cb.rows) {
                quant::host_dequant_row(
                    sel_pred_cb.type_id,
                    pack_mf.mapped + sel_pred_cb.abs_off + size_t(prev_tok) * sel_pred_cb.row_bytes,
                    pred_vec, sel_rank);
            } else {
                memset(pred_vec, 0, size_t(sel_rank) * sizeof(float));
            }
            const float *hm = h_sel_proj + size_t(m) * sel_rank;
            for (int r = 0; r < sel_rank; ++r) query_vec[r] = pred_vec[r] * hm[r];

            int best_tok = cand_ids[m * top_k];
            float best_sc = -1e30f;
            for (int k = 0; k < top_k; ++k) {
                int cand = cand_ids[m * top_k + k];
                float unary = cand_logits[m * top_k + k];
                float trans = 0.0f;
                if (cand >= 0 && cand < sel_succ_cb.rows) {
                    quant::host_dequant_row(
                        sel_succ_cb.type_id,
                        pack_mf.mapped + sel_succ_cb.abs_off + size_t(cand) * sel_succ_cb.row_bytes,
                        succ_vec, sel_rank);
                    for (int r = 0; r < sel_rank; ++r) trans += query_vec[r] * succ_vec[r];
                }
                float sc = unary + trans;
                scores[k] = sc;
                if (sc > best_sc) {
                    best_sc = sc;
                    best_tok = cand;
                }
            }
            out_tokens[m] = best_tok;
            prev_tok = best_tok;
            if (!confidence.retain(scores, top_k, best_sc, minimum))
                return m == 0 ? 1 : m;
        }
        return n_prop;
    }

    void destroy() {
        gpu_selector.release();
        for (auto *p : d_k_cache) if (p) cudaFree(p);
        for (auto *p : d_v_cache) if (p) cudaFree(p);
        d_k_cache.clear();
        d_v_cache.clear();
        if (d_weight_arena) cudaFree(d_weight_arena);
        if (d_ctx_feat) cudaFree(d_ctx_feat);
        if (d_ctx_proj) cudaFree(d_ctx_proj);
        if (d_h) cudaFree(d_h);
        if (d_hn) cudaFree(d_hn);
        if (d_q) cudaFree(d_q);
        if (d_k) cudaFree(d_k);
        if (d_v) cudaFree(d_v);
        if (d_attn_out) cudaFree(d_attn_out);
        if (d_tmp) cudaFree(d_tmp);
        if (d_conv_out) cudaFree(d_conv_out);
        if (d_conv_dyn) cudaFree(d_conv_dyn);
        if (d_gate) cudaFree(d_gate);
        if (d_up) cudaFree(d_up);
        if (d_sel_h) cudaFree(d_sel_h);
        if (d_attn_part) cudaFree(d_attn_part);
        if (d_act) cudaFree(d_act);
        if (d_draft_vocab) cudaFree(d_draft_vocab);
        d_weight_arena = nullptr;
        d_ctx_feat = d_ctx_proj = d_h = d_hn = d_q = d_k = d_v = d_attn_out = d_tmp = d_conv_out = d_conv_dyn = d_gate = d_up = d_sel_h = d_attn_part = nullptr;
        use_tc_attn = false;
        d_act = nullptr;
        d_draft_vocab = nullptr;
        h_draft_vocab.clear();
        layers.clear();
        fc_weight = {};
        hidden_norm = {};
        final_norm = {};
        tap_layers.clear();
        H = n_layers = n_heads = kv_heads = inter = 0;
        head_dim = 128;
        window = 2048;
        block_size = 8;
        conv_group = sel_top_k = 16;
        conv_kernel = 2;
        mask_token = 248077;
        vocab_size = 248320;
        sel_rank = 256;
        rope_theta = 10000000.f;
        eps = 1e-6f;
        is_causal = 0;
        sel_hidden_proj = {};
        sel_pred_cb = {};
        sel_succ_cb = {};
        pack_mf.close();
        loaded = false;
        ctx_len = 0;
    }

    ~DFlash2Drafter() { destroy(); }
};

} // namespace qwen4
} // namespace wizza
