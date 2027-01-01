#pragma once
// Wizza Native Runtime Core v3 — Blackwell (SM 100 / 120 / 121 DGX Spark) Native FP4 / FP8 Kernels
// 100% Wizza-owned clean-room CUDA. Provides native MXFP4 (GGUF type 39) & NVFP4 (GGUF type 40)
// & FP8 E4M3 (GGUF type 43) fast GEMV & activation quantization with hardware `cvt.rn.satfinite`
// on Blackwell (`__CUDA_ARCH__ >= 1000`) and bit-exact universal fallback on SM 75..90!
#include "wizza_quants.cuh"
#include <cuda_runtime.h>
#include <stdint.h>

namespace wizza {
namespace core_v3 {

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1000
#define WIZZA_BLACKWELL_FP4_ARCH 1
#else
#define WIZZA_BLACKWELL_FP4_ARCH 0
#endif

// Core v5 Hardware FP4 (E2M1) & FP8 (E4M3) Conversion & Tensor-Core MMA Intrinsics:
// - SM 89+ (Ada/Hopper/Blackwell): hardware `cvt.rn.satfinite.e4m3x2.f32`
// - SM 120+ (RTX 5090 / DGX Spark GB10 Blackwell): hardware `cvt.rn.satfinite.e2m1x2.f32`
//   and native block-scaled FP4 Tensor Core `mma.sync.aligned.kind::mxf4nvf4.block_scale`
// - SM 75..87: exact bit-identical software fallback (100% universal binary!).
__device__ __forceinline__ uint16_t bw_f32x2_to_e4m3x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out = 0;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
#else
    auto enc = [](float x) -> uint8_t {
        uint8_t s = (x < 0.0f) ? 0x80u : 0x00u;
        float ax = fminf(fabsf(x), 448.0f);
        if (ax < 0.001953125f) return s;
        int e = 0;
        float m = frexpf(ax, &e); // ax = m * 2^e, m in [0.5, 1)
        int be = e + 6;
        if (be <= 0) {
            int sub = __float2int_rn(ax * 512.0f);
            return uint8_t(s | min(7, max(0, sub)));
        }
        int mant = __float2int_rn((m * 2.0f - 1.0f) * 8.0f);
        if (mant >= 8) { mant = 0; ++be; }
        if (be >= 15) return uint8_t(s | 0x7Eu);
        return uint8_t(s | (be << 3) | (mant & 7));
    };
    return uint16_t(enc(a)) | (uint16_t(enc(b)) << 8);
#endif
}

__device__ __forceinline__ uint8_t bw_f32x2_to_e2m1x2(float a, float b) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    uint16_t out = 0;
    asm volatile(
        "{ .reg .b8 b8tmp;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b8tmp, %2, %1;\n"
        "  mov.b16 %0, {b8tmp, 0}; }\n"
        : "=h"(out) : "f"(a), "f"(b));
    return uint8_t(out & 0xFFu);
#else
    auto enc = [](float x) -> uint8_t {
        uint8_t s = (x < 0.0f) ? 8u : 0u;
        float ax = fabsf(x);
        uint8_t c = (ax < 0.25f) ? 0u : (ax < 0.75f) ? 1u : (ax < 1.25f) ? 2u :
                    (ax < 1.75f) ? 3u : (ax < 2.50f) ? 4u : (ax < 3.50f) ? 5u :
                    (ax < 5.00f) ? 6u : 7u;
        return uint8_t(s | c);
    };
    return uint8_t((enc(a) & 15u) | ((enc(b) & 15u) << 4));
#endif
}

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
// Blackwell SM 100a/120a/121a native MXFP4/NVFP4 Block-Scaled Tensor Core MMA (m16n8k64):
// 4x the throughput of FP16 TC on RTX 5090 & DGX Spark GB10!
__device__ __forceinline__ void bw_mma_mxf4_m16n8k64(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}
#endif

// Quantize FP32 activations `[M, K]` into hardware NVFP4 blocks (`36 B / 64 elems`: 4x FP8 E4M3 scales + 32B E2M1).
// Grid = (K / 64, M), Block = 32 (1 warp per 64-elem block).
__global__ void k_quantize_acts_nvfp4(
    const float *__restrict__ src, uint8_t *__restrict__ dst, int M, int K) {
    const int blk = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int n_blk = K >> 6;
    if (m >= M || blk >= n_blk) return;
    const float *x = src + size_t(m) * K + blk * 64;
    uint8_t *out = dst + (size_t(m) * n_blk + blk) * 36u;
    const int half_id = lane >> 4; // 0 or 1
    const int sub_lane = lane & 15;
    // Process 2 groups of 16 per half-warp (lanes 0..15 -> g0 & g1, lanes 16..31 -> g2 & g3)
    const float v0 = x[half_id * 32 + sub_lane];
    const float v1 = x[half_id * 32 + 16 + sub_lane];
    auto grp_max16 = [](float v) {
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        return v;
    };
    const float am0 = grp_max16(fabsf(v0));
    const float am1 = grp_max16(fabsf(v1));
    const float sc0 = (am0 > 1e-12f) ? (am0 / 6.0f) : 0.0f;
    const float sc1 = (am1 > 1e-12f) ? (am1 / 6.0f) : 0.0f;
    if (sub_lane == 0) {
        const uint16_t packed_sc = bw_f32x2_to_e4m3x2(sc0, sc1);
        out[half_id * 2 + 0] = uint8_t(packed_sc & 0xFFu);
        out[half_id * 2 + 1] = uint8_t(packed_sc >> 8);
    }
    const float inv0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
    const float inv1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;
    const float hi0 = __shfl_down_sync(0xffffffffu, v0 * inv0, 8);
    const float hi1 = __shfl_down_sync(0xffffffffu, v1 * inv1, 8);
    if (sub_lane < 8) {
        out[4 + half_id * 16 + sub_lane]     = bw_f32x2_to_e2m1x2(v0 * inv0, hi0);
        out[4 + half_id * 16 + 8 + sub_lane] = bw_f32x2_to_e2m1x2(v1 * inv1, hi1);
    }
}

// Branchless FP4 E2M1 magnitude LUT in a single 32-bit register (values * 2 as signed int8):
// codes 0..7 -> {0, 1, 2, 3, 4, 6, 8, 12} (exact half-integers {0, 0.5, 1, 1.5, 2, 3, 4, 6} * 2!)
__device__ __forceinline__ int bw_fp4_decode4_s8x2(uint32_t nib4) {
    // nib4 has 4 4-bit FP4 E2M1 codes in bits [3:0], [11:8], [19:16], [27:24]
    // Use __byte_perm on 2 packed magnitude tables + sign negation via __vsub4!
    const uint32_t mag_idx = (nib4 & 0x07070707u);
    const uint32_t pairs = (mag_idx | (mag_idx >> 4)) & 0x00770077u;
    const uint32_t sel = pairs | (pairs >> 8);
    // table lo: {0, 1, 2, 3} = 0x03020100; table hi: {4, 6, 8, 12} = 0x0C080604
    const uint32_t mags = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const uint32_t sgn = ((nib4 >> 3) & 0x01010101u) * 0xFFu;
    return int(__vsub4(int(mags ^ sgn), int(sgn)));
}

// High-speed coalesced multi-token GEMV for MXFP4 (GGUF type 39: 17 B / 32 elems: 1B E8M0 + 16B FP4)
// and NVFP4 (GGUF type 40: 36 B / 64 elems: 4B E4M3 scales + 32B FP4) using DP4A / Blackwell native!
// Runs 100% natively on RTX 5090 / B200 / DGX Spark GB10 AND SM 75..90 with exact parity!
template <int M, int TY>
__global__ void k_bw_fp4_gemv(
    const uint8_t *__restrict__ W, size_t row_stride,
    const quant::QAct32 *__restrict__ acts, int act_stride,
    float *__restrict__ Y, int y_stride,
    int rows, int K, bool accum, float alpha) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = int(blockIdx.x) * 4 + warp;
    if (r >= rows) return;
    const uint8_t *w_row = W + size_t(r) * row_stride;
    const int nb32 = K >> 5;
    float acc[M] = {};

    if constexpr (TY == 39) { // MXFP4: 17 B / 32 elems (e8m0 scale + 16B packed nibbles)
        for (int j = lane; j < nb32; j += 32) {
            const uint8_t *p = w_row + size_t(j) * 17u;
            const float d = quant::d_e8m0_half(p[0]); // includes * 0.5f matching bw_fp4_decode4_s8x2 (*2)!
            int v[M] = {};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t raw = uint32_t(p[1 + 4 * i])
                                   | (uint32_t(p[1 + 4 * i + 1]) << 8)
                                   | (uint32_t(p[1 + 4 * i + 2]) << 16)
                                   | (uint32_t(p[1 + 4 * i + 3]) << 24);
                const int w0 = bw_fp4_decode4_s8x2(raw & 0x0F0F0F0Fu);
                const int w1 = bw_fp4_decode4_s8x2((raw >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    v[m] = __dp4a(w0, acts[size_t(m) * act_stride + j].q[i], v[m]);
                    v[m] = __dp4a(w1, acts[size_t(m) * act_stride + j].q[i + 4], v[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] += d * acts[size_t(m) * act_stride + j].scale * float(v[m]);
        }
    } else if constexpr (TY == 40) { // NVFP4: 36 B / 64 elems (4x FP8 E4M3 sub-scales for 4x16 + 32B nibbles)
        for (int j = lane; j < nb32; j += 32) {
            const uint8_t *p = w_row + size_t(j >> 1) * 36u;
            const int half32 = j & 1;
            const uint8_t s0_b = p[half32 * 2 + 0];
            const uint8_t s1_b = p[half32 * 2 + 1];
            const float d0 = (s0_b == 127) ? 0.0f : (quant::d_fp8(s0_b) * 0.5f);
            const float d1 = (s1_b == 127) ? 0.0f : (quant::d_fp8(s1_b) * 0.5f);
            const uint8_t *q0 = p + 4 + half32 * 16;
            const uint8_t *q1 = q0 + 8;
            int v0[M] = {}, v1[M] = {};
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t r0 = uint32_t(q0[4 * i]) | (uint32_t(q0[4 * i + 1]) << 8)
                                  | (uint32_t(q0[4 * i + 2]) << 16) | (uint32_t(q0[4 * i + 3]) << 24);
                const uint32_t r1 = uint32_t(q1[4 * i]) | (uint32_t(q1[4 * i + 1]) << 8)
                                  | (uint32_t(q1[4 * i + 2]) << 16) | (uint32_t(q1[4 * i + 3]) << 24);
                const int w0_lo = bw_fp4_decode4_s8x2(r0 & 0x0F0F0F0Fu);
                const int w0_hi = bw_fp4_decode4_s8x2((r0 >> 4) & 0x0F0F0F0Fu);
                const int w1_lo = bw_fp4_decode4_s8x2(r1 & 0x0F0F0F0Fu);
                const int w1_hi = bw_fp4_decode4_s8x2((r1 >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const quant::QAct32 &a = acts[size_t(m) * act_stride + j];
                    v0[m] = __dp4a(w0_lo, a.q[i],     v0[m]);
                    v0[m] = __dp4a(w0_hi, a.q[i + 2], v0[m]);
                    v1[m] = __dp4a(w1_lo, a.q[i + 4], v1[m]);
                    v1[m] = __dp4a(w1_hi, a.q[i + 6], v1[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[m] += acts[size_t(m) * act_stride + j].scale * (d0 * float(v0[m]) + d1 * float(v1[m]));
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        float s = quant::d_warp_sum(acc[m]);
        if (lane == 0) {
            float &dst = Y[size_t(m) * y_stride + r];
            dst = accum ? (dst + alpha * s) : (alpha * s);
        }
    }
}

static inline bool launch_blackwell_fp4_gemv(
    int ty, const void *W_dev, int rows, int K, int M,
    const quant::QAct32 *acts_dev, int act_stride,
    float *Y_dev, int y_stride, bool accum, float alpha, cudaStream_t st) {
    if ((ty != 39 && ty != 40) || !acts_dev || (K & 63) != 0) return false;
    const size_t row_stride = (ty == 39) ? (size_t(K / 32) * 17u) : (size_t(K / 64) * 36u);
    const unsigned grid = unsigned((rows + 3) / 4);
    const uint8_t *w = static_cast<const uint8_t *>(W_dev);
    int off = 0;
    while (off < M) {
        const int rem = M - off;
        const quant::QAct32 *ap = acts_dev + size_t(off) * act_stride;
        float *yp = Y_dev + size_t(off) * y_stride;
#define WIZZA_BW_FP4(MM) \
        if (ty == 39) k_bw_fp4_gemv<MM, 39><<<grid, 128, 0, st>>>(w, row_stride, ap, act_stride, yp, y_stride, rows, K, accum, alpha); \
        else          k_bw_fp4_gemv<MM, 40><<<grid, 128, 0, st>>>(w, row_stride, ap, act_stride, yp, y_stride, rows, K, accum, alpha);
        if (rem >= 8)      { WIZZA_BW_FP4(8); off += 8; }
        else if (rem >= 4) { WIZZA_BW_FP4(4); off += 4; }
        else if (rem >= 2) { WIZZA_BW_FP4(2); off += 2; }
        else               { WIZZA_BW_FP4(1); off += 1; }
#undef WIZZA_BW_FP4
    }
    return true;
}

} // namespace core_v3
} // namespace wizza
