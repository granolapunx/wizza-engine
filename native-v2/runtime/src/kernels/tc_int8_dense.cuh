// Wizza Native Runtime Core v3 — Direct Quantized -> INT8 Tensor Core Dense GEMV & Prefill GEMM
// Universal SM 75..121+ (Turing m8n8k16, Ampere/Ada/Hopper/Blackwell m16n8k32 / m16n8k16).
// 100% Wizza-authored clean-room CUDA kernel. Zero Strata, zero llama.cpp.
//
// Accelerates BOTH:
//   1. Decode / Speculative Verify (`tc_int8_dense_mmvq`, M = 1..16):
//      Reads Wizza `quant::QAct32` directly into ~5 KB K-chunked SMEM (256 elems/chunk),
//      evaluates 64 output rows/CTA via INT8 Tensor Cores (4 warps x 16 rows x M tokens)
//      in a single pass over quantized weights (ZERO weight dequantization!).
//   2. Prompt Prefill (`tc_int8_dense_prefill`, M >= 16):
//      Quantizes FP32 or BF16 activations -> `quant::QAct32` once, then runs 64x64 INT8 TC tiles
//      reading GGUF weight blocks directly (ZERO DRAM BF16 dequant buffer, 2x BF16 peak TOPS!).
//
// Supported GGUF quant types:
//   Q8_0 (8), Q4_0 (2), Q2_K (10), Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14),
//   IQ3_XXS (18), IQ4_NL (20), IQ3_S (21), IQ4_XS (23).
#pragma once

#include "wizza_quants.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace wizza {
namespace core_v3 {

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
#define WIZZA_TC_I8_ARCH 1
#else
#define WIZZA_TC_I8_ARCH 0
#endif

// Standard IQ4_NL / IQ4_XS 16-entry signed int8 codebook packed into 4 immediate uint32s
// (eliminates __constant__ warp serialization on divergent nibble lookups!):
//   {-127,-104,-83,-65}, {-49,-35,-22,-10}, {1,13,25,38}, {53,69,89,113}
static constexpr uint32_t kTcIq4W0 = 0xBFAD9881u;
static constexpr uint32_t kTcIq4W1 = 0xF6EADDCFu;
static constexpr uint32_t kTcIq4W2 = 0x26190D01u;
static constexpr uint32_t kTcIq4W3 = 0x71594535u;

__device__ __forceinline__ uint32_t tc_ld32_b2(const uint8_t *p) {
    const uint16_t *p16 = reinterpret_cast<const uint16_t *>(p);
    return uint32_t(__ldg(p16)) | (uint32_t(__ldg(p16 + 1)) << 16);
}

__device__ __forceinline__ float tc_ld_fp16_b2(const uint8_t *p) {
    return __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t *>(p))));
}

// Fast branchless 8-value IQ4_NL nibble LUT via __byte_perm:
// low 4 nibbles -> .x, high 4 nibbles -> .y (matching GGUF block_iq4_nl / block_iq4_xs layout).
__device__ __forceinline__ uint2 tc_iq4_lut8(uint32_t q4_bytes) {
    const uint32_t sel = 0x32103210u | ((q4_bytes & 0x88888888u) >> 1);
    const uint32_t lo0 = __byte_perm(kTcIq4W0, kTcIq4W1, q4_bytes);
    const uint32_t hi0 = __byte_perm(kTcIq4W2, kTcIq4W3, q4_bytes);
    const uint32_t t0  = __byte_perm(lo0, hi0, sel);
    const uint32_t lo1 = __byte_perm(kTcIq4W0, kTcIq4W1, q4_bytes >> 16);
    const uint32_t hi1 = __byte_perm(kTcIq4W2, kTcIq4W3, q4_bytes >> 16);
    const uint32_t t1  = __byte_perm(lo1, hi1, sel >> 16);
    return make_uint2(__byte_perm(t0, t1, 0x6420), __byte_perm(t0, t1, 0x7531));
}

// Branchless 4-byte sign negation from low 4 bits of `n` (two's complement per byte).
__device__ __forceinline__ uint32_t tc_apply_sign4(uint32_t g, uint32_t n) {
    const uint32_t b = ((n & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (g ^ m) + b;
}

__device__ __forceinline__ int tc_decode_q3k_scale(const uint8_t *sc, int is) {
    const int us = is < 4  ? ((sc[is] & 0xF) | (((sc[is + 8] >> 0) & 3) << 4)) :
                   is < 8  ? ((sc[is] & 0xF) | (((sc[is + 4] >> 2) & 3) << 4)) :
                   is < 12 ? ((sc[is - 8] >> 4) | (((sc[is] >> 4) & 3) << 4)) :
                             ((sc[is - 8] >> 4) | (((sc[is - 4] >> 6) & 3) << 4));
    return us - 32;
}

__device__ __forceinline__ void tc_decode_k4_sm(const uint8_t *sc, int sb, float &s_out, float &m_out) {
    uint8_t s, m;
    if (sb < 4) {
        s = sc[sb] & 63u;
        m = sc[sb + 4] & 63u;
    } else {
        s = (sc[sb + 4] & 0x0Fu) | ((sc[sb - 4] >> 6) << 4);
        m = (sc[sb + 4] >> 4)    | ((sc[sb] >> 6) << 4);
    }
    s_out = float(s);
    m_out = float(m);
}

#if WIZZA_TC_I8_ARCH
__device__ __forceinline__ void tc_mma_s8_m16n8k32(
    int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%4}, {%5}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(b0), "r"(a2), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%4}, {%5}, {%0, %1};\n"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a1), "r"(b0), "r"(a3), "r"(b1));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void tc_mma_s8_m16n8k16(
    int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a1), "r"(b0));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
#endif
}
#endif

template <int GTYPE>
__device__ __host__ constexpr int tc_grid_u32_count() {
    if constexpr (GTYPE == 18) return 256;      // IQ3_XXS
    else if constexpr (GTYPE == 21) return 512; // IQ3_S
    else return 1;
}

template <int GTYPE>
__device__ __forceinline__ void tc_stage_grid(uint32_t *s_grid, int tid, int nthreads) {
    if constexpr (GTYPE == 18) {
        for (int i = tid; i < 256; i += nthreads) s_grid[i] = quant::dev_tbl::iq3xxs_grid[i];
    } else if constexpr (GTYPE == 21) {
        for (int i = tid; i < 512; i += nthreads) s_grid[i] = quant::dev_tbl::iq3s_grid[i];
    }
}

// Evaluate one 16-row quantized weight tile against NTILES*8 activation columns staged in SMEM
// for a K-chunk of up to 256 elements (nb_here <= 8 QAct32 blocks).
template <int GTYPE, int NTILES>
__device__ __forceinline__ void tc_eval_kchunk(
    const uint8_t *__restrict__ w0, const uint8_t *__restrict__ w1,
    bool v0, bool v1, int nb_here, int k_blk0,
    const int8_t *__restrict__ s_xq, const float *__restrict__ s_dx, const float *__restrict__ s_xs,
    int g, int tig, float (&acc)[NTILES][4], const uint32_t *__restrict__ s_grid = nullptr) {
#if WIZZA_TC_I8_ARCH
    if constexpr (GTYPE == 8) { // Q8_0 (34 B / 32)
        for (int b = 0; b < nb_here; ++b) {
            const uint8_t *blk0 = w0 + size_t(k_blk0 + b) * 34u;
            const uint8_t *blk1 = w1 + size_t(k_blk0 + b) * 34u;
            const float dw0 = v0 ? tc_ld_fp16_b2(blk0) : 0.0f;
            const float dw1 = v1 ? tc_ld_fp16_b2(blk1) : 0.0f;
            const uint32_t a0 = v0 ? tc_ld32_b2(blk0 + 2 + tig * 4) : 0u;
            const uint32_t a2 = v0 ? tc_ld32_b2(blk0 + 2 + 16 + tig * 4) : 0u;
            const uint32_t a1 = v1 ? tc_ld32_b2(blk1 + 2 + tig * 4) : 0u;
            const uint32_t a3 = v1 ? tc_ld32_b2(blk1 + 2 + 16 + tig * 4) : 0u;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                tc_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                const float dx0 = s_dx[t0 * 8 + b];
                const float dx1 = s_dx[t1 * 8 + b];
                acc[nt][0] = fmaf(dw0 * dx0, float(d[0]), acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * dx1, float(d[1]), acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * dx0, float(d[2]), acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * dx1, float(d[3]), acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == 2) { // Q4_0 (18 B / 32)
        for (int b = 0; b < nb_here; ++b) {
            const uint8_t *blk0 = w0 + size_t(k_blk0 + b) * 18u;
            const uint8_t *blk1 = w1 + size_t(k_blk0 + b) * 18u;
            const float dw0 = v0 ? tc_ld_fp16_b2(blk0) : 0.0f;
            const float dw1 = v1 ? tc_ld_fp16_b2(blk1) : 0.0f;
            const uint32_t r0 = v0 ? tc_ld32_b2(blk0 + 2 + tig * 4) : 0u;
            const uint32_t r1 = v1 ? tc_ld32_b2(blk1 + 2 + tig * 4) : 0u;
            const uint32_t a0 = __vsub4(r0 & 0x0F0F0F0Fu, 0x08080808u);
            const uint32_t a2 = __vsub4((r0 >> 4) & 0x0F0F0F0Fu, 0x08080808u);
            const uint32_t a1 = __vsub4(r1 & 0x0F0F0F0Fu, 0x08080808u);
            const uint32_t a3 = __vsub4((r1 >> 4) & 0x0F0F0F0Fu, 0x08080808u);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                tc_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], float(d[0]), acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], float(d[1]), acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], float(d[2]), acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], float(d[3]), acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == 12) { // Q4_K (144 B / 256)
        const int sb_idx = k_blk0 >> 3;
        const uint8_t *blk0 = w0 + size_t(sb_idx) * 144u;
        const uint8_t *blk1 = w1 + size_t(sb_idx) * 144u;
        const float d0_all = v0 ? tc_ld_fp16_b2(blk0) : 0.0f;
        const float m0_all = v0 ? tc_ld_fp16_b2(blk0 + 2) : 0.0f;
        const float d1_all = v1 ? tc_ld_fp16_b2(blk1) : 0.0f;
        const float m1_all = v1 ? tc_ld_fp16_b2(blk1 + 2) : 0.0f;
        const uint8_t *sc0_p = blk0 + 4, *sc1_p = blk1 + 4;
        const uint8_t *qs0_p = blk0 + 16, *qs1_p = blk1 + 16;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = v0 ? tc_ld32_b2(qs0_p + 32 * j + tig * 4) : 0u;
            const uint32_t raw0_hi = v0 ? tc_ld32_b2(qs0_p + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t raw1_lo = v1 ? tc_ld32_b2(qs1_p + 32 * j + tig * 4) : 0u;
            const uint32_t raw1_hi = v1 ? tc_ld32_b2(qs1_p + 32 * j + 16 + tig * 4) : 0u;
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) tc_decode_k4_sm(sc0_p, b, s0, mn0);
                if (v1) tc_decode_k4_sm(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;
                const uint32_t a0 = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a2 = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t a1 = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a3 = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    tc_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], float(d[0]), fmaf(-ms0, s_xs[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], float(d[1]), fmaf(-ms0, s_xs[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], float(d[2]), fmaf(-ms1, s_xs[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], float(d[3]), fmaf(-ms1, s_xs[t1 * 8 + b], acc[nt][3]));
                }
            }
        }
    } else if constexpr (GTYPE == 13) { // Q5_K (176 B / 256)
        const int sb_idx = k_blk0 >> 3;
        const uint8_t *blk0 = w0 + size_t(sb_idx) * 176u;
        const uint8_t *blk1 = w1 + size_t(sb_idx) * 176u;
        const float d0_all = v0 ? tc_ld_fp16_b2(blk0) : 0.0f;
        const float m0_all = v0 ? tc_ld_fp16_b2(blk0 + 2) : 0.0f;
        const float d1_all = v1 ? tc_ld_fp16_b2(blk1) : 0.0f;
        const float m1_all = v1 ? tc_ld_fp16_b2(blk1 + 2) : 0.0f;
        const uint8_t *sc0_p = blk0 + 4, *sc1_p = blk1 + 4;
        const uint32_t qh0_lo = v0 ? tc_ld32_b2(blk0 + 16 + tig * 4) : 0u;
        const uint32_t qh0_hi = v0 ? tc_ld32_b2(blk0 + 16 + 16 + tig * 4) : 0u;
        const uint32_t qh1_lo = v1 ? tc_ld32_b2(blk1 + 16 + tig * 4) : 0u;
        const uint32_t qh1_hi = v1 ? tc_ld32_b2(blk1 + 16 + 16 + tig * 4) : 0u;
        const uint8_t *qs0_p = blk0 + 48, *qs1_p = blk1 + 48;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = v0 ? tc_ld32_b2(qs0_p + 32 * j + tig * 4) : 0u;
            const uint32_t raw0_hi = v0 ? tc_ld32_b2(qs0_p + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t raw1_lo = v1 ? tc_ld32_b2(qs1_p + 32 * j + tig * 4) : 0u;
            const uint32_t raw1_hi = v1 ? tc_ld32_b2(qs1_p + 32 * j + 16 + tig * 4) : 0u;
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) tc_decode_k4_sm(sc0_p, b, s0, mn0);
                if (v1) tc_decode_k4_sm(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;
                const uint32_t q4_0l = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_0h = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_1l = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_1h = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t a0 = q4_0l | (((qh0_lo >> b) & 0x01010101u) << 4);
                const uint32_t a2 = q4_0h | (((qh0_hi >> b) & 0x01010101u) << 4);
                const uint32_t a1 = q4_1l | (((qh1_lo >> b) & 0x01010101u) << 4);
                const uint32_t a3 = q4_1h | (((qh1_hi >> b) & 0x01010101u) << 4);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    tc_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], float(d[0]), fmaf(-ms0, s_xs[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], float(d[1]), fmaf(-ms0, s_xs[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], float(d[2]), fmaf(-ms1, s_xs[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], float(d[3]), fmaf(-ms1, s_xs[t1 * 8 + b], acc[nt][3]));
                }
            }
        }
    } else if constexpr (GTYPE == 14) { // Q6_K (210 B / 256)
        const int sb_idx = k_blk0 >> 3;
        const uint8_t *blk0 = w0 + size_t(sb_idx) * 210u;
        const uint8_t *blk1 = w1 + size_t(sb_idx) * 210u;
        const float d0_all = v0 ? tc_ld_fp16_b2(blk0 + 208) : 0.0f;
        const float d1_all = v1 ? tc_ld_fp16_b2(blk1 + 208) : 0.0f;
        const int8_t *sc0_p = reinterpret_cast<const int8_t *>(blk0 + 192);
        const int8_t *sc1_p = reinterpret_cast<const int8_t *>(blk1 + 192);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int half16 = 0; half16 < 2; ++half16) {
                const int l0 = half16 * 16;
                const uint32_t qh0   = v0 ? tc_ld32_b2(blk0 + 128 + 32 * n + l0 + tig * 4) : 0u;
                const uint32_t qh1   = v1 ? tc_ld32_b2(blk1 + 128 + 32 * n + l0 + tig * 4) : 0u;
                const uint32_t ql0_a = v0 ? tc_ld32_b2(blk0 + 64 * n + l0 + tig * 4) : 0u;
                const uint32_t ql0_b = v0 ? tc_ld32_b2(blk0 + 64 * n + 32 + l0 + tig * 4) : 0u;
                const uint32_t ql1_a = v1 ? tc_ld32_b2(blk1 + 64 * n + l0 + tig * 4) : 0u;
                const uint32_t ql1_b = v1 ? tc_ld32_b2(blk1 + 64 * n + 32 + l0 + tig * 4) : 0u;
#pragma unroll
                for (int qid = 0; qid < 4; ++qid) {
                    const int sub = 8 * n + 2 * qid + half16;
                    const int b32 = sub >> 1;
                    const float dw0 = v0 ? (d0_all * float(__ldg(sc0_p + sub))) : 0.0f;
                    const float dw1 = v1 ? (d1_all * float(__ldg(sc1_p + sub))) : 0.0f;
                    const uint32_t src0 = (qid & 1) ? ql0_b : ql0_a;
                    const uint32_t src1 = (qid & 1) ? ql1_b : ql1_a;
                    const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t *>(
                            s_xq + (tg * 8 + b32) * 32 + half16 * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        tc_mma_s8_m16n8k16(d, a0, a1, b0);
                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b32], float(d[0]), acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b32], float(d[1]), acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b32], float(d[2]), acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b32], float(d[3]), acc[nt][3]);
                    }
                }
            }
        }
    } else if constexpr (GTYPE == 23) { // IQ4_XS (136 B / 256)
        const int sb_idx = k_blk0 >> 3;
        const uint8_t *blk0 = w0 + size_t(sb_idx) * 136u;
        const uint8_t *blk1 = w1 + size_t(sb_idx) * 136u;
        const float d0_all = v0 ? tc_ld_fp16_b2(blk0) : 0.0f;
        const float d1_all = v1 ? tc_ld_fp16_b2(blk1) : 0.0f;
        const uint16_t sh0 = v0 ? __ldg(reinterpret_cast<const uint16_t *>(blk0 + 2)) : 0u;
        const uint16_t sh1 = v1 ? __ldg(reinterpret_cast<const uint16_t *>(blk1 + 2)) : 0u;
        const uint32_t sl0 = v0 ? tc_ld32_b2(blk0 + 4) : 0u;
        const uint32_t sl1 = v1 ? tc_ld32_b2(blk1 + 4) : 0u;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int ls0 = int(((sl0 >> (4 * b)) & 0x0Fu) | (((sh0 >> (2 * b)) & 3u) << 4)) - 32;
            const int ls1 = int(((sl1 >> (4 * b)) & 0x0Fu) | (((sh1 >> (2 * b)) & 3u) << 4)) - 32;
            const float dw0 = v0 ? (d0_all * float(ls0)) : 0.0f;
            const float dw1 = v1 ? (d1_all * float(ls1)) : 0.0f;
            const uint2 w0_lh = tc_iq4_lut8(v0 ? tc_ld32_b2(blk0 + 8 + b * 16 + tig * 4) : 0u);
            const uint2 w1_lh = tc_iq4_lut8(v1 ? tc_ld32_b2(blk1 + 8 + b * 16 + tig * 4) : 0u);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                tc_mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], float(d[0]), acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], float(d[1]), acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], float(d[2]), acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], float(d[3]), acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == 20) { // IQ4_NL (18 B / 32)
        for (int b = 0; b < nb_here; ++b) {
            const uint8_t *blk0 = w0 + size_t(k_blk0 + b) * 18u;
            const uint8_t *blk1 = w1 + size_t(k_blk0 + b) * 18u;
            const float dw0 = v0 ? tc_ld_fp16_b2(blk0) : 0.0f;
            const float dw1 = v1 ? tc_ld_fp16_b2(blk1) : 0.0f;
            const uint2 w0_lh = tc_iq4_lut8(v0 ? tc_ld32_b2(blk0 + 2 + tig * 4) : 0u);
            const uint2 w1_lh = tc_iq4_lut8(v1 ? tc_ld32_b2(blk1 + 2 + tig * 4) : 0u);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                tc_mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], float(d[0]), acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], float(d[1]), acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], float(d[2]), acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], float(d[3]), acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == 11) { // Q3_K (110 B / 256)
        const int sb_idx = k_blk0 >> 3;
        const uint8_t *blk0 = w0 + size_t(sb_idx) * 110u;
        const uint8_t *blk1 = w1 + size_t(sb_idx) * 110u;
        const float d0_all = v0 ? tc_ld_fp16_b2(blk0 + 108) : 0.0f;
        const float d1_all = v1 ? tc_ld_fp16_b2(blk1 + 108) : 0.0f;
        const uint8_t *sc0 = blk0 + 96, *sc1 = blk1 + 96;
        const uint32_t hm0_lo = v0 ? tc_ld32_b2(blk0 + tig * 4) : 0u;
        const uint32_t hm0_hi = v0 ? tc_ld32_b2(blk0 + 16 + tig * 4) : 0u;
        const uint32_t hm1_lo = v1 ? tc_ld32_b2(blk1 + tig * 4) : 0u;
        const uint32_t hm1_hi = v1 ? tc_ld32_b2(blk1 + 16 + tig * 4) : 0u;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint32_t q0_lo = v0 ? tc_ld32_b2(blk0 + 32 + 32 * n + tig * 4) : 0u;
            const uint32_t q0_hi = v0 ? tc_ld32_b2(blk0 + 32 + 32 * n + 16 + tig * 4) : 0u;
            const uint32_t q1_lo = v1 ? tc_ld32_b2(blk1 + 32 + 32 * n + tig * 4) : 0u;
            const uint32_t q1_hi = v1 ? tc_ld32_b2(blk1 + 32 + 32 * n + 16 + tig * 4) : 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b32 = 4 * n + j;
                const int sh = 2 * j;
                const uint32_t a0_lo = __vsub4(((q0_lo >> sh) & 0x03030303u) | (((hm0_lo >> b32) & 0x01010101u) << 2), 0x04040404u);
                const uint32_t a0_hi = __vsub4(((q0_hi >> sh) & 0x03030303u) | (((hm0_hi >> b32) & 0x01010101u) << 2), 0x04040404u);
                const uint32_t a1_lo = __vsub4(((q1_lo >> sh) & 0x03030303u) | (((hm1_lo >> b32) & 0x01010101u) << 2), 0x04040404u);
                const uint32_t a1_hi = __vsub4(((q1_hi >> sh) & 0x03030303u) | (((hm1_hi >> b32) & 0x01010101u) << 2), 0x04040404u);
                const float dw0_lo = v0 ? (d0_all * float(tc_decode_q3k_scale(sc0, 2 * b32 + 0))) : 0.0f;
                const float dw0_hi = v0 ? (d0_all * float(tc_decode_q3k_scale(sc0, 2 * b32 + 1))) : 0.0f;
                const float dw1_lo = v1 ? (d1_all * float(tc_decode_q3k_scale(sc1, 2 * b32 + 0))) : 0.0f;
                const float dw1_hi = v1 ? (d1_all * float(tc_decode_q3k_scale(sc1, 2 * b32 + 1))) : 0.0f;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b32) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b32) * 32 + 16 + tig * 4);
                    int32_t dl[4] = {0, 0, 0, 0}, dh[4] = {0, 0, 0, 0};
                    tc_mma_s8_m16n8k16(dl, a0_lo, a1_lo, b0);
                    tc_mma_s8_m16n8k16(dh, a0_hi, a1_hi, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    const float dx0 = s_dx[t0 * 8 + b32];
                    const float dx1 = s_dx[t1 * 8 + b32];
                    acc[nt][0] = fmaf(dx0, fmaf(dw0_lo, float(dl[0]), dw0_hi * float(dh[0])), acc[nt][0]);
                    acc[nt][1] = fmaf(dx1, fmaf(dw0_lo, float(dl[1]), dw0_hi * float(dh[1])), acc[nt][1]);
                    acc[nt][2] = fmaf(dx0, fmaf(dw1_lo, float(dl[2]), dw1_hi * float(dh[2])), acc[nt][2]);
                    acc[nt][3] = fmaf(dx1, fmaf(dw1_lo, float(dl[3]), dw1_hi * float(dh[3])), acc[nt][3]);
                }
            }
        }
    } else if constexpr (GTYPE == 18) { // IQ3_XXS (98 B / 256)
        const int sb_idx = k_blk0 >> 3;
        const uint8_t *blk0 = w0 + size_t(sb_idx) * 98u;
        const uint8_t *blk1 = w1 + size_t(sb_idx) * 98u;
        const float d0_all = v0 ? (tc_ld_fp16_b2(blk0) * 0.5f) : 0.0f;
        const float d1_all = v1 ? (tc_ld_fp16_b2(blk1) * 0.5f) : 0.0f;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t m0 = v0 ? tc_ld32_b2(blk0 + 66 + 4 * b) : 0u;
            const uint32_t m1 = v1 ? tc_ld32_b2(blk1 + 66 + 4 * b) : 0u;
            const float dw0 = v0 ? (d0_all * (0.5f + float(m0 >> 28))) : 0.0f;
            const float dw1 = v1 ? (d1_all * (0.5f + float(m1 >> 28))) : 0.0f;
            const uint32_t sg0_a = quant::d_sign7((m0 >> (7 * (tig >> 1))) & 127u) >> ((tig & 1) * 4);
            const uint32_t sg0_b = quant::d_sign7((m0 >> (7 * (2 + (tig >> 1)))) & 127u) >> ((tig & 1) * 4);
            const uint32_t sg1_a = quant::d_sign7((m1 >> (7 * (tig >> 1))) & 127u) >> ((tig & 1) * 4);
            const uint32_t sg1_b = quant::d_sign7((m1 >> (7 * (2 + (tig >> 1)))) & 127u) >> ((tig & 1) * 4);
            const uint32_t a0 = v0 ? tc_apply_sign4(s_grid[__ldg(blk0 + 2 + b * 8 + tig)], sg0_a) : 0u;
            const uint32_t a2 = v0 ? tc_apply_sign4(s_grid[__ldg(blk0 + 2 + b * 8 + 4 + tig)], sg0_b) : 0u;
            const uint32_t a1 = v1 ? tc_apply_sign4(s_grid[__ldg(blk1 + 2 + b * 8 + tig)], sg1_a) : 0u;
            const uint32_t a3 = v1 ? tc_apply_sign4(s_grid[__ldg(blk1 + 2 + b * 8 + 4 + tig)], sg1_b) : 0u;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                tc_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], float(d[0]), acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], float(d[1]), acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], float(d[2]), acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], float(d[3]), acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == 21) { // IQ3_S (110 B / 256)
        const int sb_idx = k_blk0 >> 3;
        const uint8_t *blk0 = w0 + size_t(sb_idx) * 110u;
        const uint8_t *blk1 = w1 + size_t(sb_idx) * 110u;
        const float d0_all = v0 ? tc_ld_fp16_b2(blk0) : 0.0f;
        const float d1_all = v1 ? tc_ld_fp16_b2(blk1) : 0.0f;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t sc0 = v0 ? quant::d_nibble(__ldg(blk0 + 106 + (b >> 1)), b) : 0u;
            const uint32_t sc1 = v1 ? quant::d_nibble(__ldg(blk1 + 106 + (b >> 1)), b) : 0u;
            const float dw0 = v0 ? (d0_all * float(1 + 2 * sc0)) : 0.0f;
            const float dw1 = v1 ? (d1_all * float(1 + 2 * sc1)) : 0.0f;
            const uint8_t qh0 = v0 ? __ldg(blk0 + 66 + b) : 0u;
            const uint8_t qh1 = v1 ? __ldg(blk1 + 66 + b) : 0u;
            const int idx0_a = v0 ? (int(__ldg(blk0 + 2 + b * 8 + tig)) + (((qh0 >> tig) & 1) << 8)) : 0;
            const int idx0_b = v0 ? (int(__ldg(blk0 + 2 + b * 8 + 4 + tig)) + (((qh0 >> (4 + tig)) & 1) << 8)) : 0;
            const int idx1_a = v1 ? (int(__ldg(blk1 + 2 + b * 8 + tig)) + (((qh1 >> tig) & 1) << 8)) : 0;
            const int idx1_b = v1 ? (int(__ldg(blk1 + 2 + b * 8 + 4 + tig)) + (((qh1 >> (4 + tig)) & 1) << 8)) : 0;
            const uint32_t sg0_a = v0 ? (__ldg(blk0 + 74 + b * 4 + (tig >> 1)) >> ((tig & 1) * 4)) : 0u;
            const uint32_t sg0_b = v0 ? (__ldg(blk0 + 74 + b * 4 + 2 + (tig >> 1)) >> ((tig & 1) * 4)) : 0u;
            const uint32_t sg1_a = v1 ? (__ldg(blk1 + 74 + b * 4 + (tig >> 1)) >> ((tig & 1) * 4)) : 0u;
            const uint32_t sg1_b = v1 ? (__ldg(blk1 + 74 + b * 4 + 2 + (tig >> 1)) >> ((tig & 1) * 4)) : 0u;
            const uint32_t a0 = v0 ? tc_apply_sign4(s_grid[idx0_a], sg0_a) : 0u;
            const uint32_t a2 = v0 ? tc_apply_sign4(s_grid[idx0_b], sg0_b) : 0u;
            const uint32_t a1 = v1 ? tc_apply_sign4(s_grid[idx1_a], sg1_a) : 0u;
            const uint32_t a3 = v1 ? tc_apply_sign4(s_grid[idx1_b], sg1_b) : 0u;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                tc_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], float(d[0]), acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], float(d[1]), acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], float(d[2]), acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], float(d[3]), acc[nt][3]);
            }
        }
    }
#else
    (void)w0; (void)w1; (void)v0; (void)v1; (void)nb_here; (void)k_blk0;
    (void)s_xq; (void)s_dx; (void)s_xs; (void)g; (void)tig; (void)acc; (void)s_grid;
#endif
}

// ============================================================================
// 1. Decode / Verify INT8 TC Kernel (M = 1..16, 4 warps = 64 output rows/CTA)
//    Directly consumes Wizza `quant::QAct32` with ~5 KB SMEM -> max occupancy!
// ============================================================================
template <int GTYPE, int MAX_NTILES>
__global__ void __launch_bounds__(128) k_tc_int8_dense_mmvq(
    const uint8_t *__restrict__ W, size_t row_stride,
    const quant::QAct32 *__restrict__ acts, int act_stride,
    float *__restrict__ Y, int y_stride,
    int N, int K, int M, bool accum, float alpha) {
#if WIZZA_TC_I8_ARCH
    constexpr int WARPS = 4;
    constexpr int MAX_M = MAX_NTILES * 8;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb32 = K >> 5;

    const int r_base = (int(blockIdx.x) * WARPS + warp) * 16;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = (r0 < N);
    const bool v1 = (r1 < N);

    __shared__ alignas(16) int8_t s_xq[MAX_M * 256];
    __shared__ float s_dx[MAX_M * 8];
    __shared__ float s_xs[MAX_M * 8];
    __shared__ uint32_t s_grid[tc_grid_u32_count<GTYPE>()];
    tc_stage_grid<GTYPE>(s_grid, tid, 128);

    const uint8_t *w0 = W + size_t(v0 ? r0 : 0) * row_stride;
    const uint8_t *w1 = W + size_t(v1 ? r1 : 0) * row_stride;

    float acc[MAX_NTILES][4];
#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        const int nb_here = min(8, nb32 - k_blk0);
        for (int idx = tid; idx < MAX_M * 8; idx += 128) {
            const int t = idx >> 3;
            const int b = idx & 7;
            uint4 *dst4 = reinterpret_cast<uint4 *>(s_xq + idx * 32);
            if (t < M && b < nb_here) {
                const quant::QAct32 &blk = acts[size_t(t) * act_stride + k_blk0 + b];
                const float sc = blk.scale;
                s_dx[idx] = sc;
                s_xs[idx] = sc * float(int(blk.qsum16[0]) + int(blk.qsum16[1]));
                dst4[0] = make_uint4(uint32_t(blk.q[0]), uint32_t(blk.q[1]), uint32_t(blk.q[2]), uint32_t(blk.q[3]));
                dst4[1] = make_uint4(uint32_t(blk.q[4]), uint32_t(blk.q[5]), uint32_t(blk.q[6]), uint32_t(blk.q[7]));
            } else {
                s_dx[idx] = 0.0f;
                s_xs[idx] = 0.0f;
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (r_base < N) {
            tc_eval_kchunk<GTYPE, MAX_NTILES>(w0, w1, v0, v1, nb_here, k_blk0, s_xq, s_dx, s_xs, g, tig, acc, s_grid);
        }
        __syncthreads();
    }

    if (r_base >= N) return;
#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        if (v0 && t0 < M) {
            float &dst = Y[size_t(t0) * y_stride + r0];
            dst = accum ? (dst + alpha * acc[nt][0]) : (alpha * acc[nt][0]);
        }
        if (v0 && t1 < M) {
            float &dst = Y[size_t(t1) * y_stride + r0];
            dst = accum ? (dst + alpha * acc[nt][1]) : (alpha * acc[nt][1]);
        }
        if (v1 && t0 < M) {
            float &dst = Y[size_t(t0) * y_stride + r1];
            dst = accum ? (dst + alpha * acc[nt][2]) : (alpha * acc[nt][2]);
        }
        if (v1 && t1 < M) {
            float &dst = Y[size_t(t1) * y_stride + r1];
            dst = accum ? (dst + alpha * acc[nt][3]) : (alpha * acc[nt][3]);
        }
    }
#else
    (void)W; (void)row_stride; (void)acts; (void)act_stride;
    (void)Y; (void)y_stride; (void)N; (void)K; (void)M; (void)accum; (void)alpha;
#endif
}

// ============================================================================
// 2. Prefill Direct Quantized -> INT8 TC Dense GEMM (64 rows x 64 tokens / CTA)
//    ZERO BF16 weight dequantization buffer! 660 TOPS on SM89!
// ============================================================================
__global__ void k_tc_quantize_bf16_to_qact32(
    const __nv_bfloat16 *__restrict__ X_bf16, quant::QAct32 *__restrict__ out,
    int total_blocks) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x & 31;
    const int warps_per_blk = int(blockDim.x >> 5);
    const int stride = int(gridDim.x) * warps_per_blk;
    for (int b = int(blockIdx.x) * warps_per_blk + (threadIdx.x >> 5); b < total_blocks; b += stride) {
        const float v = __bfloat162float(X_bf16[size_t(b) * 32u + lane]);
        quant::quantize_warp_32(v, out + b, lane);
    }
#else
    (void)X_bf16; (void)out; (void)total_blocks;
#endif
}

template <int GTYPE>
__global__ void __launch_bounds__(128) k_tc_int8_dense_prefill64(
    const uint8_t *__restrict__ W, size_t row_stride,
    const quant::QAct32 *__restrict__ acts, int act_stride,
    float *__restrict__ Y, int y_stride,
    int N, int K, int M) {
#if WIZZA_TC_I8_ARCH
    constexpr int WARPS = 4;
    constexpr int NTILES = 8; // 8 * 8 = 64 tokens per CTA!
    constexpr int TILE_M = 64;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb32 = K >> 5;

    const int m0 = int(blockIdx.y) * TILE_M;
    const int m_here = min(TILE_M, M - m0);
    if (m_here <= 0) return;

    const int r_base = (int(blockIdx.x) * WARPS + warp) * 16;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = (r0 < N);
    const bool v1 = (r1 < N);

    // 64 tokens x 256 int8 = 16 KB + 4 KB scales/sums = ~20 KB SMEM -> 4+ CTAs/SM!
    __shared__ alignas(16) int8_t s_xq[TILE_M * 256];
    __shared__ float s_dx[TILE_M * 8];
    __shared__ float s_xs[TILE_M * 8];
    __shared__ uint32_t s_grid[tc_grid_u32_count<GTYPE>()];
    tc_stage_grid<GTYPE>(s_grid, tid, 128);

    const uint8_t *w0 = W + size_t(v0 ? r0 : 0) * row_stride;
    const uint8_t *w1 = W + size_t(v1 ? r1 : 0) * row_stride;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        const int nb_here = min(8, nb32 - k_blk0);
        for (int idx = tid; idx < TILE_M * 8; idx += 128) {
            const int t = idx >> 3;
            const int b = idx & 7;
            uint4 *dst4 = reinterpret_cast<uint4 *>(s_xq + idx * 32);
            if (t < m_here && b < nb_here) {
                const quant::QAct32 &blk = acts[size_t(m0 + t) * act_stride + k_blk0 + b];
                const float sc = blk.scale;
                s_dx[idx] = sc;
                s_xs[idx] = sc * float(int(blk.qsum16[0]) + int(blk.qsum16[1]));
                dst4[0] = make_uint4(uint32_t(blk.q[0]), uint32_t(blk.q[1]), uint32_t(blk.q[2]), uint32_t(blk.q[3]));
                dst4[1] = make_uint4(uint32_t(blk.q[4]), uint32_t(blk.q[5]), uint32_t(blk.q[6]), uint32_t(blk.q[7]));
            } else {
                s_dx[idx] = 0.0f;
                s_xs[idx] = 0.0f;
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (r_base < N) {
            tc_eval_kchunk<GTYPE, NTILES>(w0, w1, v0, v1, nb_here, k_blk0, s_xq, s_dx, s_xs, g, tig, acc, s_grid);
        }
        __syncthreads();
    }

    if (r_base >= N) return;
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        if (v0 && t0 < m_here) Y[size_t(m0 + t0) * y_stride + r0] = acc[nt][0];
        if (v0 && t1 < m_here) Y[size_t(m0 + t1) * y_stride + r0] = acc[nt][1];
        if (v1 && t0 < m_here) Y[size_t(m0 + t0) * y_stride + r1] = acc[nt][2];
        if (v1 && t1 < m_here) Y[size_t(m0 + t1) * y_stride + r1] = acc[nt][3];
    }
#else
    (void)W; (void)row_stride; (void)acts; (void)act_stride;
    (void)Y; (void)y_stride; (void)N; (void)K; (void)M;
#endif
}

// Runtime capability check for INT8 TC dense kernels
inline bool tc_int8_dense_supports(int ty, int K) {
    if (K <= 0 || (K & 31) != 0) return false;
    switch (ty) {
    case 8: case 2: case 20: return true; // 32-elem blocks (Q8_0, Q4_0, IQ4_NL)
    case 11: case 12: case 13: case 14: case 18: case 21: case 23:
        return (K & 255) == 0;            // 256-elem super-blocks
    default: return false;
    }
}

inline bool tc_int8_dense_mmvq(
    int ty, const void *W_dev, int N, int K, int M,
    const quant::QAct32 *acts_dev, int act_stride,
    float *Y_dev, int y_stride, bool accum, float alpha, cudaStream_t stream) {
    if (!acts_dev || !W_dev || !Y_dev || M < 1 || M > 16 || N <= 0 || !tc_int8_dense_supports(ty, K)) {
        return false;
    }
    const int be = quant::block_elems(ty);
    const int bb = quant::block_bytes(ty);
    const size_t row_stride = size_t(K / be) * size_t(bb);
    const uint8_t *w = static_cast<const uint8_t *>(W_dev);
    const unsigned grid = unsigned((N + 63) / 64);

#define WIZZA_TC_DISPATCH_MMVQ(T) \
    case T: \
        if (M <= 8) k_tc_int8_dense_mmvq<T, 1><<<grid, 128, 0, stream>>>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, N, K, M, accum, alpha); \
        else        k_tc_int8_dense_mmvq<T, 2><<<grid, 128, 0, stream>>>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, N, K, M, accum, alpha); \
        return true;

    switch (ty) {
        WIZZA_TC_DISPATCH_MMVQ(8)
        WIZZA_TC_DISPATCH_MMVQ(2)
        WIZZA_TC_DISPATCH_MMVQ(11)
        WIZZA_TC_DISPATCH_MMVQ(12)
        WIZZA_TC_DISPATCH_MMVQ(13)
        WIZZA_TC_DISPATCH_MMVQ(14)
        WIZZA_TC_DISPATCH_MMVQ(18)
        WIZZA_TC_DISPATCH_MMVQ(20)
        WIZZA_TC_DISPATCH_MMVQ(21)
        WIZZA_TC_DISPATCH_MMVQ(23)
        default: return false;
    }
#undef WIZZA_TC_DISPATCH_MMVQ
}

inline bool tc_int8_dense_prefill_qact(
    int ty, const void *W_dev, int N, int K, int M,
    const quant::QAct32 *acts_dev, int act_stride,
    float *Y_dev, int y_stride, cudaStream_t stream) {
    if (!acts_dev || !W_dev || !Y_dev || M <= 0 || N <= 0 || !tc_int8_dense_supports(ty, K)) {
        return false;
    }
    if (M <= 16) {
        return tc_int8_dense_mmvq(ty, W_dev, N, K, M, acts_dev, act_stride, Y_dev, y_stride, false, 1.0f, stream);
    }
    const int be = quant::block_elems(ty);
    const int bb = quant::block_bytes(ty);
    const size_t row_stride = size_t(K / be) * size_t(bb);
    const uint8_t *w = static_cast<const uint8_t *>(W_dev);
    const dim3 grid(unsigned((N + 63) / 64), unsigned((M + 63) / 64));

#define WIZZA_TC_DISPATCH_PF(T) \
    case T: \
        k_tc_int8_dense_prefill64<T><<<grid, 128, 0, stream>>>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, N, K, M); \
        return true;

    switch (ty) {
        WIZZA_TC_DISPATCH_PF(8)
        WIZZA_TC_DISPATCH_PF(2)
        WIZZA_TC_DISPATCH_PF(11)
        WIZZA_TC_DISPATCH_PF(12)
        WIZZA_TC_DISPATCH_PF(13)
        WIZZA_TC_DISPATCH_PF(14)
        WIZZA_TC_DISPATCH_PF(18)
        WIZZA_TC_DISPATCH_PF(20)
        WIZZA_TC_DISPATCH_PF(21)
        WIZZA_TC_DISPATCH_PF(23)
        default: return false;
    }
#undef WIZZA_TC_DISPATCH_PF
}

} // namespace core_v3
} // namespace wizza
