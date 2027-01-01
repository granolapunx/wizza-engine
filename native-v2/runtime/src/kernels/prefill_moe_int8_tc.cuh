#pragma once
// Wizza Native Runtime Core v5 — Fused On-The-Fly Dequant + INT8 Tensor-Core Prefill MoE
// 100% Wizza-owned clean-room CUDA (SM 80..121+: Ampere / Ada / Hopper / Blackwell).
//
// Core v5 Breakthroughs:
//   1. Zero-I2F MMA Accumulator Trick (`MAGIC = 0x4B400000` = 1.5 * 2^23):
//      Starts INT8 MMA C-register at 0x4B400000 -> converts exact int32 dot to FP32 in 1 FADD!
//   2. `ldmatrix.sync.aligned.m8n8.x4.shared.b16` fragment loads (4x fewer SMEM LSU instructions,
//      zero bank conflicts on 80-byte strides for both `sW` and `QAct64`!).
//   3. SMEM Codebook Staging (`sgrid`) for IQ2_XXS (2KB), IQ2_XS (4KB), IQ2_S (8KB), IQ3_XXS (1KB),
//      IQ3_S (2KB) -> eliminates random `__ldg` LUT stalls on Flash Next!
//   4. Double-Buffered Weights (`wg[2]`, `wu[2]`, `w[2]`) + `cp.async.cg` streaming activations
//      + `prefetch.global.L2` 2 K-stages ahead -> ONLY 1 `__syncthreads()` per 64-K stage!
//   5. 100% Zero Register Spills (`256` threads/CTA, verified via `ptxas -v`).
//   6. Supports 14 major MoE quant formats in ONE header:
//        Per-32 scale (m16n8k32): Q4_0(2), Q5_0(6), Q5_1(7), Q8_0(8), Q4_K(12), Q5_K(13),
//                                 IQ2_XXS(16), IQ3_XXS(18), IQ4_NL(20), IQ3_S(21), IQ4_XS(23), Q2_0(42)
//        Per-16 scale (m16n8k16): Q6_K(14), IQ2_XS(17), IQ2_S(22)
//      All other GGML formats seamlessly fall back to universal BF16 grouped TC MoE.

#include "prefill_tiles.cuh"
#include <cuda_runtime.h>
#include <stdint.h>

namespace wizza {
namespace core_v4 {

// 64-element INT8 activation block (exact 80 bytes = 5 x 16B aligned, 20 SMEM banks -> zero bank conflict!).
// Stores 64 signed int8 values in natural order, per-32 scales (d0, d1),
// and per-32 weighted sums (s0 = d0 * sum(qs[0..31]), s1 = d1 * sum(qs[32..63]))
// for exact Q4_K / Q5_K / Q5_1 minimum subtraction!
struct alignas(16) QAct64 {
    int8_t qs[64];
    float  d0;
    float  d1;
    float  s0;
    float  s1;
};
static_assert(sizeof(QAct64) == 80, "QAct64 must be 80 bytes");

inline bool supports_int8_moe_ty(int ty) {
    switch (ty) {
        case 2:  // Q4_0
        case 6:  // Q5_0
        case 7:  // Q5_1
        case 8:  // Q8_0
        case 12: // Q4_K
        case 13: // Q5_K
        case 14: // Q6_K
        case 16: // IQ2_XXS
        case 17: // IQ2_XS
        case 18: // IQ3_XXS
        case 20: // IQ4_NL
        case 21: // IQ3_S
        case 22: // IQ2_S
        case 23: // IQ4_XS
        case 42: // Q2_0
            return true;
        default:
            return false;
    }
}

// Quantize FP32 `x[M, K]` -> `QAct64 dst[M, K/64]` (1 warp = 32 lanes per 64-value block!).
// Grid = ((M * (K / 64) + 7) / 8), Block = 256 (8 warps/CTA).
__global__ void __launch_bounds__(256) k_quantize_qact64(
    const float *__restrict__ x, QAct64 *__restrict__ dst, size_t n_blocks) {
    const size_t wid = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= n_blocks) return;

    const float *xb = x + wid * 64u;
    const float v0 = xb[lane];
    const float v1 = xb[lane + 32];
    const float am0 = quant::d_warp_max_nonneg(fabsf(v0));
    const float am1 = quant::d_warp_max_nonneg(fabsf(v1));
    const float d0 = am0 / 127.0f;
    const float d1 = am1 / 127.0f;
    const float id0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
    const float id1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;

    const int q0 = (am0 > 0.0f) ? __float2int_rn(v0 * id0) : 0;
    const int q1 = (am1 > 0.0f) ? __float2int_rn(v1 * id1) : 0;

    int sum0 = q0, sum1 = q1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, off);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, off);
    }

    QAct64 *out = dst + wid;
    out->qs[lane]      = static_cast<int8_t>(q0);
    out->qs[lane + 32] = static_cast<int8_t>(q1);
    if (lane == 0) {
        out->d0 = d0;
        out->d1 = d1;
        out->s0 = d0 * float(sum0);
        out->s1 = d1 * float(sum1);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static constexpr int32_t kI8MagicBits = 0x4B400000; // 1.5 * 2^23 = 12,582,912.0f
static constexpr float   kI8MagicVal  = 12582912.0f;

__device__ __forceinline__ float i8_magic_to_f32(int32_t d) {
    return __int_as_float(d) - kI8MagicVal;
}

__device__ __forceinline__ void i8_cp_async16(void *smem_ptr, const void *glob_ptr, int src_bytes) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(glob_ptr), "r"(src_bytes));
}
__device__ __forceinline__ void i8_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void i8_cp_wait0()  { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void i8_prefetch_l2(const void *p) {
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p));
}

__device__ __forceinline__ void i8_ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_s8_m16n8k32_magic(
    int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    const int32_t m = kI8MagicBits;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(m), "r"(m), "r"(m), "r"(m));
}

__device__ __forceinline__ void mma_s8_m16n8k16_magic(
    int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    const int32_t m = kI8MagicBits;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0),
          "r"(m), "r"(m), "r"(m), "r"(m));
}

template<int TY>
__host__ __device__ constexpr bool is_per16_scale() {
    return (TY == 14 || TY == 17 || TY == 22);
}

template<int TY>
__host__ __device__ constexpr bool has_min_term() {
    return (TY == 7 || TY == 12 || TY == 13);
}

template<int TY>
__host__ __device__ constexpr int smem_grid_bytes() {
    if constexpr (TY == 16) return 256 * 8;   // IQ2_XXS: 2 KB
    if constexpr (TY == 17) return 512 * 8;   // IQ2_XS:  4 KB
    if constexpr (TY == 22) return 1024 * 8;  // IQ2_S:   8 KB
    if constexpr (TY == 18) return 256 * 4;   // IQ3_XXS: 1 KB
    if constexpr (TY == 21) return 512 * 4;   // IQ3_S:   2 KB
    return 16;                                // dummy (aligned)
}

template<int TY>
__device__ __forceinline__ void stage_smem_codebook(uint32_t *sgrid, int tid, int nthreads) {
    if constexpr (TY == 16) {
        const uint32_t *src = reinterpret_cast<const uint32_t *>(quant::dev_tbl::iq2xxs_grid);
        for (int i = tid; i < (256 * 2); i += nthreads) sgrid[i] = src[i];
    } else if constexpr (TY == 17) {
        const uint32_t *src = reinterpret_cast<const uint32_t *>(quant::dev_tbl::iq2xs_grid);
        for (int i = tid; i < (512 * 2); i += nthreads) sgrid[i] = src[i];
    } else if constexpr (TY == 22) {
        const uint32_t *src = reinterpret_cast<const uint32_t *>(quant::dev_tbl::iq2s_grid);
        for (int i = tid; i < (1024 * 2); i += nthreads) sgrid[i] = src[i];
    } else if constexpr (TY == 18) {
        const uint32_t *src = reinterpret_cast<const uint32_t *>(quant::dev_tbl::iq3xxs_grid);
        for (int i = tid; i < 256; i += nthreads) sgrid[i] = src[i];
    } else if constexpr (TY == 21) {
        const uint32_t *src = reinterpret_cast<const uint32_t *>(quant::dev_tbl::iq3s_grid);
        for (int i = tid; i < 512; i += nthreads) sgrid[i] = src[i];
    }
}

__device__ __forceinline__ size_t quant_row_bytes_dev(int ty, int K) {
    switch (ty) {
        case 2:  return size_t(K >> 5) * 18u;
        case 6:  return size_t(K >> 5) * 22u;
        case 7:  return size_t(K >> 5) * 24u;
        case 8:  return size_t(K >> 5) * 34u;
        case 12: return size_t(K >> 8) * 144u;
        case 13: return size_t(K >> 8) * 176u;
        case 14: return size_t(K >> 8) * 210u;
        case 16: return size_t(K >> 8) * 66u;
        case 17: return size_t(K >> 8) * 74u;
        case 18: return size_t(K >> 8) * 98u;
        case 20: return size_t(K >> 5) * 18u;
        case 21: return size_t(K >> 8) * 110u;
        case 22: return size_t(K >> 8) * 82u;
        case 23: return size_t(K >> 8) * 136u;
        case 42: return size_t(K >> 6) * 18u;
        default: return 0u;
    }
}

template<int TY>
__device__ __forceinline__ void prefetch_subblock32_l2(const uint8_t *row_ptr, int k32) {
    if constexpr (TY == 2 || TY == 20) i8_prefetch_l2(row_ptr + size_t(k32 >> 5) * 18u);
    else if constexpr (TY == 6)        i8_prefetch_l2(row_ptr + size_t(k32 >> 5) * 22u);
    else if constexpr (TY == 7)        i8_prefetch_l2(row_ptr + size_t(k32 >> 5) * 24u);
    else if constexpr (TY == 8)        i8_prefetch_l2(row_ptr + size_t(k32 >> 5) * 34u);
    else if constexpr (TY == 42)       i8_prefetch_l2(row_ptr + size_t(k32 >> 6) * 18u);
    else if constexpr (TY == 12)       i8_prefetch_l2(row_ptr + size_t(k32 >> 8) * 144u + (((k32 >> 5) & 7) >= 4 ? 64u : 0u));
    else if constexpr (TY == 13)       i8_prefetch_l2(row_ptr + size_t(k32 >> 8) * 176u + (((k32 >> 5) & 7) >= 4 ? 96u : 0u));
    else if constexpr (TY == 14)       i8_prefetch_l2(row_ptr + size_t(k32 >> 8) * 210u + (((k32 >> 5) & 7) >= 4 ? 128u : 0u));
    else if constexpr (TY == 16)       i8_prefetch_l2(row_ptr + size_t(k32 >> 8) * 66u);
    else if constexpr (TY == 17)       i8_prefetch_l2(row_ptr + size_t(k32 >> 8) * 74u);
    else if constexpr (TY == 18)       i8_prefetch_l2(row_ptr + size_t(k32 >> 8) * 98u);
    else if constexpr (TY == 21)       i8_prefetch_l2(row_ptr + size_t(k32 >> 8) * 110u);
    else if constexpr (TY == 22)       i8_prefetch_l2(row_ptr + size_t(k32 >> 8) * 82u);
    else if constexpr (TY == 23)       i8_prefetch_l2(row_ptr + size_t(k32 >> 8) * 136u + (((k32 >> 5) & 7) >= 4 ? 64u : 0u));
}

// Branchless 4-nibble IQ4_NL decode (register __byte_perm LUT, zero constant-cache serialization!).
__device__ __forceinline__ uint32_t iq4_lanes_fast(uint32_t nib4) {
    const uint32_t ids   = nib4 & 0x07070707u;
    const uint32_t pairs = (ids | (ids >> 4)) & 0x00770077u;
    const uint32_t idx   = pairs | (pairs >> 8);
    const uint32_t a     = __byte_perm(0xbfad9881u, 0xf6eaddcfu, idx);
    const uint32_t b     = __byte_perm(0x26190d01u, 0x71594535u, idx);
    const uint32_t high  = ((nib4 >> 3) & 0x01010101u) * 255u;
    return (a & ~high) | (b & high);
}

// Decode ONE 32-element sub-block into 8 uint32_t words (= 32 signed int8 in natural order),
// plus scale(s) `s0, s1` and min-term `m0`. Uses SMEM codebook `sgrid` for IQ2/IQ3 (zero global LUT miss!).
template<int TY>
__device__ __forceinline__ void decode_subblock32_s8(
    const uint8_t *row_ptr, int k32, const uint32_t *sgrid,
    uint32_t *dst_u32, float &s0, float &s1, float &m0) {
    m0 = 0.0f;
    if constexpr (TY == 23) { // IQ4_XS: 136B/256 (136 % 8 == 0 -> 8-byte aligned uint2 loads!)
        const int blk = k32 >> 8;
        const int g = (k32 >> 5) & 7;
        const uint8_t *p = row_ptr + size_t(blk) * 136u;
        const int sc = quant::d_nibble(p[4 + (g >> 1)], g) + 16 * int((quant::d_u16(p + 2) >> (2 * g)) & 3u) - 32;
        s0 = s1 = quant::d_half_at(p) * float(sc);
        const uint2 *qs2 = reinterpret_cast<const uint2 *>(p + 8 + g * 16);
        const uint2 w0 = __ldg(qs2 + 0);
        const uint2 w1 = __ldg(qs2 + 1);
        dst_u32[0] = iq4_lanes_fast(w0.x & 0x0F0F0F0Fu);
        dst_u32[4] = iq4_lanes_fast((w0.x >> 4) & 0x0F0F0F0Fu);
        dst_u32[1] = iq4_lanes_fast(w0.y & 0x0F0F0F0Fu);
        dst_u32[5] = iq4_lanes_fast((w0.y >> 4) & 0x0F0F0F0Fu);
        dst_u32[2] = iq4_lanes_fast(w1.x & 0x0F0F0F0Fu);
        dst_u32[6] = iq4_lanes_fast((w1.x >> 4) & 0x0F0F0F0Fu);
        dst_u32[3] = iq4_lanes_fast(w1.y & 0x0F0F0F0Fu);
        dst_u32[7] = iq4_lanes_fast((w1.y >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (TY == 20) { // IQ4_NL: 18B / 32
        const int blk = k32 >> 5;
        const uint8_t *p = row_ptr + size_t(blk) * 18u;
        s0 = s1 = quant::d_half_at(p);
        const uint8_t *qs = p + 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = quant::d_u32(qs + 4 * i);
            dst_u32[i]     = iq4_lanes_fast(w & 0x0F0F0F0Fu);
            dst_u32[4 + i] = iq4_lanes_fast((w >> 4) & 0x0F0F0F0Fu);
        }
    } else if constexpr (TY == 2) { // Q4_0: 18B / 32 (q - 8)
        const int blk = k32 >> 5;
        const uint8_t *p = row_ptr + size_t(blk) * 18u;
        s0 = s1 = quant::d_half_at(p);
        const uint8_t *qs = p + 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = quant::d_u32(qs + 4 * i);
            dst_u32[i]     = uint32_t(__vsub4(int(w & 0x0F0F0F0Fu), 0x08080808));
            dst_u32[4 + i] = uint32_t(__vsub4(int((w >> 4) & 0x0F0F0F0Fu), 0x08080808));
        }
    } else if constexpr (TY == 6) { // Q5_0: 22B / 32 (q - 16)
        const int blk = k32 >> 5;
        const uint8_t *p = row_ptr + size_t(blk) * 22u;
        s0 = s1 = quant::d_half_at(p);
        const uint32_t qh = quant::d_u32(p + 2);
        const uint8_t *qs = p + 6;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = quant::d_u32(qs + 4 * i);
            const uint32_t lo = ((qh >> (4 * i)) & 0xFu) * 0x00204081u;
            const uint32_t hi = ((qh >> (16 + 4 * i)) & 0xFu) * 0x00204081u;
            const uint32_t a = (w & 0x0F0F0F0Fu) | ((lo & 0x01010101u) << 4);
            const uint32_t b = ((w >> 4) & 0x0F0F0F0Fu) | ((hi & 0x01010101u) << 4);
            dst_u32[i]     = uint32_t(__vsub4(int(a), 0x10101010));
            dst_u32[4 + i] = uint32_t(__vsub4(int(b), 0x10101010));
        }
    } else if constexpr (TY == 7) { // Q5_1: 24B / 32 (d*q + m)
        const int blk = k32 >> 5;
        const uint8_t *p = row_ptr + size_t(blk) * 24u;
        s0 = s1 = quant::d_half_at(p);
        m0 = quant::d_half_at(p + 2);
        const uint32_t qh = quant::d_u32(p + 4);
        const uint8_t *qs = p + 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = quant::d_u32(qs + 4 * i);
            const uint32_t lo = ((qh >> (4 * i)) & 0xFu) * 0x00204081u;
            const uint32_t hi = ((qh >> (16 + 4 * i)) & 0xFu) * 0x00204081u;
            dst_u32[i]     = (w & 0x0F0F0F0Fu) | ((lo & 0x01010101u) << 4);
            dst_u32[4 + i] = ((w >> 4) & 0x0F0F0F0Fu) | ((hi & 0x01010101u) << 4);
        }
    } else if constexpr (TY == 12) { // Q4_K: 144B/256 (16-byte aligned uint4 loads!)
        const int blk = k32 >> 8;
        const int g = (k32 >> 5) & 7;
        const uint8_t *p = row_ptr + size_t(blk) * 144u;
        uint8_t sc, mn;
        quant::d_scale_min_k4(g, p + 4, &sc, &mn);
        s0 = s1 = quant::d_half_at(p) * float(sc);
        m0 = -(quant::d_half_at(p + 2) * float(mn));
        const uint4 *qs4 = reinterpret_cast<const uint4 *>(p + 16 + 32 * (g >> 1));
        const int sh = 4 * (g & 1);
        const uint4 v0 = __ldg(qs4 + 0);
        const uint4 v1 = __ldg(qs4 + 1);
        dst_u32[0] = (v0.x >> sh) & 0x0F0F0F0Fu;
        dst_u32[1] = (v0.y >> sh) & 0x0F0F0F0Fu;
        dst_u32[2] = (v0.z >> sh) & 0x0F0F0F0Fu;
        dst_u32[3] = (v0.w >> sh) & 0x0F0F0F0Fu;
        dst_u32[4] = (v1.x >> sh) & 0x0F0F0F0Fu;
        dst_u32[5] = (v1.y >> sh) & 0x0F0F0F0Fu;
        dst_u32[6] = (v1.z >> sh) & 0x0F0F0F0Fu;
        dst_u32[7] = (v1.w >> sh) & 0x0F0F0F0Fu;
    } else if constexpr (TY == 13) { // Q5_K: 176B/256 (16-byte aligned uint4 loads!)
        const int blk = k32 >> 8;
        const int g = (k32 >> 5) & 7;
        const uint8_t *p = row_ptr + size_t(blk) * 176u;
        uint8_t sc, mn;
        quant::d_scale_min_k4(g, p + 4, &sc, &mn);
        s0 = s1 = quant::d_half_at(p) * float(sc);
        m0 = -(quant::d_half_at(p + 2) * float(mn));
        const uint4 *qh4 = reinterpret_cast<const uint4 *>(p + 16);
        const uint4 *qs4 = reinterpret_cast<const uint4 *>(p + 48 + 32 * (g >> 1));
        const int sh = 4 * (g & 1);
        const uint4 v0 = __ldg(qs4 + 0), v1 = __ldg(qs4 + 1);
        const uint4 h0 = __ldg(qh4 + 0), h1 = __ldg(qh4 + 1);
        dst_u32[0] = ((v0.x >> sh) & 0x0F0F0F0Fu) | (((h0.x >> g) & 0x01010101u) << 4);
        dst_u32[1] = ((v0.y >> sh) & 0x0F0F0F0Fu) | (((h0.y >> g) & 0x01010101u) << 4);
        dst_u32[2] = ((v0.z >> sh) & 0x0F0F0F0Fu) | (((h0.z >> g) & 0x01010101u) << 4);
        dst_u32[3] = ((v0.w >> sh) & 0x0F0F0F0Fu) | (((h0.w >> g) & 0x01010101u) << 4);
        dst_u32[4] = ((v1.x >> sh) & 0x0F0F0F0Fu) | (((h1.x >> g) & 0x01010101u) << 4);
        dst_u32[5] = ((v1.y >> sh) & 0x0F0F0F0Fu) | (((h1.y >> g) & 0x01010101u) << 4);
        dst_u32[6] = ((v1.z >> sh) & 0x0F0F0F0Fu) | (((h1.z >> g) & 0x01010101u) << 4);
        dst_u32[7] = ((v1.w >> sh) & 0x0F0F0F0Fu) | (((h1.w >> g) & 0x01010101u) << 4);
    } else if constexpr (TY == 8) { // Q8_0: 34B / 32
        const int blk = k32 >> 5;
        const uint8_t *p = row_ptr + size_t(blk) * 34u;
        s0 = s1 = quant::d_half_at(p);
        const uint8_t *qs = p + 2;
#pragma unroll
        for (int i = 0; i < 8; ++i) dst_u32[i] = quant::d_u32(qs + 4 * i);
    } else if constexpr (TY == 42) { // Q2_0: 18B / 64 (code - 1 in [-1..2])
        const int blk = k32 >> 6;
        const int half = (k32 >> 5) & 1;
        const uint8_t *p = row_ptr + size_t(blk) * 18u;
        s0 = s1 = quant::d_half_at(p);
        const uint8_t *qs = p + 2 + half * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t b = qs[i];
            uint32_t packed = (b & 3u) | (((b >> 2) & 3u) << 8) | (((b >> 4) & 3u) << 16) | (((b >> 6) & 3u) << 24);
            dst_u32[i] = uint32_t(__vsub4(int(packed), 0x01010101));
        }
    } else if constexpr (TY == 16) { // IQ2_XXS: 66B / 256 (SMEM codebook!)
        const int blk = k32 >> 8;
        const int g = (k32 >> 5) & 7;
        const uint8_t *p = row_ptr + size_t(blk) * 66u;
        const uint8_t *r = p + 2 + 8 * g;
        const unsigned meta = quant::d_u32(r + 4);
        s0 = s1 = quant::d_half_at(p) * (0.5f + float(meta >> 28)) * 0.25f;
        const uint64_t *sg64 = reinterpret_cast<const uint64_t *>(sgrid);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const uint64_t grid = sg64[r[sub]];
            const unsigned sg = quant::d_sign7((meta >> (7 * sub)) & 127u);
            dst_u32[2 * sub + 0] = uint32_t(quant::d_apply_sign4(unsigned(grid), sg));
            dst_u32[2 * sub + 1] = uint32_t(quant::d_apply_sign4(unsigned(grid >> 32), sg >> 4));
        }
    } else if constexpr (TY == 22) { // IQ2_S: 82B / 256 (SMEM 8KB codebook!)
        const int blk = k32 >> 8;
        const int g = (k32 >> 5) & 7;
        const uint8_t *p = row_ptr + size_t(blk) * 82u;
        const float d = quant::d_half_at(p) * 0.25f;
        const uint8_t scb = p[74 + g];
        s0 = d * (0.5f + float(scb & 15u));
        s1 = d * (0.5f + float(scb >> 4));
        const uint8_t hi = p[66 + g];
        const uint64_t *sg64 = reinterpret_cast<const uint64_t *>(sgrid);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int oct = g * 4 + sub;
            const int code = p[2 + oct] + 256 * ((hi >> (2 * sub)) & 3);
            const uint64_t grid = sg64[code];
            const unsigned sg = p[34 + oct];
            dst_u32[2 * sub + 0] = uint32_t(quant::d_apply_sign4(unsigned(grid), sg));
            dst_u32[2 * sub + 1] = uint32_t(quant::d_apply_sign4(unsigned(grid >> 32), sg >> 4));
        }
    } else if constexpr (TY == 17) { // IQ2_XS: 74B / 256 (SMEM 4KB codebook!)
        const int blk = k32 >> 8;
        const int g = (k32 >> 5) & 7;
        const uint8_t *p = row_ptr + size_t(blk) * 74u;
        const float d = quant::d_half_at(p) * 0.25f;
        const uint8_t scb = p[66 + g];
        s0 = d * (0.5f + float(scb & 15u));
        s1 = d * (0.5f + float(scb >> 4));
        const uint64_t *sg64 = reinterpret_cast<const uint64_t *>(sgrid);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int oct = g * 4 + sub;
            const unsigned word = quant::d_u16(p + 2 + 2 * oct);
            const uint64_t grid = sg64[word & 511u];
            const unsigned sg = quant::d_sign7(word >> 9);
            dst_u32[2 * sub + 0] = uint32_t(quant::d_apply_sign4(unsigned(grid), sg));
            dst_u32[2 * sub + 1] = uint32_t(quant::d_apply_sign4(unsigned(grid >> 32), sg >> 4));
        }
    } else if constexpr (TY == 18) { // IQ3_XXS: 98B / 256 (SMEM 1KB codebook!)
        const int blk = k32 >> 8;
        const int g = (k32 >> 5) & 7;
        const uint8_t *p = row_ptr + size_t(blk) * 98u;
        const unsigned aux = quant::d_u32(p + 66 + 4 * g);
        s0 = s1 = quant::d_half_at(p) * (0.5f + float(aux >> 28)) * 0.5f;
        const uint8_t *qs = p + 2 + 8 * g;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const unsigned sg = quant::d_sign7((aux >> (7 * sub)) & 127u);
            dst_u32[2 * sub + 0] = uint32_t(quant::d_apply_sign4(sgrid[qs[2 * sub + 0]], sg));
            dst_u32[2 * sub + 1] = uint32_t(quant::d_apply_sign4(sgrid[qs[2 * sub + 1]], sg >> 4));
        }
    } else if constexpr (TY == 21) { // IQ3_S: 110B / 256 (SMEM 2KB codebook!)
        const int blk = k32 >> 8;
        const int g = (k32 >> 5) & 7;
        const uint8_t *p = row_ptr + size_t(blk) * 110u;
        const int sc = (p[106 + (g >> 1)] >> (4 * (g & 1))) & 15;
        s0 = s1 = quant::d_half_at(p) * float(1 + 2 * sc);
        const uint8_t *qs = p + 2 + 8 * g;
        const uint8_t qh = p[66 + g];
        const uint8_t *sgn = p + 74 + 4 * g;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const unsigned sg = sgn[sub];
            const int c0 = qs[2 * sub + 0] | (((qh >> (2 * sub + 0)) & 1) << 8);
            const int c1 = qs[2 * sub + 1] | (((qh >> (2 * sub + 1)) & 1) << 8);
            dst_u32[2 * sub + 0] = uint32_t(quant::d_apply_sign4(sgrid[c0], sg));
            dst_u32[2 * sub + 1] = uint32_t(quant::d_apply_sign4(sgrid[c1], sg >> 4));
        }
    } else if constexpr (TY == 14) { // Q6_K: 210B / 256
        const int blk = k32 >> 8;
        const int g = (k32 >> 5) & 7;
        const uint8_t *p = row_ptr + size_t(blk) * 210u;
        const float d = quant::d_half_at(p + 208);
        s0 = d * float(int8_t(p[192 + 2 * g + 0]));
        s1 = d * float(int8_t(p[192 + 2 * g + 1]));
        const uint8_t *ql = p + 64 * (g >> 2) + 32 * (g & 1);
        const uint8_t *qh = p + 128 + 32 * (g >> 2);
        const int lsh = 4 * ((g >> 1) & 1);
        const int hsh = 2 * (g & 3);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t lo = (quant::d_u32(ql + 4 * i) >> lsh) & 0x0F0F0F0Fu;
            uint32_t hi = (quant::d_u32(qh + 4 * i) >> hsh) & 0x03030303u;
            dst_u32[i] = uint32_t(__vsub4(int(lo | (hi << 4)), 0x20202020));
        }
    }
}

template<int TY>
__host__ __device__ constexpr bool has_reg_pf() {
    return (TY == 2 || TY == 16 || TY == 17 || TY == 18 || TY == 20 || TY == 21 || TY == 22 || TY == 23 || TY == 42);
}

struct RawSub32Reg { uint32_t w[5]; };

__device__ __forceinline__ uint32_t i8_ld16_ldg(const uint8_t *p) {
    return uint32_t(__ldg(reinterpret_cast<const uint16_t *>(p)));
}
__device__ __forceinline__ uint32_t i8_ld32_2_ldg(const uint8_t *p) {
    const uint16_t *u = reinterpret_cast<const uint16_t *>(p);
    return uint32_t(__ldg(u)) | (uint32_t(__ldg(u + 1)) << 16);
}
__device__ __forceinline__ uint32_t i8_unpack_ksigns(uint32_t v) {
    v &= 0xFFu;
    const uint32_t p = __popc(v) & 1u;
    return (v ^ (p << 7)) * 0x01010101u;
}
__device__ __forceinline__ void i8_apply_signed8(uint32_t gx, uint32_t gy, uint32_t s, uint32_t &qx, uint32_t &qy) {
    const uint32_t m0 = __vcmpne4(s & 0x08040201u, 0);
    const uint32_t m1 = __vcmpne4(s & 0x80402010u, 0);
    qx = uint32_t(__vsub4(int(gx ^ m0), int(m0)));
    qy = uint32_t(__vsub4(int(gy ^ m1), int(m1)));
}

// Wave C: 1-stage-ahead register-only raw weight prefetch (zero sgrid/SMEM contention during MMA!).
template<int TY>
__device__ __forceinline__ void prefetch_raw_sub32(const uint8_t *row_ptr, int k32, RawSub32Reg &r) {
    if constexpr (TY == 16) { // IQ2_XXS: 66B/256 (3 regs)
        const int blk = k32 >> 8, g = (k32 >> 5) & 7;
        const uint8_t *p = row_ptr + size_t(blk) * 66u;
        r.w[0] = i8_ld32_2_ldg(p + 2 + 8 * g);
        r.w[1] = i8_ld32_2_ldg(p + 6 + 8 * g);
        r.w[2] = i8_ld16_ldg(p);
    } else if constexpr (TY == 17) { // IQ2_XS: 74B/256 (3 regs)
        const int blk = k32 >> 8, g = (k32 >> 5) & 7;
        const uint8_t *p = row_ptr + size_t(blk) * 74u;
        r.w[0] = i8_ld32_2_ldg(p + 2 + 8 * g);
        r.w[1] = i8_ld32_2_ldg(p + 6 + 8 * g);
        r.w[2] = i8_ld16_ldg(p) | (uint32_t(__ldg(p + 66 + g)) << 16);
    } else if constexpr (TY == 22) { // IQ2_S: 82B/256 (3 regs)
        const int blk = k32 >> 8, g = (k32 >> 5) & 7;
        const uint8_t *p = row_ptr + size_t(blk) * 82u;
        r.w[0] = i8_ld32_2_ldg(p + 2 + 4 * g);
        r.w[1] = i8_ld32_2_ldg(p + 34 + 4 * g);
        r.w[2] = i8_ld16_ldg(p) | (uint32_t(__ldg(p + 66 + g)) << 16) | (uint32_t(__ldg(p + 74 + g)) << 24);
    } else if constexpr (TY == 18) { // IQ3_XXS: 98B/256 (4 regs)
        const int blk = k32 >> 8, g = (k32 >> 5) & 7;
        const uint8_t *p = row_ptr + size_t(blk) * 98u;
        r.w[0] = i8_ld32_2_ldg(p + 2 + 8 * g);
        r.w[1] = i8_ld32_2_ldg(p + 6 + 8 * g);
        r.w[2] = i8_ld32_2_ldg(p + 66 + 4 * g);
        r.w[3] = i8_ld16_ldg(p);
    } else if constexpr (TY == 21) { // IQ3_S: 110B/256 (4 regs)
        const int blk = k32 >> 8, g = (k32 >> 5) & 7;
        const uint8_t *p = row_ptr + size_t(blk) * 110u;
        r.w[0] = i8_ld32_2_ldg(p + 2 + 8 * g);
        r.w[1] = i8_ld32_2_ldg(p + 6 + 8 * g);
        r.w[2] = i8_ld32_2_ldg(p + 74 + 4 * g);
        r.w[3] = i8_ld16_ldg(p) | (uint32_t(__ldg(p + 66 + g)) << 16) |
                 (uint32_t((__ldg(p + 106 + (g >> 1)) >> (4 * (g & 1))) & 15u) << 24);
    } else if constexpr (TY == 23) { // IQ4_XS: 136B/256 (5 regs, 2x aligned uint2!)
        const int blk = k32 >> 8, g = (k32 >> 5) & 7;
        const uint8_t *p = row_ptr + size_t(blk) * 136u;
        const uint2 *q2 = reinterpret_cast<const uint2 *>(p + 8 + 16 * g);
        const uint2 v0 = __ldg(q2 + 0), v1 = __ldg(q2 + 1);
        r.w[0] = v0.x; r.w[1] = v0.y; r.w[2] = v1.x; r.w[3] = v1.y;
        const uint32_t ls = ((__ldg(p + 4 + (g >> 1)) >> (4 * (g & 1))) & 15u) |
                            (((i8_ld16_ldg(p + 2) >> (2 * g)) & 3u) << 4);
        r.w[4] = i8_ld16_ldg(p) | (ls << 16);
    } else if constexpr (TY == 20 || TY == 2) { // IQ4_NL / Q4_0: 18B/32 (5 regs)
        const uint8_t *p = row_ptr + size_t(k32 >> 5) * 18u;
        r.w[0] = i8_ld32_2_ldg(p + 2);
        r.w[1] = i8_ld32_2_ldg(p + 6);
        r.w[2] = i8_ld32_2_ldg(p + 10);
        r.w[3] = i8_ld32_2_ldg(p + 14);
        r.w[4] = i8_ld16_ldg(p);
    } else if constexpr (TY == 42) { // Q2_0: 18B/64 (3 regs)
        const int blk = k32 >> 6, half = (k32 >> 5) & 1;
        const uint8_t *p = row_ptr + size_t(blk) * 18u;
        r.w[0] = i8_ld32_2_ldg(p + 2 + half * 8);
        r.w[1] = i8_ld32_2_ldg(p + 6 + half * 8);
        r.w[2] = i8_ld16_ldg(p);
    }
}

template<int TY>
__device__ __forceinline__ void decode_raw_sub32_s8(
    const RawSub32Reg &r, const uint32_t *sgrid, uint32_t *dst_u32, float &s0, float &s1) {
    if constexpr (TY == 16) {
        const uint2 *g2 = reinterpret_cast<const uint2 *>(sgrid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g2[(r.w[0] >> (8 * l)) & 255u];
            i8_apply_signed8(e.x, e.y, i8_unpack_ksigns(r.w[1] >> (7 * l)), dst_u32[2 * l], dst_u32[2 * l + 1]);
        }
        s0 = s1 = __half2float(__ushort_as_half(uint16_t(r.w[2]))) * float((r.w[1] >> 27) | 1u) * 0.125f;
    } else if constexpr (TY == 17) {
        const uint2 *g2 = reinterpret_cast<const uint2 *>(sgrid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t c = (r.w[l >> 1] >> (16 * (l & 1))) & 0xFFFFu;
            const uint2 e = g2[c & 511u];
            i8_apply_signed8(e.x, e.y, i8_unpack_ksigns(c >> 9), dst_u32[2 * l], dst_u32[2 * l + 1]);
        }
        const float d = __half2float(__ushort_as_half(uint16_t(r.w[2])));
        const uint32_t sc = r.w[2] >> 16;
        s0 = d * float(2u * (sc & 15u) + 1u) * 0.125f;
        s1 = d * float(2u * ((sc >> 4) & 15u) + 1u) * 0.125f;
    } else if constexpr (TY == 22) {
        const uint2 *g2 = reinterpret_cast<const uint2 *>(sgrid);
        const uint32_t qh = (r.w[2] >> 16) & 255u;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g2[((r.w[0] >> (8 * l)) & 255u) | ((qh << (8 - 2 * l)) & 0x300u)];
            i8_apply_signed8(e.x, e.y, ((r.w[1] >> (8 * l)) & 255u) * 0x01010101u, dst_u32[2 * l], dst_u32[2 * l + 1]);
        }
        const float d = __half2float(__ushort_as_half(uint16_t(r.w[2])));
        const uint32_t sc = r.w[2] >> 24;
        s0 = d * float(2u * (sc & 15u) + 1u) * 0.125f;
        s1 = d * float(2u * ((sc >> 4) & 15u) + 1u) * 0.125f;
    } else if constexpr (TY == 18) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (r.w[l >> 1] >> (16 * (l & 1))) & 255u;
            const uint32_t i1 = (r.w[l >> 1] >> (16 * (l & 1) + 8)) & 255u;
            i8_apply_signed8(sgrid[i0], sgrid[i1], i8_unpack_ksigns(r.w[2] >> (7 * l)), dst_u32[2 * l], dst_u32[2 * l + 1]);
        }
        s0 = s1 = __half2float(__ushort_as_half(uint16_t(r.w[3]))) * float(2u * (r.w[2] >> 28) + 1u) * 0.25f;
    } else if constexpr (TY == 21) {
        const uint32_t qh = (r.w[3] >> 16) & 255u;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (r.w[l >> 1] >> (16 * (l & 1))) & 255u;
            const uint32_t i1 = (r.w[l >> 1] >> (16 * (l & 1) + 8)) & 255u;
            i8_apply_signed8(sgrid[i0 | ((qh << (8 - 2 * l)) & 256u)],
                             sgrid[i1 | ((qh << (7 - 2 * l)) & 256u)],
                             ((r.w[2] >> (8 * l)) & 255u) * 0x01010101u,
                             dst_u32[2 * l], dst_u32[2 * l + 1]);
        }
        s0 = s1 = __half2float(__ushort_as_half(uint16_t(r.w[3]))) * float(1u + 2u * (r.w[3] >> 24));
    } else if constexpr (TY == 23) {
        s0 = s1 = __half2float(__ushort_as_half(uint16_t(r.w[4]))) * float(int(r.w[4] >> 16) - 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst_u32[i]     = iq4_lanes_fast(r.w[i] & 0x0F0F0F0Fu);
            dst_u32[4 + i] = iq4_lanes_fast((r.w[i] >> 4) & 0x0F0F0F0Fu);
        }
    } else if constexpr (TY == 20) {
        s0 = s1 = __half2float(__ushort_as_half(uint16_t(r.w[4])));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst_u32[i]     = iq4_lanes_fast(r.w[i] & 0x0F0F0F0Fu);
            dst_u32[4 + i] = iq4_lanes_fast((r.w[i] >> 4) & 0x0F0F0F0Fu);
        }
    } else if constexpr (TY == 2) {
        s0 = s1 = __half2float(__ushort_as_half(uint16_t(r.w[4])));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst_u32[i]     = uint32_t(__vsub4(int(r.w[i] & 0x0F0F0F0Fu), 0x08080808));
            dst_u32[4 + i] = uint32_t(__vsub4(int((r.w[i] >> 4) & 0x0F0F0F0Fu), 0x08080808));
        }
    } else if constexpr (TY == 42) {
        s0 = s1 = __half2float(__ushort_as_half(uint16_t(r.w[2])));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t b = (r.w[i >> 2] >> (8 * (i & 3))) & 0xFFu;
            const uint32_t packed = (b & 3u) | (((b >> 2) & 3u) << 8) | (((b >> 4) & 3u) << 16) | (((b >> 6) & 3u) << 24);
            dst_u32[i] = uint32_t(__vsub4(int(packed), 0x01010101));
        }
    }
}

// Helper: execute one 64-K stage of `acc[2][2][4] += W_smem[64][64] @ Act_smem[64]^T` for warp `(wf, wn)`.
// Uses `ldmatrix.sync.aligned.m8n8.x4.shared.b16` + `MAGIC = 0x4B400000` (ZERO I2F!)!
template<int TY>
__device__ __forceinline__ void mma_stage64_accumulate(
    float (&acc)[2][2][4],
    const uint8_t (&sW)[64][80],
    const float (&sS)[64][4],
    const float (&sM)[has_min_term<TY>() ? 64 : 1][2],
    const QAct64 *sAct,
    int wf, int wn, int g, int t, int lm, int l8) {
    const int wm_base = wf * 32;
    const int tn_base = wn * 16;
    const int b_row = tn_base + 8 * (lm >> 1) + l8;
    const int b_col16 = 16 * (lm & 1);
    const int a_row_off = 8 * (lm & 1) + l8;
    const int a_col16 = 16 * (lm >> 1);

#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int k_off = h * 32;
        float da[2][2];
        float sa[2][2];
        (void)sa;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int tr0 = tn_base + ni * 8 + 2 * t;
            const int tr1 = tr0 + 1;
            da[ni][0] = (h == 0) ? sAct[tr0].d0 : sAct[tr0].d1;
            da[ni][1] = (h == 0) ? sAct[tr1].d0 : sAct[tr1].d1;
            if constexpr (has_min_term<TY>()) {
                sa[ni][0] = (h == 0) ? sAct[tr0].s0 : sAct[tr0].s1;
                sa[ni][1] = (h == 0) ? sAct[tr1].s0 : sAct[tr1].s1;
            }
        }

        // ONE `ldmatrix.x4` loads BOTH ni=0 (`b0, b1`) AND ni=1 (`b2, b3`) across 32 K-bytes!
        uint32_t b0, b1, b2, b3;
        i8_ldmatrix_x4(b0, b1, b2, b3, &sAct[b_row].qs[k_off + b_col16]);

        if constexpr (!is_per16_scale<TY>()) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t a0, a1, a2, a3;
                i8_ldmatrix_x4(a0, a1, a2, a3, &sW[wm_base + mi * 16 + a_row_off][k_off + a_col16]);
                const int wr0 = wm_base + mi * 16 + g;
                const int wr1 = wr0 + 8;
                const float ws0 = sS[wr0][2 * h];
                const float ws1 = sS[wr1][2 * h];
                int32_t d0[4], d1[4];
                mma_s8_m16n8k32_magic(d0, a0, a1, a2, a3, b0, b1);
                mma_s8_m16n8k32_magic(d1, a0, a1, a2, a3, b2, b3);
                acc[mi][0][0] = fmaf(ws0 * da[0][0], i8_magic_to_f32(d0[0]), acc[mi][0][0]);
                acc[mi][0][1] = fmaf(ws0 * da[0][1], i8_magic_to_f32(d0[1]), acc[mi][0][1]);
                acc[mi][0][2] = fmaf(ws1 * da[0][0], i8_magic_to_f32(d0[2]), acc[mi][0][2]);
                acc[mi][0][3] = fmaf(ws1 * da[0][1], i8_magic_to_f32(d0[3]), acc[mi][0][3]);
                acc[mi][1][0] = fmaf(ws0 * da[1][0], i8_magic_to_f32(d1[0]), acc[mi][1][0]);
                acc[mi][1][1] = fmaf(ws0 * da[1][1], i8_magic_to_f32(d1[1]), acc[mi][1][1]);
                acc[mi][1][2] = fmaf(ws1 * da[1][0], i8_magic_to_f32(d1[2]), acc[mi][1][2]);
                acc[mi][1][3] = fmaf(ws1 * da[1][1], i8_magic_to_f32(d1[3]), acc[mi][1][3]);
                if constexpr (has_min_term<TY>()) {
                    const float wm0 = sM[wr0][h];
                    const float wm1 = sM[wr1][h];
                    acc[mi][0][0] = fmaf(wm0, sa[0][0], acc[mi][0][0]);
                    acc[mi][0][1] = fmaf(wm0, sa[0][1], acc[mi][0][1]);
                    acc[mi][0][2] = fmaf(wm1, sa[0][0], acc[mi][0][2]);
                    acc[mi][0][3] = fmaf(wm1, sa[0][1], acc[mi][0][3]);
                    acc[mi][1][0] = fmaf(wm0, sa[1][0], acc[mi][1][0]);
                    acc[mi][1][1] = fmaf(wm0, sa[1][1], acc[mi][1][1]);
                    acc[mi][1][2] = fmaf(wm1, sa[1][0], acc[mi][1][2]);
                    acc[mi][1][3] = fmaf(wm1, sa[1][1], acc[mi][1][3]);
                }
            }
        } else {
            // Per-16 scale (IQ2_S, IQ2_XS, Q6_K): same single `ldmatrix.x4` feeds TWO exact m16n8k16 MMAs!
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t a0, a1, a2, a3;
                i8_ldmatrix_x4(a0, a1, a2, a3, &sW[wm_base + mi * 16 + a_row_off][k_off + a_col16]);
                const int wr0 = wm_base + mi * 16 + g;
                const int wr1 = wr0 + 8;
                // First 16-elem sub-block (a0, a1) with (b0, b2)
                {
                    const float ws0 = sS[wr0][2 * h + 0];
                    const float ws1 = sS[wr1][2 * h + 0];
                    int32_t d0[4], d1[4];
                    mma_s8_m16n8k16_magic(d0, a0, a1, b0);
                    mma_s8_m16n8k16_magic(d1, a0, a1, b2);
                    acc[mi][0][0] = fmaf(ws0 * da[0][0], i8_magic_to_f32(d0[0]), acc[mi][0][0]);
                    acc[mi][0][1] = fmaf(ws0 * da[0][1], i8_magic_to_f32(d0[1]), acc[mi][0][1]);
                    acc[mi][0][2] = fmaf(ws1 * da[0][0], i8_magic_to_f32(d0[2]), acc[mi][0][2]);
                    acc[mi][0][3] = fmaf(ws1 * da[0][1], i8_magic_to_f32(d0[3]), acc[mi][0][3]);
                    acc[mi][1][0] = fmaf(ws0 * da[1][0], i8_magic_to_f32(d1[0]), acc[mi][1][0]);
                    acc[mi][1][1] = fmaf(ws0 * da[1][1], i8_magic_to_f32(d1[1]), acc[mi][1][1]);
                    acc[mi][1][2] = fmaf(ws1 * da[1][0], i8_magic_to_f32(d1[2]), acc[mi][1][2]);
                    acc[mi][1][3] = fmaf(ws1 * da[1][1], i8_magic_to_f32(d1[3]), acc[mi][1][3]);
                }
                // Second 16-elem sub-block (a2, a3) with (b1, b3)
                {
                    const float ws0 = sS[wr0][2 * h + 1];
                    const float ws1 = sS[wr1][2 * h + 1];
                    int32_t d0[4], d1[4];
                    mma_s8_m16n8k16_magic(d0, a2, a3, b1);
                    mma_s8_m16n8k16_magic(d1, a2, a3, b3);
                    acc[mi][0][0] = fmaf(ws0 * da[0][0], i8_magic_to_f32(d0[0]), acc[mi][0][0]);
                    acc[mi][0][1] = fmaf(ws0 * da[0][1], i8_magic_to_f32(d0[1]), acc[mi][0][1]);
                    acc[mi][0][2] = fmaf(ws1 * da[0][0], i8_magic_to_f32(d0[2]), acc[mi][0][2]);
                    acc[mi][0][3] = fmaf(ws1 * da[0][1], i8_magic_to_f32(d0[3]), acc[mi][0][3]);
                    acc[mi][1][0] = fmaf(ws0 * da[1][0], i8_magic_to_f32(d1[0]), acc[mi][1][0]);
                    acc[mi][1][1] = fmaf(ws0 * da[1][1], i8_magic_to_f32(d1[1]), acc[mi][1][1]);
                    acc[mi][1][2] = fmaf(ws1 * da[1][0], i8_magic_to_f32(d1[2]), acc[mi][1][2]);
                    acc[mi][1][3] = fmaf(ws1 * da[1][1], i8_magic_to_f32(d1[3]), acc[mi][1][3]);
                }
            }
        }
    }
}

#endif // __CUDA_ARCH__ >= 800

// ============================================================================
// Kernel 1: Fused Gate + Up + SwiGLU -> `QAct64` (64 tokens x 64 features, 256 threads = 8 warps!)
// Core v5: Double-buffered `wg[2]`/`wu[2]` (1 barrier/stage!) + `ldmatrix.x4` + `MAGIC` + SMEM codebook + L2 prefetch!
// ============================================================================
template<int TY>
__global__ void __launch_bounds__(256, 2) k_moe_int8_gate_up_swiglu(
    const QAct64 *__restrict__ A_all,
    const uint8_t *__restrict__ W_gate_batch,
    const uint8_t *__restrict__ W_up_batch,
    size_t exp_bytes,
    const runtime::MoeTile *__restrict__ tiles,
    const int *__restrict__ n_tiles_ptr,
    int Fm, int H,
    const int *__restrict__ sorted_tok,
    QAct64 *__restrict__ out_mid_q8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) return;
    const runtime::MoeTile td = tiles[tile_idx];
    const int f0 = blockIdx.x * 64;
    if (f0 >= Fm) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wf = wid & 1;   // 0..1 -> 32 features each
    const int wn = wid >> 1;  // 0..3 -> 16 tokens each
    const int g = lane >> 2;
    const int t = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;
    const int M_tile = td.rows;
    const int K64 = H >> 6;
    const size_t row_b = quant_row_bytes_dev(TY, H);

    constexpr int M_ROWS = has_min_term<TY>() ? 64 : 1;
    union Smem {
        struct {
            QAct64  act[2][64];          // 10,240 B
            uint8_t wg[2][64][80];       // 10,240 B (double-buffered -> 1 barrier/stage!)
            uint8_t wu[2][64][80];       // 10,240 B
            float   sg[2][64][4];        //  2,048 B
            float   su[2][64][4];        //  2,048 B
            float   mg[2][M_ROWS][2];    //  1,024 B (only for min-term quants)
            float   mu[2][M_ROWS][2];    //  1,024 B
        } pipe;                          // 34,816 B (36,864 B w/ min)
        float swiglu[64][65];            // 16,640 B (aliased for epilogue QAct64 quantization!)
    };
    __shared__ __align__(16) Smem sm;
    __shared__ __align__(16) uint32_t sgrid[smem_grid_bytes<TY>() / 4];
    __shared__ int s_src_row[64];

    stage_smem_codebook<TY>(sgrid, tid, 256);
    if (tid < 64) {
        s_src_row[tid] = (tid < M_tile)
            ? (sorted_tok ? sorted_tok[td.row_start + tid] : (td.row_start + tid))
            : 0;
    }
    __syncthreads();

    const uint8_t *wg_exp = W_gate_batch + size_t(td.local_e) * exp_bytes;
    const uint8_t *wu_exp = W_up_batch   + size_t(td.local_e) * exp_bytes;

    const bool is_up = (tid >= 128);
    const int local = tid & 127;
    const int dec_wr = local >> 1;
    const int dec_h  = local & 1;
    const int dec_gf = f0 + dec_wr;
    const uint8_t *dec_row_ptr = (dec_gf < Fm)
        ? ((is_up ? wu_exp : wg_exp) + size_t(dec_gf) * row_b)
        : nullptr;

    auto issue_act = [&](int stg, int k_blk) {
        for (int c = tid; c < 64 * 5; c += 256) {
            const int r = c / 5;
            const int q = c % 5;
            const int src_r = s_src_row[r];
            const uint8_t *src = reinterpret_cast<const uint8_t *>(A_all + size_t(src_r) * K64 + k_blk) + q * 16;
            uint8_t *dst = reinterpret_cast<uint8_t *>(&sm.pipe.act[stg][r]) + q * 16;
            i8_cp_async16(dst, src, (r < M_tile) ? 16 : 0);
        }
        i8_cp_commit();
    };

    [[maybe_unused]] auto load_gate_up = [&](int stg, int k_blk) {
        uint32_t *dst_u32 = reinterpret_cast<uint32_t *>(
            is_up ? &sm.pipe.wu[stg][dec_wr][dec_h * 32] : &sm.pipe.wg[stg][dec_wr][dec_h * 32]);
        float (&dst_s)[64][4] = is_up ? sm.pipe.su[stg] : sm.pipe.sg[stg];
        if (dec_row_ptr) {
            float sc0 = 0.0f, sc1 = 0.0f, mn0 = 0.0f;
            decode_subblock32_s8<TY>(dec_row_ptr, k_blk * 64 + dec_h * 32, sgrid, dst_u32, sc0, sc1, mn0);
            dst_s[dec_wr][2 * dec_h + 0] = sc0;
            dst_s[dec_wr][2 * dec_h + 1] = sc1;
            if constexpr (has_min_term<TY>()) {
                (is_up ? sm.pipe.mu[stg] : sm.pipe.mg[stg])[dec_wr][dec_h] = mn0;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) dst_u32[i] = 0u;
            dst_s[dec_wr][2 * dec_h + 0] = 0.0f;
            dst_s[dec_wr][2 * dec_h + 1] = 0.0f;
            if constexpr (has_min_term<TY>()) {
                (is_up ? sm.pipe.mu[stg] : sm.pipe.mg[stg])[dec_wr][dec_h] = 0.0f;
            }
        }
    };

    float acc_g[2][2][4] = {};
    float acc_u[2][2][4] = {};
    const int wm_base = wf * 32;
    const int tn_base = wn * 16;
    const int b_row = tn_base + 8 * (lm >> 1) + l8;
    const int b_col16 = 16 * (lm & 1);
    const int a_row_off = 8 * (lm & 1) + l8;
    const int a_col16 = 16 * (lm >> 1);

    [[maybe_unused]] RawSub32Reg rw_cur, rw_nxt;
    if constexpr (has_reg_pf<TY>()) {
        if (dec_row_ptr) prefetch_raw_sub32<TY>(dec_row_ptr, dec_h * 32, rw_cur);
    }
    issue_act(0, 0);
    if constexpr (has_reg_pf<TY>()) {
        uint32_t *dst_u32 = reinterpret_cast<uint32_t *>(
            is_up ? &sm.pipe.wu[0][dec_wr][dec_h * 32] : &sm.pipe.wg[0][dec_wr][dec_h * 32]);
        float (&dst_s)[64][4] = is_up ? sm.pipe.su[0] : sm.pipe.sg[0];
        if (dec_row_ptr) {
            float sc0 = 0.0f, sc1 = 0.0f;
            decode_raw_sub32_s8<TY>(rw_cur, sgrid, dst_u32, sc0, sc1);
            dst_s[dec_wr][2 * dec_h + 0] = sc0;
            dst_s[dec_wr][2 * dec_h + 1] = sc1;
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) dst_u32[i] = 0u;
            dst_s[dec_wr][2 * dec_h + 0] = 0.0f;
            dst_s[dec_wr][2 * dec_h + 1] = 0.0f;
        }
    } else {
        if (dec_row_ptr && K64 > 1) prefetch_subblock32_l2<TY>(dec_row_ptr, 64 + dec_h * 32);
        load_gate_up(0, 0);
    }
    i8_cp_wait0();
    __syncthreads();

    for (int k_blk = 0; k_blk < K64; ++k_blk) {
        const int cur = k_blk & 1;
        const int nxt = cur ^ 1;
        if (k_blk + 1 < K64) {
            issue_act(nxt, k_blk + 1);
            if constexpr (has_reg_pf<TY>()) {
                if (dec_row_ptr) prefetch_raw_sub32<TY>(dec_row_ptr, (k_blk + 1) * 64 + dec_h * 32, rw_nxt);
            } else {
                if (dec_row_ptr && k_blk + 2 < K64) {
                    prefetch_subblock32_l2<TY>(dec_row_ptr, (k_blk + 2) * 64 + dec_h * 32);
                }
            }
        }

        const QAct64 *sAct = sm.pipe.act[cur];
        // Fused Gate + Up accumulation: ONE `ldmatrix.x4` loads `sAct` for BOTH Gate & Up!
#pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            const int k_off = h * 32;
            float da[2][2], sa[2][2];
            (void)sa;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int tr0 = tn_base + ni * 8 + 2 * t;
                da[ni][0] = (h == 0) ? sAct[tr0].d0     : sAct[tr0].d1;
                da[ni][1] = (h == 0) ? sAct[tr0 + 1].d0 : sAct[tr0 + 1].d1;
                if constexpr (has_min_term<TY>()) {
                    sa[ni][0] = (h == 0) ? sAct[tr0].s0     : sAct[tr0].s1;
                    sa[ni][1] = (h == 0) ? sAct[tr0 + 1].s0 : sAct[tr0 + 1].s1;
                }
            }
            uint32_t b0, b1, b2, b3;
            i8_ldmatrix_x4(b0, b1, b2, b3, &sAct[b_row].qs[k_off + b_col16]);

            if constexpr (!is_per16_scale<TY>()) {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int wr0 = wm_base + mi * 16 + g;
                    const int wr1 = wr0 + 8;
                    uint32_t ga0, ga1, ga2, ga3;
                    i8_ldmatrix_x4(ga0, ga1, ga2, ga3, &sm.pipe.wg[cur][wm_base + mi * 16 + a_row_off][k_off + a_col16]);
                    const float gws0 = sm.pipe.sg[cur][wr0][2 * h], gws1 = sm.pipe.sg[cur][wr1][2 * h];
                    int32_t dg0[4], dg1[4];
                    mma_s8_m16n8k32_magic(dg0, ga0, ga1, ga2, ga3, b0, b1);
                    mma_s8_m16n8k32_magic(dg1, ga0, ga1, ga2, ga3, b2, b3);
                    acc_g[mi][0][0] = fmaf(gws0 * da[0][0], i8_magic_to_f32(dg0[0]), acc_g[mi][0][0]);
                    acc_g[mi][0][1] = fmaf(gws0 * da[0][1], i8_magic_to_f32(dg0[1]), acc_g[mi][0][1]);
                    acc_g[mi][0][2] = fmaf(gws1 * da[0][0], i8_magic_to_f32(dg0[2]), acc_g[mi][0][2]);
                    acc_g[mi][0][3] = fmaf(gws1 * da[0][1], i8_magic_to_f32(dg0[3]), acc_g[mi][0][3]);
                    acc_g[mi][1][0] = fmaf(gws0 * da[1][0], i8_magic_to_f32(dg1[0]), acc_g[mi][1][0]);
                    acc_g[mi][1][1] = fmaf(gws0 * da[1][1], i8_magic_to_f32(dg1[1]), acc_g[mi][1][1]);
                    acc_g[mi][1][2] = fmaf(gws1 * da[1][0], i8_magic_to_f32(dg1[2]), acc_g[mi][1][2]);
                    acc_g[mi][1][3] = fmaf(gws1 * da[1][1], i8_magic_to_f32(dg1[3]), acc_g[mi][1][3]);
                    if constexpr (has_min_term<TY>()) {
                        const float gwm0 = sm.pipe.mg[cur][wr0][h], gwm1 = sm.pipe.mg[cur][wr1][h];
                        acc_g[mi][0][0] = fmaf(gwm0, sa[0][0], acc_g[mi][0][0]);
                        acc_g[mi][0][1] = fmaf(gwm0, sa[0][1], acc_g[mi][0][1]);
                        acc_g[mi][0][2] = fmaf(gwm1, sa[0][0], acc_g[mi][0][2]);
                        acc_g[mi][0][3] = fmaf(gwm1, sa[0][1], acc_g[mi][0][3]);
                        acc_g[mi][1][0] = fmaf(gwm0, sa[1][0], acc_g[mi][1][0]);
                        acc_g[mi][1][1] = fmaf(gwm0, sa[1][1], acc_g[mi][1][1]);
                        acc_g[mi][1][2] = fmaf(gwm1, sa[1][0], acc_g[mi][1][2]);
                        acc_g[mi][1][3] = fmaf(gwm1, sa[1][1], acc_g[mi][1][3]);
                    }
                    uint32_t ua0, ua1, ua2, ua3;
                    i8_ldmatrix_x4(ua0, ua1, ua2, ua3, &sm.pipe.wu[cur][wm_base + mi * 16 + a_row_off][k_off + a_col16]);
                    const float uws0 = sm.pipe.su[cur][wr0][2 * h], uws1 = sm.pipe.su[cur][wr1][2 * h];
                    int32_t du0[4], du1[4];
                    mma_s8_m16n8k32_magic(du0, ua0, ua1, ua2, ua3, b0, b1);
                    mma_s8_m16n8k32_magic(du1, ua0, ua1, ua2, ua3, b2, b3);
                    acc_u[mi][0][0] = fmaf(uws0 * da[0][0], i8_magic_to_f32(du0[0]), acc_u[mi][0][0]);
                    acc_u[mi][0][1] = fmaf(uws0 * da[0][1], i8_magic_to_f32(du0[1]), acc_u[mi][0][1]);
                    acc_u[mi][0][2] = fmaf(uws1 * da[0][0], i8_magic_to_f32(du0[2]), acc_u[mi][0][2]);
                    acc_u[mi][0][3] = fmaf(uws1 * da[0][1], i8_magic_to_f32(du0[3]), acc_u[mi][0][3]);
                    acc_u[mi][1][0] = fmaf(uws0 * da[1][0], i8_magic_to_f32(du1[0]), acc_u[mi][1][0]);
                    acc_u[mi][1][1] = fmaf(uws0 * da[1][1], i8_magic_to_f32(du1[1]), acc_u[mi][1][1]);
                    acc_u[mi][1][2] = fmaf(uws1 * da[1][0], i8_magic_to_f32(du1[2]), acc_u[mi][1][2]);
                    acc_u[mi][1][3] = fmaf(uws1 * da[1][1], i8_magic_to_f32(du1[3]), acc_u[mi][1][3]);
                    if constexpr (has_min_term<TY>()) {
                        const float uwm0 = sm.pipe.mu[cur][wr0][h], uwm1 = sm.pipe.mu[cur][wr1][h];
                        acc_u[mi][0][0] = fmaf(uwm0, sa[0][0], acc_u[mi][0][0]);
                        acc_u[mi][0][1] = fmaf(uwm0, sa[0][1], acc_u[mi][0][1]);
                        acc_u[mi][0][2] = fmaf(uwm1, sa[0][0], acc_u[mi][0][2]);
                        acc_u[mi][0][3] = fmaf(uwm1, sa[0][1], acc_u[mi][0][3]);
                        acc_u[mi][1][0] = fmaf(uwm0, sa[1][0], acc_u[mi][1][0]);
                        acc_u[mi][1][1] = fmaf(uwm0, sa[1][1], acc_u[mi][1][1]);
                        acc_u[mi][1][2] = fmaf(uwm1, sa[1][0], acc_u[mi][1][2]);
                        acc_u[mi][1][3] = fmaf(uwm1, sa[1][1], acc_u[mi][1][3]);
                    }
                }
            } else {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int wr0 = wm_base + mi * 16 + g;
                    const int wr1 = wr0 + 8;
                    uint32_t ga0, ga1, ga2, ga3;
                    i8_ldmatrix_x4(ga0, ga1, ga2, ga3, &sm.pipe.wg[cur][wm_base + mi * 16 + a_row_off][k_off + a_col16]);
                    {
                        const float gws0 = sm.pipe.sg[cur][wr0][2 * h + 0], gws1 = sm.pipe.sg[cur][wr1][2 * h + 0];
                        int32_t dg0[4], dg1[4];
                        mma_s8_m16n8k16_magic(dg0, ga0, ga1, b0);
                        mma_s8_m16n8k16_magic(dg1, ga0, ga1, b2);
                        acc_g[mi][0][0] = fmaf(gws0 * da[0][0], i8_magic_to_f32(dg0[0]), acc_g[mi][0][0]);
                        acc_g[mi][0][1] = fmaf(gws0 * da[0][1], i8_magic_to_f32(dg0[1]), acc_g[mi][0][1]);
                        acc_g[mi][0][2] = fmaf(gws1 * da[0][0], i8_magic_to_f32(dg0[2]), acc_g[mi][0][2]);
                        acc_g[mi][0][3] = fmaf(gws1 * da[0][1], i8_magic_to_f32(dg0[3]), acc_g[mi][0][3]);
                        acc_g[mi][1][0] = fmaf(gws0 * da[1][0], i8_magic_to_f32(dg1[0]), acc_g[mi][1][0]);
                        acc_g[mi][1][1] = fmaf(gws0 * da[1][1], i8_magic_to_f32(dg1[1]), acc_g[mi][1][1]);
                        acc_g[mi][1][2] = fmaf(gws1 * da[1][0], i8_magic_to_f32(dg1[2]), acc_g[mi][1][2]);
                        acc_g[mi][1][3] = fmaf(gws1 * da[1][1], i8_magic_to_f32(dg1[3]), acc_g[mi][1][3]);
                    }
                    {
                        const float gws0 = sm.pipe.sg[cur][wr0][2 * h + 1], gws1 = sm.pipe.sg[cur][wr1][2 * h + 1];
                        int32_t dg0[4], dg1[4];
                        mma_s8_m16n8k16_magic(dg0, ga2, ga3, b1);
                        mma_s8_m16n8k16_magic(dg1, ga2, ga3, b3);
                        acc_g[mi][0][0] = fmaf(gws0 * da[0][0], i8_magic_to_f32(dg0[0]), acc_g[mi][0][0]);
                        acc_g[mi][0][1] = fmaf(gws0 * da[0][1], i8_magic_to_f32(dg0[1]), acc_g[mi][0][1]);
                        acc_g[mi][0][2] = fmaf(gws1 * da[0][0], i8_magic_to_f32(dg0[2]), acc_g[mi][0][2]);
                        acc_g[mi][0][3] = fmaf(gws1 * da[0][1], i8_magic_to_f32(dg0[3]), acc_g[mi][0][3]);
                        acc_g[mi][1][0] = fmaf(gws0 * da[1][0], i8_magic_to_f32(dg1[0]), acc_g[mi][1][0]);
                        acc_g[mi][1][1] = fmaf(gws0 * da[1][1], i8_magic_to_f32(dg1[1]), acc_g[mi][1][1]);
                        acc_g[mi][1][2] = fmaf(gws1 * da[1][0], i8_magic_to_f32(dg1[2]), acc_g[mi][1][2]);
                        acc_g[mi][1][3] = fmaf(gws1 * da[1][1], i8_magic_to_f32(dg1[3]), acc_g[mi][1][3]);
                    }
                    uint32_t ua0, ua1, ua2, ua3;
                    i8_ldmatrix_x4(ua0, ua1, ua2, ua3, &sm.pipe.wu[cur][wm_base + mi * 16 + a_row_off][k_off + a_col16]);
                    {
                        const float uws0 = sm.pipe.su[cur][wr0][2 * h + 0], uws1 = sm.pipe.su[cur][wr1][2 * h + 0];
                        int32_t du0[4], du1[4];
                        mma_s8_m16n8k16_magic(du0, ua0, ua1, b0);
                        mma_s8_m16n8k16_magic(du1, ua0, ua1, b2);
                        acc_u[mi][0][0] = fmaf(uws0 * da[0][0], i8_magic_to_f32(du0[0]), acc_u[mi][0][0]);
                        acc_u[mi][0][1] = fmaf(uws0 * da[0][1], i8_magic_to_f32(du0[1]), acc_u[mi][0][1]);
                        acc_u[mi][0][2] = fmaf(uws1 * da[0][0], i8_magic_to_f32(du0[2]), acc_u[mi][0][2]);
                        acc_u[mi][0][3] = fmaf(uws1 * da[0][1], i8_magic_to_f32(du0[3]), acc_u[mi][0][3]);
                        acc_u[mi][1][0] = fmaf(uws0 * da[1][0], i8_magic_to_f32(du1[0]), acc_u[mi][1][0]);
                        acc_u[mi][1][1] = fmaf(uws0 * da[1][1], i8_magic_to_f32(du1[1]), acc_u[mi][1][1]);
                        acc_u[mi][1][2] = fmaf(uws1 * da[1][0], i8_magic_to_f32(du1[2]), acc_u[mi][1][2]);
                        acc_u[mi][1][3] = fmaf(uws1 * da[1][1], i8_magic_to_f32(du1[3]), acc_u[mi][1][3]);
                    }
                    {
                        const float uws0 = sm.pipe.su[cur][wr0][2 * h + 1], uws1 = sm.pipe.su[cur][wr1][2 * h + 1];
                        int32_t du0[4], du1[4];
                        mma_s8_m16n8k16_magic(du0, ua2, ua3, b1);
                        mma_s8_m16n8k16_magic(du1, ua2, ua3, b3);
                        acc_u[mi][0][0] = fmaf(uws0 * da[0][0], i8_magic_to_f32(du0[0]), acc_u[mi][0][0]);
                        acc_u[mi][0][1] = fmaf(uws0 * da[0][1], i8_magic_to_f32(du0[1]), acc_u[mi][0][1]);
                        acc_u[mi][0][2] = fmaf(uws1 * da[0][0], i8_magic_to_f32(du0[2]), acc_u[mi][0][2]);
                        acc_u[mi][0][3] = fmaf(uws1 * da[0][1], i8_magic_to_f32(du0[3]), acc_u[mi][0][3]);
                        acc_u[mi][1][0] = fmaf(uws0 * da[1][0], i8_magic_to_f32(du1[0]), acc_u[mi][1][0]);
                        acc_u[mi][1][1] = fmaf(uws0 * da[1][1], i8_magic_to_f32(du1[1]), acc_u[mi][1][1]);
                        acc_u[mi][1][2] = fmaf(uws1 * da[1][0], i8_magic_to_f32(du1[2]), acc_u[mi][1][2]);
                        acc_u[mi][1][3] = fmaf(uws1 * da[1][1], i8_magic_to_f32(du1[3]), acc_u[mi][1][3]);
                    }
                }
            }
        }

        // Double-buffered weights: decode into `nxt` AFTER MMA to avoid sgrid/ldmatrix SMEM contention!
        if (k_blk + 1 < K64) {
            if constexpr (has_reg_pf<TY>()) {
                uint32_t *dst_u32 = reinterpret_cast<uint32_t *>(
                    is_up ? &sm.pipe.wu[nxt][dec_wr][dec_h * 32] : &sm.pipe.wg[nxt][dec_wr][dec_h * 32]);
                float (&dst_s)[64][4] = is_up ? sm.pipe.su[nxt] : sm.pipe.sg[nxt];
                if (dec_row_ptr) {
                    float sc0 = 0.0f, sc1 = 0.0f;
                    decode_raw_sub32_s8<TY>(rw_nxt, sgrid, dst_u32, sc0, sc1);
                    dst_s[dec_wr][2 * dec_h + 0] = sc0;
                    dst_s[dec_wr][2 * dec_h + 1] = sc1;
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) dst_u32[i] = 0u;
                    dst_s[dec_wr][2 * dec_h + 0] = 0.0f;
                    dst_s[dec_wr][2 * dec_h + 1] = 0.0f;
                }
            } else {
                load_gate_up(nxt, k_blk + 1);
            }
            i8_cp_wait0();
            __syncthreads();
        }
    }

    __syncthreads();

    // Fused SwiGLU epilogue -> write [M_tile, 64] to sm.swiglu, then quantize directly to QAct64!
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int f_a = wm_base + mi * 16 + g;
        const int f_b = f_a + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int r0 = tn_base + ni * 8 + 2 * t;
            const int r1 = r0 + 1;
            auto swi = [](float gv, float uv) -> float { return (gv / (1.0f + __expf(-gv))) * uv; };
            if (r0 < M_tile) {
                sm.swiglu[r0][f_a] = swi(acc_g[mi][ni][0], acc_u[mi][ni][0]);
                sm.swiglu[r0][f_b] = swi(acc_g[mi][ni][2], acc_u[mi][ni][2]);
            }
            if (r1 < M_tile) {
                sm.swiglu[r1][f_a] = swi(acc_g[mi][ni][1], acc_u[mi][ni][1]);
                sm.swiglu[r1][f_b] = swi(acc_g[mi][ni][3], acc_u[mi][ni][3]);
            }
        }
    }
    __syncthreads();

    // 8 warps quantize all `M_tile` rows (each row = 1 exact QAct64 block at feature block `blockIdx.x`!)
    const int F64 = Fm >> 6;
    const int fb = blockIdx.x;
    for (int r = wid; r < M_tile; r += 8) {
        const float v0 = sm.swiglu[r][lane];
        const float v1 = sm.swiglu[r][lane + 32];
        const float am0 = quant::d_warp_max_nonneg(fabsf(v0));
        const float am1 = quant::d_warp_max_nonneg(fabsf(v1));
        const float d0 = am0 / 127.0f;
        const float d1 = am1 / 127.0f;
        const float id0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
        const float id1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
        const int q0 = (am0 > 0.0f) ? __float2int_rn(v0 * id0) : 0;
        const int q1 = (am1 > 0.0f) ? __float2int_rn(v1 * id1) : 0;
        int sum0 = q0, sum1 = q1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, off);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, off);
        }
        QAct64 *dst = out_mid_q8 + size_t(td.mid_start + r) * F64 + fb;
        dst->qs[lane]      = static_cast<int8_t>(q0);
        dst->qs[lane + 32] = static_cast<int8_t>(q1);
        if (lane == 0) {
            dst->d0 = d0;
            dst->d1 = d1;
            dst->s0 = d0 * float(sum0);
            dst->s1 = d1 * float(sum1);
        }
    }
#endif
}

// ============================================================================
// Kernel 2: Fused On-The-Fly Down Projection + SMEM-Coalesced Weighted Scatter-Add (64x64, 256 threads!)
// Core v5: `ldmatrix.x4` + `MAGIC` + SMEM codebook + L2 prefetch + double-buffered `w[2]` + coalesced atomicAdd!
// ============================================================================
template<int TY, int Mode = 0>
__global__ void __launch_bounds__(256, 2) k_moe_int8_down_add(
    const QAct64 *__restrict__ mid_q8,
    const uint8_t *__restrict__ W_down_batch,
    size_t exp_bytes,
    const runtime::MoeTile *__restrict__ tiles,
    const int *__restrict__ n_tiles_ptr,
    int H, int Fm,
    const int *__restrict__ sorted_tok,
    const float *__restrict__ sorted_wt,
    float *__restrict__ out_f32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) return;
    const runtime::MoeTile td = tiles[tile_idx];
    const int r_off = int(blockIdx.z) * 64;
    const int M_tile = min(64, td.rows - r_off);
    if (M_tile <= 0) return;
    const int h0 = blockIdx.x * 64;
    if (h0 >= H) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wf = wid & 1;   // 0..1 -> 32 output H rows each
    const int wn = wid >> 1;  // 0..3 -> 16 tokens each
    const int g = lane >> 2;
    const int t = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;
    const int K64 = Fm >> 6;
    const size_t row_b = quant_row_bytes_dev(TY, Fm);

    constexpr int M_ROWS = has_min_term<TY>() ? 64 : 1;
    union Smem {
        struct {
            QAct64  act[2][64];       // 10,240 B
            uint8_t w[2][64][80];     // 10,240 B
            float   s[2][64][4];      //  2,048 B
            float   m[2][M_ROWS][2];  //  1,024 B (only for min-term quants)
        } pipe;                       // 22,528 B
        float out[64][64];            // 16,384 B (aliased for 32-wide coalesced warp atomicAdd!)
    };
    __shared__ __align__(16) Smem sm;
    __shared__ __align__(16) uint32_t sgrid[smem_grid_bytes<TY>() / 4];
    struct Meta { int tok[64]; float wt[64]; };
    __shared__ Meta sm_meta;

    stage_smem_codebook<TY>(sgrid, tid, 256);
    if constexpr (Mode == 0) {
        if (tid < 64) {
            if (tid < M_tile) {
                sm_meta.tok[tid] = sorted_tok[td.row_start + r_off + tid];
                sm_meta.wt[tid]  = sorted_wt[td.row_start + r_off + tid];
            } else {
                sm_meta.tok[tid] = 0;
                sm_meta.wt[tid]  = 0.0f;
            }
        }
    } else if (tid < 0) {
        out_f32[0] = sm_meta.wt[0] + float(sm_meta.tok[0]);
    }
    __syncthreads();

    const uint8_t *wd_exp = W_down_batch + size_t(td.local_e) * exp_bytes;
    const int dec_wr = tid >> 1;
    const int dec_h  = tid & 1;
    const int dec_gh = h0 + dec_wr;
    const uint8_t *dec_row_ptr = (tid < 128 && dec_gh < H) ? (wd_exp + size_t(dec_gh) * row_b) : nullptr;

    auto issue_act = [&](int stg, int k_blk) {
        for (int c = tid; c < 64 * 5; c += 256) {
            const int r = c / 5;
            const int q = c % 5;
            const uint8_t *src = reinterpret_cast<const uint8_t *>(mid_q8 + size_t(td.mid_start + r_off + (r < M_tile ? r : 0)) * K64 + k_blk) + q * 16;
            uint8_t *dst = reinterpret_cast<uint8_t *>(&sm.pipe.act[stg][r]) + q * 16;
            i8_cp_async16(dst, src, (r < M_tile) ? 16 : 0);
        }
        i8_cp_commit();
    };

    [[maybe_unused]] auto load_weights = [&](int stg, int k_blk) {
        if (tid < 128) {
            uint32_t *dst_u32 = reinterpret_cast<uint32_t *>(&sm.pipe.w[stg][dec_wr][dec_h * 32]);
            if (dec_row_ptr) {
                float sc0 = 0.0f, sc1 = 0.0f, mn0 = 0.0f;
                decode_subblock32_s8<TY>(dec_row_ptr, k_blk * 64 + dec_h * 32, sgrid, dst_u32, sc0, sc1, mn0);
                sm.pipe.s[stg][dec_wr][2 * dec_h + 0] = sc0;
                sm.pipe.s[stg][dec_wr][2 * dec_h + 1] = sc1;
                if constexpr (has_min_term<TY>()) sm.pipe.m[stg][dec_wr][dec_h] = mn0;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) dst_u32[i] = 0u;
                sm.pipe.s[stg][dec_wr][2 * dec_h + 0] = 0.0f;
                sm.pipe.s[stg][dec_wr][2 * dec_h + 1] = 0.0f;
                if constexpr (has_min_term<TY>()) sm.pipe.m[stg][dec_wr][dec_h] = 0.0f;
            }
        }
    };

    float acc[2][2][4] = {};

    [[maybe_unused]] RawSub32Reg rw_cur, rw_nxt;
    if constexpr (has_reg_pf<TY>()) {
        if (tid < 128 && dec_row_ptr) prefetch_raw_sub32<TY>(dec_row_ptr, dec_h * 32, rw_cur);
    }
    issue_act(0, 0);
    if constexpr (has_reg_pf<TY>()) {
        if (tid < 128) {
            uint32_t *dst_u32 = reinterpret_cast<uint32_t *>(&sm.pipe.w[0][dec_wr][dec_h * 32]);
            if (dec_row_ptr) {
                float sc0 = 0.0f, sc1 = 0.0f;
                decode_raw_sub32_s8<TY>(rw_cur, sgrid, dst_u32, sc0, sc1);
                sm.pipe.s[0][dec_wr][2 * dec_h + 0] = sc0;
                sm.pipe.s[0][dec_wr][2 * dec_h + 1] = sc1;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) dst_u32[i] = 0u;
                sm.pipe.s[0][dec_wr][2 * dec_h + 0] = 0.0f;
                sm.pipe.s[0][dec_wr][2 * dec_h + 1] = 0.0f;
            }
        }
    } else {
        if (dec_row_ptr && K64 > 1) prefetch_subblock32_l2<TY>(dec_row_ptr, 64 + dec_h * 32);
        load_weights(0, 0);
    }
    i8_cp_wait0();
    __syncthreads();

    for (int k_blk = 0; k_blk < K64; ++k_blk) {
        const int cur = k_blk & 1;
        const int nxt = cur ^ 1;
        if (k_blk + 1 < K64) {
            issue_act(nxt, k_blk + 1);
            if constexpr (has_reg_pf<TY>()) {
                if (tid < 128 && dec_row_ptr) prefetch_raw_sub32<TY>(dec_row_ptr, (k_blk + 1) * 64 + dec_h * 32, rw_nxt);
            } else {
                if (dec_row_ptr && k_blk + 2 < K64) {
                    prefetch_subblock32_l2<TY>(dec_row_ptr, (k_blk + 2) * 64 + dec_h * 32);
                }
            }
        }

        mma_stage64_accumulate<TY>(acc, sm.pipe.w[cur], sm.pipe.s[cur], sm.pipe.m[cur], sm.pipe.act[cur], wf, wn, g, t, lm, l8);

        if (k_blk + 1 < K64) {
            if constexpr (has_reg_pf<TY>()) {
                if (tid < 128) {
                    uint32_t *dst_u32 = reinterpret_cast<uint32_t *>(&sm.pipe.w[nxt][dec_wr][dec_h * 32]);
                    if (dec_row_ptr) {
                        float sc0 = 0.0f, sc1 = 0.0f;
                        decode_raw_sub32_s8<TY>(rw_nxt, sgrid, dst_u32, sc0, sc1);
                        sm.pipe.s[nxt][dec_wr][2 * dec_h + 0] = sc0;
                        sm.pipe.s[nxt][dec_wr][2 * dec_h + 1] = sc1;
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) dst_u32[i] = 0u;
                        sm.pipe.s[nxt][dec_wr][2 * dec_h + 0] = 0.0f;
                        sm.pipe.s[nxt][dec_wr][2 * dec_h + 1] = 0.0f;
                    }
                }
            } else {
                load_weights(nxt, k_blk + 1);
            }
            i8_cp_wait0();
            __syncthreads();
        }
    }

    __syncthreads();
    const int wm_base = wf * 32;
    const int tn_base = wn * 16;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int c_a = wm_base + mi * 16 + g;
        const int c_b = c_a + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int r0 = tn_base + ni * 8 + 2 * t;
            const int r1 = r0 + 1;
            if (r0 < M_tile) {
                sm.out[r0][c_a] = acc[mi][ni][0];
                sm.out[r0][c_b] = acc[mi][ni][2];
            }
            if (r1 < M_tile) {
                sm.out[r1][c_a] = acc[mi][ni][1];
                sm.out[r1][c_b] = acc[mi][ni][3];
            }
        }
    }
    __syncthreads();

    // 100% COALESCED 32-wide warp atomicAdd / store (32 contiguous H columns of SAME token row!)
    for (int idx = tid; idx < M_tile * 64; idx += 256) {
        const int r = idx >> 6;
        const int c = idx & 63;
        const int gh = h0 + c;
        if (gh < H) {
            if constexpr (Mode == 0) {
                atomicAdd(&out_f32[size_t(sm_meta.tok[r]) * H + gh], sm_meta.wt[r] * sm.out[r][c]);
            } else {
                out_f32[size_t(td.mid_start + r_off + r) * H + gh] = sm.out[r][c];
            }
        }
    }
#endif
}

inline bool launch_moe_int8_gate_up_swiglu(
    int ty, const QAct64 *A_all, const uint8_t *W_gate, const uint8_t *W_up, size_t exp_bytes,
    const runtime::MoeTile *tiles, const int *n_tiles, int max_tiles, int Fm, int H,
    const int *sorted_tok, QAct64 *out_mid_q8, cudaStream_t st) {
    if ((Fm & 63) != 0 || (H & 63) != 0 || max_tiles <= 0) return false;
    dim3 grid(Fm / 64, max_tiles);
    switch (ty) {
        case 2:  k_moe_int8_gate_up_swiglu<2> <<<grid, 256, 0, st>>>(A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8); return true;
        case 6:  k_moe_int8_gate_up_swiglu<6> <<<grid, 256, 0, st>>>(A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8); return true;
        case 7:  k_moe_int8_gate_up_swiglu<7> <<<grid, 256, 0, st>>>(A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8); return true;
        case 8:  k_moe_int8_gate_up_swiglu<8> <<<grid, 256, 0, st>>>(A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8); return true;
        case 12: k_moe_int8_gate_up_swiglu<12><<<grid, 256, 0, st>>>(A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8); return true;
        case 13: k_moe_int8_gate_up_swiglu<13><<<grid, 256, 0, st>>>(A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8); return true;
        case 14: k_moe_int8_gate_up_swiglu<14><<<grid, 256, 0, st>>>(A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8); return true;
        case 16: k_moe_int8_gate_up_swiglu<16><<<grid, 256, 0, st>>>(A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8); return true;
        case 17: k_moe_int8_gate_up_swiglu<17><<<grid, 256, 0, st>>>(A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8); return true;
        case 18: k_moe_int8_gate_up_swiglu<18><<<grid, 256, 0, st>>>(A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8); return true;
        case 20: k_moe_int8_gate_up_swiglu<20><<<grid, 256, 0, st>>>(A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8); return true;
        case 21: k_moe_int8_gate_up_swiglu<21><<<grid, 256, 0, st>>>(A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8); return true;
        case 22: k_moe_int8_gate_up_swiglu<22><<<grid, 256, 0, st>>>(A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8); return true;
        case 23: k_moe_int8_gate_up_swiglu<23><<<grid, 256, 0, st>>>(A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8); return true;
        case 42: k_moe_int8_gate_up_swiglu<42><<<grid, 256, 0, st>>>(A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8); return true;
        default: return false;
    }
}

template<int Mode = 0>
inline bool launch_moe_int8_down_add(
    int ty, const QAct64 *mid_q8, const uint8_t *W_down, size_t exp_bytes,
    const runtime::MoeTile *tiles, const int *n_tiles, int max_tiles, int H, int Fm,
    const int *sorted_tok, const float *sorted_wt, float *out_f32, cudaStream_t st, bool split128 = false) {
    if ((Fm & 63) != 0 || (H & 63) != 0 || max_tiles <= 0) return false;
    dim3 grid(H / 64, max_tiles, split128 ? 2 : 1);
    switch (ty) {
        case 2:  k_moe_int8_down_add<2,  Mode><<<grid, 256, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 6:  k_moe_int8_down_add<6,  Mode><<<grid, 256, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 7:  k_moe_int8_down_add<7,  Mode><<<grid, 256, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 8:  k_moe_int8_down_add<8,  Mode><<<grid, 256, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 12: k_moe_int8_down_add<12, Mode><<<grid, 256, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 13: k_moe_int8_down_add<13, Mode><<<grid, 256, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 14: k_moe_int8_down_add<14, Mode><<<grid, 256, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 16: k_moe_int8_down_add<16, Mode><<<grid, 256, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 17: k_moe_int8_down_add<17, Mode><<<grid, 256, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 18: k_moe_int8_down_add<18, Mode><<<grid, 256, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 20: k_moe_int8_down_add<20, Mode><<<grid, 256, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 21: k_moe_int8_down_add<21, Mode><<<grid, 256, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 22: k_moe_int8_down_add<22, Mode><<<grid, 256, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 23: k_moe_int8_down_add<23, Mode><<<grid, 256, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 42: k_moe_int8_down_add<42, Mode><<<grid, 256, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        default: return false;
    }
}

// ============================================================================
// Wave B: TN=128 (512 threads = 16 warps: 2x32 features x 8x16 tokens) INT8 TC MoE!
// Cuts global weight loads & IQ2_XS / IQ4_XS codebook decodes 2.0x vs TN=64!
// Exact same 16 warps/SM (512 threads/SM), ZERO extra registers/thread, ZERO extra buffers!
// Uses dynamic SMEM (45..54 KB) so ALL 15 quant formats (incl. IQ2_XS/IQ2_S/Q4_K/Q5_K) fit cleanly!
// ============================================================================
template<int TY>
__global__ void __launch_bounds__(512, 1) k_moe_int8_gate_up_swiglu_t128(
    const QAct64 *__restrict__ A_all,
    const uint8_t *__restrict__ W_gate_batch,
    const uint8_t *__restrict__ W_up_batch,
    size_t exp_bytes,
    const runtime::MoeTile *__restrict__ tiles,
    const int *__restrict__ n_tiles_ptr,
    int Fm, int H,
    const int *__restrict__ sorted_tok,
    QAct64 *__restrict__ out_mid_q8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) return;
    const runtime::MoeTile td = tiles[tile_idx];
    const int f0 = blockIdx.x * 64;
    if (f0 >= Fm) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wf = wid & 1;   // 0..1 -> 32 features each
    const int wn = wid >> 1;  // 0..7 -> 16 tokens each (= 128 tokens!)
    const int g = lane >> 2;
    const int t = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;
    const int M_tile = td.rows;
    const int K64 = H >> 6;
    const size_t row_b = quant_row_bytes_dev(TY, H);

    constexpr int M_ROWS = has_min_term<TY>() ? 64 : 1;
    struct Pipe {
        QAct64  act[2][128];          // 20,480 B
        uint8_t wg[2][64][80];        // 10,240 B
        uint8_t wu[2][64][80];        // 10,240 B
        float   sg[2][64][4];         //  2,048 B
        float   su[2][64][4];         //  2,048 B
        float   mg[2][M_ROWS][2];     //  1,024 B (min-term quants only)
        float   mu[2][M_ROWS][2];     //  1,024 B
    };
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    Pipe &pipe = *reinterpret_cast<Pipe *>(dyn_smem);
    float (*swiglu)[65] = reinterpret_cast<float (*)[65]>(dyn_smem); // 128*65*4 = 33,280 B <= sizeof(Pipe)!
    uint32_t *sgrid = reinterpret_cast<uint32_t *>(dyn_smem + sizeof(Pipe));
    __shared__ int s_src_row[128];

    stage_smem_codebook<TY>(sgrid, tid, 512);
    if (tid < 128) {
        s_src_row[tid] = (tid < M_tile)
            ? (sorted_tok ? sorted_tok[td.row_start + tid] : (td.row_start + tid))
            : 0;
    }
    __syncthreads();

    const uint8_t *wg_exp = W_gate_batch + size_t(td.local_e) * exp_bytes;
    const uint8_t *wu_exp = W_up_batch   + size_t(td.local_e) * exp_bytes;

    const bool is_dec = (tid < 256);
    const bool is_up  = (tid >= 128);
    const int local = tid & 127;
    const int dec_wr = local >> 1;
    const int dec_h  = local & 1;
    const int dec_gf = f0 + dec_wr;
    const uint8_t *dec_row_ptr = (is_dec && dec_gf < Fm)
        ? ((is_up ? wu_exp : wg_exp) + size_t(dec_gf) * row_b)
        : nullptr;

    auto issue_act = [&](int stg, int k_blk) {
        for (int c = tid; c < 128 * 5; c += 512) {
            const int r = c / 5;
            const int q = c % 5;
            const int src_r = s_src_row[r];
            const uint8_t *src = reinterpret_cast<const uint8_t *>(A_all + size_t(src_r) * K64 + k_blk) + q * 16;
            uint8_t *dst = reinterpret_cast<uint8_t *>(&pipe.act[stg][r]) + q * 16;
            i8_cp_async16(dst, src, (r < M_tile) ? 16 : 0);
        }
        i8_cp_commit();
    };

    [[maybe_unused]] auto load_gate_up = [&](int stg, int k_blk) {
        if (!is_dec) return;
        uint32_t *dst_u32 = reinterpret_cast<uint32_t *>(
            is_up ? &pipe.wu[stg][dec_wr][dec_h * 32] : &pipe.wg[stg][dec_wr][dec_h * 32]);
        float (&dst_s)[64][4] = is_up ? pipe.su[stg] : pipe.sg[stg];
        if (dec_row_ptr) {
            float sc0 = 0.0f, sc1 = 0.0f, mn0 = 0.0f;
            decode_subblock32_s8<TY>(dec_row_ptr, k_blk * 64 + dec_h * 32, sgrid, dst_u32, sc0, sc1, mn0);
            dst_s[dec_wr][2 * dec_h + 0] = sc0;
            dst_s[dec_wr][2 * dec_h + 1] = sc1;
            if constexpr (has_min_term<TY>()) {
                (is_up ? pipe.mu[stg] : pipe.mg[stg])[dec_wr][dec_h] = mn0;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) dst_u32[i] = 0u;
            dst_s[dec_wr][2 * dec_h + 0] = 0.0f;
            dst_s[dec_wr][2 * dec_h + 1] = 0.0f;
            if constexpr (has_min_term<TY>()) {
                (is_up ? pipe.mu[stg] : pipe.mg[stg])[dec_wr][dec_h] = 0.0f;
            }
        }
    };

    float acc_g[2][2][4] = {};
    float acc_u[2][2][4] = {};
    const int wm_base = wf * 32;
    const int tn_base = wn * 16;
    const int b_row = tn_base + 8 * (lm >> 1) + l8;
    const int b_col16 = 16 * (lm & 1);
    const int a_row_off = 8 * (lm & 1) + l8;
    const int a_col16 = 16 * (lm >> 1);
    const bool warp_active = (tn_base < M_tile);

    [[maybe_unused]] RawSub32Reg rw_cur, rw_nxt;
    if constexpr (has_reg_pf<TY>()) {
        if (dec_row_ptr) prefetch_raw_sub32<TY>(dec_row_ptr, dec_h * 32, rw_cur);
    }
    issue_act(0, 0);
    if constexpr (has_reg_pf<TY>()) {
        if (is_dec) {
            uint32_t *dst_u32 = reinterpret_cast<uint32_t *>(
                is_up ? &pipe.wu[0][dec_wr][dec_h * 32] : &pipe.wg[0][dec_wr][dec_h * 32]);
            float (&dst_s)[64][4] = is_up ? pipe.su[0] : pipe.sg[0];
            if (dec_row_ptr) {
                float sc0 = 0.0f, sc1 = 0.0f;
                decode_raw_sub32_s8<TY>(rw_cur, sgrid, dst_u32, sc0, sc1);
                dst_s[dec_wr][2 * dec_h + 0] = sc0;
                dst_s[dec_wr][2 * dec_h + 1] = sc1;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) dst_u32[i] = 0u;
                dst_s[dec_wr][2 * dec_h + 0] = 0.0f;
                dst_s[dec_wr][2 * dec_h + 1] = 0.0f;
            }
        }
    } else {
        if (dec_row_ptr && K64 > 1) prefetch_subblock32_l2<TY>(dec_row_ptr, 64 + dec_h * 32);
        load_gate_up(0, 0);
    }
    i8_cp_wait0();
    __syncthreads();

    for (int k_blk = 0; k_blk < K64; ++k_blk) {
        const int cur = k_blk & 1;
        const int nxt = cur ^ 1;
        if (k_blk + 1 < K64) {
            issue_act(nxt, k_blk + 1);
            if constexpr (has_reg_pf<TY>()) {
                if (dec_row_ptr) prefetch_raw_sub32<TY>(dec_row_ptr, (k_blk + 1) * 64 + dec_h * 32, rw_nxt);
            } else {
                if (dec_row_ptr && k_blk + 2 < K64) {
                    prefetch_subblock32_l2<TY>(dec_row_ptr, (k_blk + 2) * 64 + dec_h * 32);
                }
            }
        }

        if (warp_active) {
            const QAct64 *sAct = pipe.act[cur];
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                const int k_off = h * 32;
                float da[2][2], sa[2][2];
                (void)sa;
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int tr0 = tn_base + ni * 8 + 2 * t;
                    da[ni][0] = (h == 0) ? sAct[tr0].d0     : sAct[tr0].d1;
                    da[ni][1] = (h == 0) ? sAct[tr0 + 1].d0 : sAct[tr0 + 1].d1;
                    if constexpr (has_min_term<TY>()) {
                        sa[ni][0] = (h == 0) ? sAct[tr0].s0     : sAct[tr0].s1;
                        sa[ni][1] = (h == 0) ? sAct[tr0 + 1].s0 : sAct[tr0 + 1].s1;
                    }
                }
                uint32_t b0, b1, b2, b3;
                i8_ldmatrix_x4(b0, b1, b2, b3, &sAct[b_row].qs[k_off + b_col16]);
                if constexpr (!is_per16_scale<TY>()) {
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int wr0 = wm_base + mi * 16 + g, wr1 = wr0 + 8;
                        uint32_t ga0, ga1, ga2, ga3;
                        i8_ldmatrix_x4(ga0, ga1, ga2, ga3, &pipe.wg[cur][wm_base + mi * 16 + a_row_off][k_off + a_col16]);
                        const float gws0 = pipe.sg[cur][wr0][2 * h], gws1 = pipe.sg[cur][wr1][2 * h];
                        int32_t dg0[4], dg1[4];
                        mma_s8_m16n8k32_magic(dg0, ga0, ga1, ga2, ga3, b0, b1);
                        mma_s8_m16n8k32_magic(dg1, ga0, ga1, ga2, ga3, b2, b3);
                        acc_g[mi][0][0] = fmaf(gws0 * da[0][0], i8_magic_to_f32(dg0[0]), acc_g[mi][0][0]);
                        acc_g[mi][0][1] = fmaf(gws0 * da[0][1], i8_magic_to_f32(dg0[1]), acc_g[mi][0][1]);
                        acc_g[mi][0][2] = fmaf(gws1 * da[0][0], i8_magic_to_f32(dg0[2]), acc_g[mi][0][2]);
                        acc_g[mi][0][3] = fmaf(gws1 * da[0][1], i8_magic_to_f32(dg0[3]), acc_g[mi][0][3]);
                        acc_g[mi][1][0] = fmaf(gws0 * da[1][0], i8_magic_to_f32(dg1[0]), acc_g[mi][1][0]);
                        acc_g[mi][1][1] = fmaf(gws0 * da[1][1], i8_magic_to_f32(dg1[1]), acc_g[mi][1][1]);
                        acc_g[mi][1][2] = fmaf(gws1 * da[1][0], i8_magic_to_f32(dg1[2]), acc_g[mi][1][2]);
                        acc_g[mi][1][3] = fmaf(gws1 * da[1][1], i8_magic_to_f32(dg1[3]), acc_g[mi][1][3]);
                        if constexpr (has_min_term<TY>()) {
                            const float gwm0 = pipe.mg[cur][wr0][h], gwm1 = pipe.mg[cur][wr1][h];
                            acc_g[mi][0][0] = fmaf(gwm0, sa[0][0], acc_g[mi][0][0]);
                            acc_g[mi][0][1] = fmaf(gwm0, sa[0][1], acc_g[mi][0][1]);
                            acc_g[mi][0][2] = fmaf(gwm1, sa[0][0], acc_g[mi][0][2]);
                            acc_g[mi][0][3] = fmaf(gwm1, sa[0][1], acc_g[mi][0][3]);
                            acc_g[mi][1][0] = fmaf(gwm0, sa[1][0], acc_g[mi][1][0]);
                            acc_g[mi][1][1] = fmaf(gwm0, sa[1][1], acc_g[mi][1][1]);
                            acc_g[mi][1][2] = fmaf(gwm1, sa[1][0], acc_g[mi][1][2]);
                            acc_g[mi][1][3] = fmaf(gwm1, sa[1][1], acc_g[mi][1][3]);
                        }
                        uint32_t ua0, ua1, ua2, ua3;
                        i8_ldmatrix_x4(ua0, ua1, ua2, ua3, &pipe.wu[cur][wm_base + mi * 16 + a_row_off][k_off + a_col16]);
                        const float uws0 = pipe.su[cur][wr0][2 * h], uws1 = pipe.su[cur][wr1][2 * h];
                        int32_t du0[4], du1[4];
                        mma_s8_m16n8k32_magic(du0, ua0, ua1, ua2, ua3, b0, b1);
                        mma_s8_m16n8k32_magic(du1, ua0, ua1, ua2, ua3, b2, b3);
                        acc_u[mi][0][0] = fmaf(uws0 * da[0][0], i8_magic_to_f32(du0[0]), acc_u[mi][0][0]);
                        acc_u[mi][0][1] = fmaf(uws0 * da[0][1], i8_magic_to_f32(du0[1]), acc_u[mi][0][1]);
                        acc_u[mi][0][2] = fmaf(uws1 * da[0][0], i8_magic_to_f32(du0[2]), acc_u[mi][0][2]);
                        acc_u[mi][0][3] = fmaf(uws1 * da[0][1], i8_magic_to_f32(du0[3]), acc_u[mi][0][3]);
                        acc_u[mi][1][0] = fmaf(uws0 * da[1][0], i8_magic_to_f32(du1[0]), acc_u[mi][1][0]);
                        acc_u[mi][1][1] = fmaf(uws0 * da[1][1], i8_magic_to_f32(du1[1]), acc_u[mi][1][1]);
                        acc_u[mi][1][2] = fmaf(uws1 * da[1][0], i8_magic_to_f32(du1[2]), acc_u[mi][1][2]);
                        acc_u[mi][1][3] = fmaf(uws1 * da[1][1], i8_magic_to_f32(du1[3]), acc_u[mi][1][3]);
                        if constexpr (has_min_term<TY>()) {
                            const float uwm0 = pipe.mu[cur][wr0][h], uwm1 = pipe.mu[cur][wr1][h];
                            acc_u[mi][0][0] = fmaf(uwm0, sa[0][0], acc_u[mi][0][0]);
                            acc_u[mi][0][1] = fmaf(uwm0, sa[0][1], acc_u[mi][0][1]);
                            acc_u[mi][0][2] = fmaf(uwm1, sa[0][0], acc_u[mi][0][2]);
                            acc_u[mi][0][3] = fmaf(uwm1, sa[0][1], acc_u[mi][0][3]);
                            acc_u[mi][1][0] = fmaf(uwm0, sa[1][0], acc_u[mi][1][0]);
                            acc_u[mi][1][1] = fmaf(uwm0, sa[1][1], acc_u[mi][1][1]);
                            acc_u[mi][1][2] = fmaf(uwm1, sa[1][0], acc_u[mi][1][2]);
                            acc_u[mi][1][3] = fmaf(uwm1, sa[1][1], acc_u[mi][1][3]);
                        }
                    }
                } else {
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int wr0 = wm_base + mi * 16 + g, wr1 = wr0 + 8;
                        uint32_t ga0, ga1, ga2, ga3;
                        i8_ldmatrix_x4(ga0, ga1, ga2, ga3, &pipe.wg[cur][wm_base + mi * 16 + a_row_off][k_off + a_col16]);
                        {
                            const float gws0 = pipe.sg[cur][wr0][2 * h + 0], gws1 = pipe.sg[cur][wr1][2 * h + 0];
                            int32_t dg0[4], dg1[4];
                            mma_s8_m16n8k16_magic(dg0, ga0, ga1, b0);
                            mma_s8_m16n8k16_magic(dg1, ga0, ga1, b2);
                            acc_g[mi][0][0] = fmaf(gws0 * da[0][0], i8_magic_to_f32(dg0[0]), acc_g[mi][0][0]);
                            acc_g[mi][0][1] = fmaf(gws0 * da[0][1], i8_magic_to_f32(dg0[1]), acc_g[mi][0][1]);
                            acc_g[mi][0][2] = fmaf(gws1 * da[0][0], i8_magic_to_f32(dg0[2]), acc_g[mi][0][2]);
                            acc_g[mi][0][3] = fmaf(gws1 * da[0][1], i8_magic_to_f32(dg0[3]), acc_g[mi][0][3]);
                            acc_g[mi][1][0] = fmaf(gws0 * da[1][0], i8_magic_to_f32(dg1[0]), acc_g[mi][1][0]);
                            acc_g[mi][1][1] = fmaf(gws0 * da[1][1], i8_magic_to_f32(dg1[1]), acc_g[mi][1][1]);
                            acc_g[mi][1][2] = fmaf(gws1 * da[1][0], i8_magic_to_f32(dg1[2]), acc_g[mi][1][2]);
                            acc_g[mi][1][3] = fmaf(gws1 * da[1][1], i8_magic_to_f32(dg1[3]), acc_g[mi][1][3]);
                        }
                        {
                            const float gws0 = pipe.sg[cur][wr0][2 * h + 1], gws1 = pipe.sg[cur][wr1][2 * h + 1];
                            int32_t dg0[4], dg1[4];
                            mma_s8_m16n8k16_magic(dg0, ga2, ga3, b1);
                            mma_s8_m16n8k16_magic(dg1, ga2, ga3, b3);
                            acc_g[mi][0][0] = fmaf(gws0 * da[0][0], i8_magic_to_f32(dg0[0]), acc_g[mi][0][0]);
                            acc_g[mi][0][1] = fmaf(gws0 * da[0][1], i8_magic_to_f32(dg0[1]), acc_g[mi][0][1]);
                            acc_g[mi][0][2] = fmaf(gws1 * da[0][0], i8_magic_to_f32(dg0[2]), acc_g[mi][0][2]);
                            acc_g[mi][0][3] = fmaf(gws1 * da[0][1], i8_magic_to_f32(dg0[3]), acc_g[mi][0][3]);
                            acc_g[mi][1][0] = fmaf(gws0 * da[1][0], i8_magic_to_f32(dg1[0]), acc_g[mi][1][0]);
                            acc_g[mi][1][1] = fmaf(gws0 * da[1][1], i8_magic_to_f32(dg1[1]), acc_g[mi][1][1]);
                            acc_g[mi][1][2] = fmaf(gws1 * da[1][0], i8_magic_to_f32(dg1[2]), acc_g[mi][1][2]);
                            acc_g[mi][1][3] = fmaf(gws1 * da[1][1], i8_magic_to_f32(dg1[3]), acc_g[mi][1][3]);
                        }
                        uint32_t ua0, ua1, ua2, ua3;
                        i8_ldmatrix_x4(ua0, ua1, ua2, ua3, &pipe.wu[cur][wm_base + mi * 16 + a_row_off][k_off + a_col16]);
                        {
                            const float uws0 = pipe.su[cur][wr0][2 * h + 0], uws1 = pipe.su[cur][wr1][2 * h + 0];
                            int32_t du0[4], du1[4];
                            mma_s8_m16n8k16_magic(du0, ua0, ua1, b0);
                            mma_s8_m16n8k16_magic(du1, ua0, ua1, b2);
                            acc_u[mi][0][0] = fmaf(uws0 * da[0][0], i8_magic_to_f32(du0[0]), acc_u[mi][0][0]);
                            acc_u[mi][0][1] = fmaf(uws0 * da[0][1], i8_magic_to_f32(du0[1]), acc_u[mi][0][1]);
                            acc_u[mi][0][2] = fmaf(uws1 * da[0][0], i8_magic_to_f32(du0[2]), acc_u[mi][0][2]);
                            acc_u[mi][0][3] = fmaf(uws1 * da[0][1], i8_magic_to_f32(du0[3]), acc_u[mi][0][3]);
                            acc_u[mi][1][0] = fmaf(uws0 * da[1][0], i8_magic_to_f32(du1[0]), acc_u[mi][1][0]);
                            acc_u[mi][1][1] = fmaf(uws0 * da[1][1], i8_magic_to_f32(du1[1]), acc_u[mi][1][1]);
                            acc_u[mi][1][2] = fmaf(uws1 * da[1][0], i8_magic_to_f32(du1[2]), acc_u[mi][1][2]);
                            acc_u[mi][1][3] = fmaf(uws1 * da[1][1], i8_magic_to_f32(du1[3]), acc_u[mi][1][3]);
                        }
                        {
                            const float uws0 = pipe.su[cur][wr0][2 * h + 1], uws1 = pipe.su[cur][wr1][2 * h + 1];
                            int32_t du0[4], du1[4];
                            mma_s8_m16n8k16_magic(du0, ua2, ua3, b1);
                            mma_s8_m16n8k16_magic(du1, ua2, ua3, b3);
                            acc_u[mi][0][0] = fmaf(uws0 * da[0][0], i8_magic_to_f32(du0[0]), acc_u[mi][0][0]);
                            acc_u[mi][0][1] = fmaf(uws0 * da[0][1], i8_magic_to_f32(du0[1]), acc_u[mi][0][1]);
                            acc_u[mi][0][2] = fmaf(uws1 * da[0][0], i8_magic_to_f32(du0[2]), acc_u[mi][0][2]);
                            acc_u[mi][0][3] = fmaf(uws1 * da[0][1], i8_magic_to_f32(du0[3]), acc_u[mi][0][3]);
                            acc_u[mi][1][0] = fmaf(uws0 * da[1][0], i8_magic_to_f32(du1[0]), acc_u[mi][1][0]);
                            acc_u[mi][1][1] = fmaf(uws0 * da[1][1], i8_magic_to_f32(du1[1]), acc_u[mi][1][1]);
                            acc_u[mi][1][2] = fmaf(uws1 * da[1][0], i8_magic_to_f32(du1[2]), acc_u[mi][1][2]);
                            acc_u[mi][1][3] = fmaf(uws1 * da[1][1], i8_magic_to_f32(du1[3]), acc_u[mi][1][3]);
                        }
                    }
                }
            }
        }
        if (k_blk + 1 < K64) {
            if constexpr (has_reg_pf<TY>()) {
                if (is_dec) {
                    uint32_t *dst_u32 = reinterpret_cast<uint32_t *>(
                        is_up ? &pipe.wu[nxt][dec_wr][dec_h * 32] : &pipe.wg[nxt][dec_wr][dec_h * 32]);
                    float (&dst_s)[64][4] = is_up ? pipe.su[nxt] : pipe.sg[nxt];
                    if (dec_row_ptr) {
                        float sc0 = 0.0f, sc1 = 0.0f;
                        decode_raw_sub32_s8<TY>(rw_nxt, sgrid, dst_u32, sc0, sc1);
                        dst_s[dec_wr][2 * dec_h + 0] = sc0;
                        dst_s[dec_wr][2 * dec_h + 1] = sc1;
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) dst_u32[i] = 0u;
                        dst_s[dec_wr][2 * dec_h + 0] = 0.0f;
                        dst_s[dec_wr][2 * dec_h + 1] = 0.0f;
                    }
                }
            } else {
                load_gate_up(nxt, k_blk + 1);
            }
            i8_cp_wait0();
            __syncthreads();
        }
    }

    __syncthreads();
    if (warp_active) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int f_a = wm_base + mi * 16 + g, f_b = f_a + 8;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int r0 = tn_base + ni * 8 + 2 * t, r1 = r0 + 1;
                auto swi = [](float gv, float uv) -> float { return (gv / (1.0f + __expf(-gv))) * uv; };
                if (r0 < M_tile) {
                    swiglu[r0][f_a] = swi(acc_g[mi][ni][0], acc_u[mi][ni][0]);
                    swiglu[r0][f_b] = swi(acc_g[mi][ni][2], acc_u[mi][ni][2]);
                }
                if (r1 < M_tile) {
                    swiglu[r1][f_a] = swi(acc_g[mi][ni][1], acc_u[mi][ni][1]);
                    swiglu[r1][f_b] = swi(acc_g[mi][ni][3], acc_u[mi][ni][3]);
                }
            }
        }
    }
    __syncthreads();

    const int F64 = Fm >> 6;
    const int fb = blockIdx.x;
    for (int r = wid; r < M_tile; r += 16) {
        const float v0 = swiglu[r][lane];
        const float v1 = swiglu[r][lane + 32];
        const float am0 = quant::d_warp_max_nonneg(fabsf(v0));
        const float am1 = quant::d_warp_max_nonneg(fabsf(v1));
        const float d0 = am0 / 127.0f, d1 = am1 / 127.0f;
        const float id0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
        const float id1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
        const int q0 = (am0 > 0.0f) ? __float2int_rn(v0 * id0) : 0;
        const int q1 = (am1 > 0.0f) ? __float2int_rn(v1 * id1) : 0;
        int sum0 = q0, sum1 = q1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, off);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, off);
        }
        QAct64 *dst = out_mid_q8 + size_t(td.mid_start + r) * F64 + fb;
        dst->qs[lane]      = static_cast<int8_t>(q0);
        dst->qs[lane + 32] = static_cast<int8_t>(q1);
        if (lane == 0) {
            dst->d0 = d0; dst->d1 = d1;
            dst->s0 = d0 * float(sum0); dst->s1 = d1 * float(sum1);
        }
    }
#else
    (void)A_all; (void)W_gate_batch; (void)W_up_batch; (void)exp_bytes; (void)tiles;
    (void)n_tiles_ptr; (void)Fm; (void)H; (void)sorted_tok; (void)out_mid_q8;
#endif
}

template<int TY, int Mode = 0>
__global__ void __launch_bounds__(512, 1) k_moe_int8_down_add_t128(
    const QAct64 *__restrict__ mid_q8,
    const uint8_t *__restrict__ W_down_batch,
    size_t exp_bytes,
    const runtime::MoeTile *__restrict__ tiles,
    const int *__restrict__ n_tiles_ptr,
    int H, int Fm,
    const int *__restrict__ sorted_tok,
    const float *__restrict__ sorted_wt,
    float *__restrict__ out_f32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) return;
    const runtime::MoeTile td = tiles[tile_idx];
    const int h0 = blockIdx.x * 64;
    if (h0 >= H) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wf = wid & 1;   // 0..1 -> 32 output H rows each
    const int wn = wid >> 1;  // 0..7 -> 16 tokens each (= 128 tokens!)
    const int g = lane >> 2;
    const int t = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;
    const int M_tile = td.rows;
    const int K64 = Fm >> 6;
    const size_t row_b = quant_row_bytes_dev(TY, Fm);

    constexpr int M_ROWS = has_min_term<TY>() ? 64 : 1;
    union Smem {
        struct {
            QAct64  act[2][128];      // 20,480 B
            uint8_t w[2][64][80];     // 10,240 B
            float   s[2][64][4];      //  2,048 B
            float   m[2][M_ROWS][2];  //  1,024 B
        } pipe;                       // 33,792 B
        float out[128][64];           // 32,768 B (fits cleanly in single pass!)
    };
    __shared__ __align__(16) Smem sm;
    __shared__ __align__(16) uint32_t sgrid[smem_grid_bytes<TY>() / 4];
    struct Meta { int tok[128]; float wt[128]; };
    __shared__ Meta sm_meta;

    stage_smem_codebook<TY>(sgrid, tid, 512);
    if constexpr (Mode == 0) {
        if (tid < 128) {
            if (tid < M_tile) {
                sm_meta.tok[tid] = sorted_tok[td.row_start + tid];
                sm_meta.wt[tid]  = sorted_wt[td.row_start + tid];
            } else {
                sm_meta.tok[tid] = 0;
                sm_meta.wt[tid]  = 0.0f;
            }
        }
    } else if (tid < 0) {
        out_f32[0] = sm_meta.wt[0] + float(sm_meta.tok[0]);
    }
    __syncthreads();

    const uint8_t *wd_exp = W_down_batch + size_t(td.local_e) * exp_bytes;
    const int dec_wr = tid >> 1;
    const int dec_h  = tid & 1;
    const int dec_gh = h0 + dec_wr;
    const uint8_t *dec_row_ptr = (tid < 128 && dec_gh < H) ? (wd_exp + size_t(dec_gh) * row_b) : nullptr;

    auto issue_act = [&](int stg, int k_blk) {
        for (int c = tid; c < 128 * 5; c += 512) {
            const int r = c / 5;
            const int q = c % 5;
            const uint8_t *src = reinterpret_cast<const uint8_t *>(mid_q8 + size_t(td.mid_start + (r < M_tile ? r : 0)) * K64 + k_blk) + q * 16;
            uint8_t *dst = reinterpret_cast<uint8_t *>(&sm.pipe.act[stg][r]) + q * 16;
            i8_cp_async16(dst, src, (r < M_tile) ? 16 : 0);
        }
        i8_cp_commit();
    };

    [[maybe_unused]] auto load_weights = [&](int stg, int k_blk) {
        if (tid < 128) {
            uint32_t *dst_u32 = reinterpret_cast<uint32_t *>(&sm.pipe.w[stg][dec_wr][dec_h * 32]);
            if (dec_row_ptr) {
                float sc0 = 0.0f, sc1 = 0.0f, mn0 = 0.0f;
                decode_subblock32_s8<TY>(dec_row_ptr, k_blk * 64 + dec_h * 32, sgrid, dst_u32, sc0, sc1, mn0);
                sm.pipe.s[stg][dec_wr][2 * dec_h + 0] = sc0;
                sm.pipe.s[stg][dec_wr][2 * dec_h + 1] = sc1;
                if constexpr (has_min_term<TY>()) sm.pipe.m[stg][dec_wr][dec_h] = mn0;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) dst_u32[i] = 0u;
                sm.pipe.s[stg][dec_wr][2 * dec_h + 0] = 0.0f;
                sm.pipe.s[stg][dec_wr][2 * dec_h + 1] = 0.0f;
                if constexpr (has_min_term<TY>()) sm.pipe.m[stg][dec_wr][dec_h] = 0.0f;
            }
        }
    };

    float acc[2][2][4] = {};
    const bool warp_active = (wn * 16 < M_tile);

    issue_act(0, 0);
    if (dec_row_ptr && K64 > 1) prefetch_subblock32_l2<TY>(dec_row_ptr, 64 + dec_h * 32);
    load_weights(0, 0);
    i8_cp_wait0();
    __syncthreads();

    for (int k_blk = 0; k_blk < K64; ++k_blk) {
        const int cur = k_blk & 1;
        const int nxt = cur ^ 1;
        if (k_blk + 1 < K64) {
            issue_act(nxt, k_blk + 1);
            if (dec_row_ptr && k_blk + 2 < K64) {
                prefetch_subblock32_l2<TY>(dec_row_ptr, (k_blk + 2) * 64 + dec_h * 32);
            }
        }

        if (warp_active) {
            mma_stage64_accumulate<TY>(acc, sm.pipe.w[cur], sm.pipe.s[cur], sm.pipe.m[cur], sm.pipe.act[cur], wf, wn, g, t, lm, l8);
        }

        if (k_blk + 1 < K64) {
            load_weights(nxt, k_blk + 1);
            i8_cp_wait0();
            __syncthreads();
        }
    }

    __syncthreads();
    if (warp_active) {
        const int wm_base = wf * 32;
        const int tn_base = wn * 16;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int c_a = wm_base + mi * 16 + g, c_b = c_a + 8;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int r0 = tn_base + ni * 8 + 2 * t, r1 = r0 + 1;
                if (r0 < M_tile) { sm.out[r0][c_a] = acc[mi][ni][0]; sm.out[r0][c_b] = acc[mi][ni][2]; }
                if (r1 < M_tile) { sm.out[r1][c_a] = acc[mi][ni][1]; sm.out[r1][c_b] = acc[mi][ni][3]; }
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < M_tile * 64; idx += 512) {
        const int r = idx >> 6, c = idx & 63, gh = h0 + c;
        if (gh < H) {
            if constexpr (Mode == 0) {
                atomicAdd(&out_f32[size_t(sm_meta.tok[r]) * H + gh], sm_meta.wt[r] * sm.out[r][c]);
            } else {
                out_f32[size_t(td.mid_start + r) * H + gh] = sm.out[r][c];
            }
        }
    }
#else
    (void)mid_q8; (void)W_down_batch; (void)exp_bytes; (void)tiles;
    (void)n_tiles_ptr; (void)H; (void)Fm; (void)sorted_tok; (void)sorted_wt; (void)out_f32;
#endif
}

template<int TY>
inline bool launch_gu_t128_one(
    dim3 grid, const QAct64 *A_all, const uint8_t *W_gate, const uint8_t *W_up, size_t exp_bytes,
    const runtime::MoeTile *tiles, const int *n_tiles, int Fm, int H,
    const int *sorted_tok, QAct64 *out_mid_q8, cudaStream_t st) {
    constexpr bool hmt = (TY == 7 || TY == 12 || TY == 13);
    constexpr int M_ROWS = hmt ? 64 : 1;
    constexpr size_t gbytes =
        (TY == 16) ? (256u * 8u) :
        (TY == 17) ? (512u * 8u) :
        (TY == 22) ? (1024u * 8u) :
        (TY == 18) ? (256u * 4u) :
        (TY == 21) ? (512u * 4u) : 16u;
    constexpr size_t pipe_b = sizeof(QAct64) * 2 * 128 + 2 * 64 * 80 * 2 + 2 * 64 * 4 * sizeof(float) * 2 + 2 * M_ROWS * 2 * sizeof(float) * 2;
    constexpr size_t dyn_b = pipe_b + gbytes;
    if (dyn_b > 48u * 1024u) {
        static bool attr_set = false;
        if (!attr_set) {
            cudaFuncSetAttribute(k_moe_int8_gate_up_swiglu_t128<TY>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(dyn_b));
            attr_set = true;
        }
    }
    k_moe_int8_gate_up_swiglu_t128<TY><<<grid, 512, dyn_b, st>>>(
        A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8);
    return true;
}

inline bool launch_moe_int8_gate_up_swiglu_t128(
    int ty, const QAct64 *A_all, const uint8_t *W_gate, const uint8_t *W_up, size_t exp_bytes,
    const runtime::MoeTile *tiles, const int *n_tiles, int max_tiles, int Fm, int H,
    const int *sorted_tok, QAct64 *out_mid_q8, cudaStream_t st) {
    if ((Fm & 63) != 0 || (H & 63) != 0 || max_tiles <= 0) return false;
    dim3 grid(Fm / 64, max_tiles);
    switch (ty) {
        case 2:  return launch_gu_t128_one<2> (grid, A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8, st);
        case 6:  return launch_gu_t128_one<6> (grid, A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8, st);
        case 7:  return launch_gu_t128_one<7> (grid, A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8, st);
        case 8:  return launch_gu_t128_one<8> (grid, A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8, st);
        case 12: return launch_gu_t128_one<12>(grid, A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8, st);
        case 13: return launch_gu_t128_one<13>(grid, A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8, st);
        case 14: return launch_gu_t128_one<14>(grid, A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8, st);
        case 16: return launch_gu_t128_one<16>(grid, A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8, st);
        case 17: return launch_gu_t128_one<17>(grid, A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8, st);
        case 18: return launch_gu_t128_one<18>(grid, A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8, st);
        case 20: return launch_gu_t128_one<20>(grid, A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8, st);
        case 21: return launch_gu_t128_one<21>(grid, A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8, st);
        case 22: return launch_gu_t128_one<22>(grid, A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8, st);
        case 23: return launch_gu_t128_one<23>(grid, A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8, st);
        case 42: return launch_gu_t128_one<42>(grid, A_all, W_gate, W_up, exp_bytes, tiles, n_tiles, Fm, H, sorted_tok, out_mid_q8, st);
        default: return false;
    }
}

template<int Mode = 0>
inline bool launch_moe_int8_down_add_t128(
    int ty, const QAct64 *mid_q8, const uint8_t *W_down, size_t exp_bytes,
    const runtime::MoeTile *tiles, const int *n_tiles, int max_tiles, int H, int Fm,
    const int *sorted_tok, const float *sorted_wt, float *out_f32, cudaStream_t st) {
    if ((Fm & 63) != 0 || (H & 63) != 0 || max_tiles <= 0) return false;
    dim3 grid(H / 64, max_tiles);
    switch (ty) {
        case 2:  k_moe_int8_down_add_t128<2,  Mode><<<grid, 512, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 6:  k_moe_int8_down_add_t128<6,  Mode><<<grid, 512, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 7:  k_moe_int8_down_add_t128<7,  Mode><<<grid, 512, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 8:  k_moe_int8_down_add_t128<8,  Mode><<<grid, 512, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 12: k_moe_int8_down_add_t128<12, Mode><<<grid, 512, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 13: k_moe_int8_down_add_t128<13, Mode><<<grid, 512, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 14: k_moe_int8_down_add_t128<14, Mode><<<grid, 512, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 16: k_moe_int8_down_add_t128<16, Mode><<<grid, 512, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 17: k_moe_int8_down_add_t128<17, Mode><<<grid, 512, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 18: k_moe_int8_down_add_t128<18, Mode><<<grid, 512, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 20: k_moe_int8_down_add_t128<20, Mode><<<grid, 512, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 21: k_moe_int8_down_add_t128<21, Mode><<<grid, 512, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 22: k_moe_int8_down_add_t128<22, Mode><<<grid, 512, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 23: k_moe_int8_down_add_t128<23, Mode><<<grid, 512, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        case 42: k_moe_int8_down_add_t128<42, Mode><<<grid, 512, 0, st>>>(mid_q8, W_down, exp_bytes, tiles, n_tiles, H, Fm, sorted_tok, sorted_wt, out_f32); return true;
        default: return false;
    }
}

// ============================================================================
// Kernel 3: Direct-Quantized 284-TOPS INT8 Tensor-Core Dense GEMM (`Y[M, N] = QAct64(X[M, K]) @ W[N, K]^T`)
// Uses the EXACT same zero-I2F MAGIC + ldmatrix.x4 + SMEM codebook + cp.async.cg + L2 prefetch engine!
// Zero BF16 weight dequant DRAM traffic, 4x peak Tensor Core TOPS vs GeForce BF16->FP32!
// Grid = dim3((N + 63) / 64, (M + 63) / 64), Block = 256 (8 warps: 2x32 N-rows x 4x16 M-tokens).
// ============================================================================
template<int TY>
__global__ void __launch_bounds__(256, 2) k_dense_int8_tc_64x64(
    const QAct64 *__restrict__ A_q8,
    const uint8_t *__restrict__ W_quant,
    float *__restrict__ Y_f32,
    int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int n0 = blockIdx.x * 64;
    const int m0 = blockIdx.y * 64;
    if (n0 >= N || m0 >= M) return;
    const int M_tile = min(64, M - m0);
    const int K64 = K >> 6;
    const size_t row_b = quant_row_bytes_dev(TY, K);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wf = wid & 1;   // 0..1 -> 32 output cols each
    const int wn = wid >> 1;  // 0..3 -> 16 token rows each
    const int g = lane >> 2;
    const int t = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;

    constexpr int M_ROWS = has_min_term<TY>() ? 64 : 1;
    union Smem {
        struct {
            QAct64  act[2][64];
            uint8_t w[2][64][80];
            float   s[2][64][4];
            float   m[2][M_ROWS][2];
        } pipe;
        float out[64][64];
    };
    __shared__ __align__(16) Smem sm;
    __shared__ __align__(16) uint32_t sgrid[smem_grid_bytes<TY>() / 4];
    stage_smem_codebook<TY>(sgrid, tid, 256);
    __syncthreads();

    const int dec_wr = tid >> 1;
    const int dec_h  = tid & 1;
    const int dec_gn = n0 + dec_wr;
    const uint8_t *dec_row_ptr = (tid < 128 && dec_gn < N) ? (W_quant + size_t(dec_gn) * row_b) : nullptr;

    auto issue_act = [&](int stg, int k_blk) {
        for (int c = tid; c < 64 * 5; c += 256) {
            const int r = c / 5;
            const int q = c % 5;
            const uint8_t *src = reinterpret_cast<const uint8_t *>(A_q8 + size_t(m0 + (r < M_tile ? r : 0)) * K64 + k_blk) + q * 16;
            uint8_t *dst = reinterpret_cast<uint8_t *>(&sm.pipe.act[stg][r]) + q * 16;
            i8_cp_async16(dst, src, (r < M_tile) ? 16 : 0);
        }
        i8_cp_commit();
    };

    [[maybe_unused]] auto load_weights = [&](int stg, int k_blk) {
        if (tid < 128) {
            uint32_t *dst_u32 = reinterpret_cast<uint32_t *>(&sm.pipe.w[stg][dec_wr][dec_h * 32]);
            if (dec_row_ptr) {
                float sc0 = 0.0f, sc1 = 0.0f, mn0 = 0.0f;
                decode_subblock32_s8<TY>(dec_row_ptr, k_blk * 64 + dec_h * 32, sgrid, dst_u32, sc0, sc1, mn0);
                sm.pipe.s[stg][dec_wr][2 * dec_h + 0] = sc0;
                sm.pipe.s[stg][dec_wr][2 * dec_h + 1] = sc1;
                if constexpr (has_min_term<TY>()) sm.pipe.m[stg][dec_wr][dec_h] = mn0;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) dst_u32[i] = 0u;
                sm.pipe.s[stg][dec_wr][2 * dec_h + 0] = 0.0f;
                sm.pipe.s[stg][dec_wr][2 * dec_h + 1] = 0.0f;
                if constexpr (has_min_term<TY>()) sm.pipe.m[stg][dec_wr][dec_h] = 0.0f;
            }
        }
    };

    float acc[2][2][4] = {};
    issue_act(0, 0);
    if (dec_row_ptr && K64 > 1) prefetch_subblock32_l2<TY>(dec_row_ptr, 64 + dec_h * 32);
    load_weights(0, 0);
    i8_cp_wait0();
    __syncthreads();

    for (int k_blk = 0; k_blk < K64; ++k_blk) {
        const int cur = k_blk & 1;
        const int nxt = cur ^ 1;
        if (k_blk + 1 < K64) {
            issue_act(nxt, k_blk + 1);
            if (dec_row_ptr && k_blk + 2 < K64) {
                prefetch_subblock32_l2<TY>(dec_row_ptr, (k_blk + 2) * 64 + dec_h * 32);
            }
        }
        mma_stage64_accumulate<TY>(acc, sm.pipe.w[cur], sm.pipe.s[cur], sm.pipe.m[cur], sm.pipe.act[cur], wf, wn, g, t, lm, l8);
        if (k_blk + 1 < K64) {
            load_weights(nxt, k_blk + 1);
            i8_cp_wait0();
            __syncthreads();
        }
    }

    __syncthreads();
    const int wm_base = wf * 32;
    const int tn_base = wn * 16;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int c_a = wm_base + mi * 16 + g;
        const int c_b = c_a + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int r0 = tn_base + ni * 8 + 2 * t;
            const int r1 = r0 + 1;
            if (r0 < M_tile) {
                sm.out[r0][c_a] = acc[mi][ni][0];
                sm.out[r0][c_b] = acc[mi][ni][2];
            }
            if (r1 < M_tile) {
                sm.out[r1][c_a] = acc[mi][ni][1];
                sm.out[r1][c_b] = acc[mi][ni][3];
            }
        }
    }
    __syncthreads();

    // 100% coalesced 32-wide float stores!
    for (int idx = tid; idx < M_tile * 64; idx += 256) {
        const int r = idx >> 6;
        const int c = idx & 63;
        const int gn = n0 + c;
        if (gn < N) Y_f32[size_t(m0 + r) * N + gn] = sm.out[r][c];
    }
#endif
}

// Kernel 4: Fused Dense Gate + Up + SwiGLU -> `QAct64` (Shared Expert in 1 kernel, ZERO `sh_gate`/`sh_up` DRAM!)
// Grid = dim3(N / 64, (M + 63) / 64), Block = 256. Requires `N % 64 == 0 && K % 64 == 0`.
template<int TY>
__global__ void __launch_bounds__(256, 2) k_dense_int8_gate_up_swiglu(
    const QAct64 *__restrict__ A_q8,
    const uint8_t *__restrict__ W_gate,
    const uint8_t *__restrict__ W_up,
    QAct64 *__restrict__ out_mid_q8,
    int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int n0 = blockIdx.x * 64;
    const int m0 = blockIdx.y * 64;
    if (n0 >= N || m0 >= M) return;
    const int M_tile = min(64, M - m0);
    const int K64 = K >> 6;
    const size_t row_b = quant_row_bytes_dev(TY, K);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wf = wid & 1;
    const int wn = wid >> 1;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;

    constexpr int M_ROWS = has_min_term<TY>() ? 64 : 1;
    union Smem {
        struct {
            QAct64  act[2][64];
            uint8_t wg[2][64][80];
            uint8_t wu[2][64][80];
            float   sg[2][64][4];
            float   su[2][64][4];
            float   mg[2][M_ROWS][2];
            float   mu[2][M_ROWS][2];
        } pipe;
        float swiglu[64][65];
    };
    __shared__ __align__(16) Smem sm;
    __shared__ __align__(16) uint32_t sgrid[smem_grid_bytes<TY>() / 4];
    stage_smem_codebook<TY>(sgrid, tid, 256);
    __syncthreads();

    const bool is_up = (tid >= 128);
    const int local = tid & 127;
    const int dec_wr = local >> 1;
    const int dec_h  = local & 1;
    const int dec_gn = n0 + dec_wr;
    const uint8_t *dec_row_ptr = (dec_gn < N)
        ? ((is_up ? W_up : W_gate) + size_t(dec_gn) * row_b)
        : nullptr;

    auto issue_act = [&](int stg, int k_blk) {
        for (int c = tid; c < 64 * 5; c += 256) {
            const int r = c / 5;
            const int q = c % 5;
            const uint8_t *src = reinterpret_cast<const uint8_t *>(A_q8 + size_t(m0 + (r < M_tile ? r : 0)) * K64 + k_blk) + q * 16;
            uint8_t *dst = reinterpret_cast<uint8_t *>(&sm.pipe.act[stg][r]) + q * 16;
            i8_cp_async16(dst, src, (r < M_tile) ? 16 : 0);
        }
        i8_cp_commit();
    };

    [[maybe_unused]] auto load_gate_up = [&](int stg, int k_blk) {
        uint32_t *dst_u32 = reinterpret_cast<uint32_t *>(
            is_up ? &sm.pipe.wu[stg][dec_wr][dec_h * 32] : &sm.pipe.wg[stg][dec_wr][dec_h * 32]);
        float (&dst_s)[64][4] = is_up ? sm.pipe.su[stg] : sm.pipe.sg[stg];
        if (dec_row_ptr) {
            float sc0 = 0.0f, sc1 = 0.0f, mn0 = 0.0f;
            decode_subblock32_s8<TY>(dec_row_ptr, k_blk * 64 + dec_h * 32, sgrid, dst_u32, sc0, sc1, mn0);
            dst_s[dec_wr][2 * dec_h + 0] = sc0;
            dst_s[dec_wr][2 * dec_h + 1] = sc1;
            if constexpr (has_min_term<TY>()) {
                (is_up ? sm.pipe.mu[stg] : sm.pipe.mg[stg])[dec_wr][dec_h] = mn0;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) dst_u32[i] = 0u;
            dst_s[dec_wr][2 * dec_h + 0] = 0.0f;
            dst_s[dec_wr][2 * dec_h + 1] = 0.0f;
            if constexpr (has_min_term<TY>()) {
                (is_up ? sm.pipe.mu[stg] : sm.pipe.mg[stg])[dec_wr][dec_h] = 0.0f;
            }
        }
    };

    float acc_g[2][2][4] = {};
    float acc_u[2][2][4] = {};
    const int wm_base = wf * 32;
    const int tn_base = wn * 16;

    issue_act(0, 0);
    if (dec_row_ptr && K64 > 1) prefetch_subblock32_l2<TY>(dec_row_ptr, 64 + dec_h * 32);
    load_gate_up(0, 0);
    i8_cp_wait0();
    __syncthreads();

    for (int k_blk = 0; k_blk < K64; ++k_blk) {
        const int cur = k_blk & 1;
        const int nxt = cur ^ 1;
        if (k_blk + 1 < K64) {
            issue_act(nxt, k_blk + 1);
            if (dec_row_ptr && k_blk + 2 < K64) {
                prefetch_subblock32_l2<TY>(dec_row_ptr, (k_blk + 2) * 64 + dec_h * 32);
            }
        }
        mma_stage64_accumulate<TY>(acc_g, sm.pipe.wg[cur], sm.pipe.sg[cur], sm.pipe.mg[cur], sm.pipe.act[cur], wf, wn, g, t, lm, l8);
        mma_stage64_accumulate<TY>(acc_u, sm.pipe.wu[cur], sm.pipe.su[cur], sm.pipe.mu[cur], sm.pipe.act[cur], wf, wn, g, t, lm, l8);
        if (k_blk + 1 < K64) {
            load_gate_up(nxt, k_blk + 1);
            i8_cp_wait0();
            __syncthreads();
        }
    }

    __syncthreads();
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int f_a = wm_base + mi * 16 + g;
        const int f_b = f_a + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int r0 = tn_base + ni * 8 + 2 * t;
            const int r1 = r0 + 1;
            auto swi = [](float gv, float uv) -> float { return (gv / (1.0f + __expf(-gv))) * uv; };
            if (r0 < M_tile) {
                sm.swiglu[r0][f_a] = swi(acc_g[mi][ni][0], acc_u[mi][ni][0]);
                sm.swiglu[r0][f_b] = swi(acc_g[mi][ni][2], acc_u[mi][ni][2]);
            }
            if (r1 < M_tile) {
                sm.swiglu[r1][f_a] = swi(acc_g[mi][ni][1], acc_u[mi][ni][1]);
                sm.swiglu[r1][f_b] = swi(acc_g[mi][ni][3], acc_u[mi][ni][3]);
            }
        }
    }
    __syncthreads();

    const int F64 = N >> 6;
    const int fb = blockIdx.x;
    for (int r = wid; r < M_tile; r += 8) {
        const float v0 = sm.swiglu[r][lane];
        const float v1 = sm.swiglu[r][lane + 32];
        const float am0 = quant::d_warp_max_nonneg(fabsf(v0));
        const float am1 = quant::d_warp_max_nonneg(fabsf(v1));
        const float d0 = am0 / 127.0f;
        const float d1 = am1 / 127.0f;
        const float id0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
        const float id1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
        const int q0 = (am0 > 0.0f) ? __float2int_rn(v0 * id0) : 0;
        const int q1 = (am1 > 0.0f) ? __float2int_rn(v1 * id1) : 0;
        int sum0 = q0, sum1 = q1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, off);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, off);
        }
        QAct64 *dst = out_mid_q8 + size_t(m0 + r) * F64 + fb;
        dst->qs[lane]      = static_cast<int8_t>(q0);
        dst->qs[lane + 32] = static_cast<int8_t>(q1);
        if (lane == 0) {
            dst->d0 = d0;
            dst->d1 = d1;
            dst->s0 = d0 * float(sum0);
            dst->s1 = d1 * float(sum1);
        }
    }
#endif
}

inline bool launch_dense_int8_tc(
    int ty, const QAct64 *A_q8, const void *W_quant, float *Y_f32,
    int M, int N, int K, cudaStream_t st) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0 || !supports_int8_moe_ty(ty)) return false;
    if ((ty == 12 || ty == 13 || ty == 14 || ty == 16 || ty == 17 || ty == 18 || ty == 21 || ty == 22 || ty == 23) && (K & 255) != 0)
        return false;
    dim3 grid(unsigned((N + 63) / 64), unsigned((M + 63) / 64));
    const uint8_t *w = static_cast<const uint8_t *>(W_quant);
    switch (ty) {
        case 2:  k_dense_int8_tc_64x64<2> <<<grid, 256, 0, st>>>(A_q8, w, Y_f32, M, N, K); return true;
        case 6:  k_dense_int8_tc_64x64<6> <<<grid, 256, 0, st>>>(A_q8, w, Y_f32, M, N, K); return true;
        case 7:  k_dense_int8_tc_64x64<7> <<<grid, 256, 0, st>>>(A_q8, w, Y_f32, M, N, K); return true;
        case 8:  k_dense_int8_tc_64x64<8> <<<grid, 256, 0, st>>>(A_q8, w, Y_f32, M, N, K); return true;
        case 12: k_dense_int8_tc_64x64<12><<<grid, 256, 0, st>>>(A_q8, w, Y_f32, M, N, K); return true;
        case 13: k_dense_int8_tc_64x64<13><<<grid, 256, 0, st>>>(A_q8, w, Y_f32, M, N, K); return true;
        case 14: k_dense_int8_tc_64x64<14><<<grid, 256, 0, st>>>(A_q8, w, Y_f32, M, N, K); return true;
        case 16: k_dense_int8_tc_64x64<16><<<grid, 256, 0, st>>>(A_q8, w, Y_f32, M, N, K); return true;
        case 17: k_dense_int8_tc_64x64<17><<<grid, 256, 0, st>>>(A_q8, w, Y_f32, M, N, K); return true;
        case 18: k_dense_int8_tc_64x64<18><<<grid, 256, 0, st>>>(A_q8, w, Y_f32, M, N, K); return true;
        case 20: k_dense_int8_tc_64x64<20><<<grid, 256, 0, st>>>(A_q8, w, Y_f32, M, N, K); return true;
        case 21: k_dense_int8_tc_64x64<21><<<grid, 256, 0, st>>>(A_q8, w, Y_f32, M, N, K); return true;
        case 22: k_dense_int8_tc_64x64<22><<<grid, 256, 0, st>>>(A_q8, w, Y_f32, M, N, K); return true;
        case 23: k_dense_int8_tc_64x64<23><<<grid, 256, 0, st>>>(A_q8, w, Y_f32, M, N, K); return true;
        case 42: k_dense_int8_tc_64x64<42><<<grid, 256, 0, st>>>(A_q8, w, Y_f32, M, N, K); return true;
        default: return false;
    }
}

inline bool launch_dense_int8_gate_up_swiglu(
    int ty, const QAct64 *A_q8, const void *W_gate, const void *W_up, QAct64 *out_mid_q8,
    int M, int N, int K, cudaStream_t st) {
    if (M <= 0 || N <= 0 || K <= 0 || (N & 63) != 0 || (K & 63) != 0 || !supports_int8_moe_ty(ty)) return false;
    if ((ty == 12 || ty == 13 || ty == 14 || ty == 16 || ty == 17 || ty == 18 || ty == 21 || ty == 22 || ty == 23) && (K & 255) != 0)
        return false;
    dim3 grid(unsigned(N / 64), unsigned((M + 63) / 64));
    const uint8_t *wg = static_cast<const uint8_t *>(W_gate);
    const uint8_t *wu = static_cast<const uint8_t *>(W_up);
    switch (ty) {
        case 2:  k_dense_int8_gate_up_swiglu<2> <<<grid, 256, 0, st>>>(A_q8, wg, wu, out_mid_q8, M, N, K); return true;
        case 6:  k_dense_int8_gate_up_swiglu<6> <<<grid, 256, 0, st>>>(A_q8, wg, wu, out_mid_q8, M, N, K); return true;
        case 7:  k_dense_int8_gate_up_swiglu<7> <<<grid, 256, 0, st>>>(A_q8, wg, wu, out_mid_q8, M, N, K); return true;
        case 8:  k_dense_int8_gate_up_swiglu<8> <<<grid, 256, 0, st>>>(A_q8, wg, wu, out_mid_q8, M, N, K); return true;
        case 12: k_dense_int8_gate_up_swiglu<12><<<grid, 256, 0, st>>>(A_q8, wg, wu, out_mid_q8, M, N, K); return true;
        case 13: k_dense_int8_gate_up_swiglu<13><<<grid, 256, 0, st>>>(A_q8, wg, wu, out_mid_q8, M, N, K); return true;
        case 14: k_dense_int8_gate_up_swiglu<14><<<grid, 256, 0, st>>>(A_q8, wg, wu, out_mid_q8, M, N, K); return true;
        case 16: k_dense_int8_gate_up_swiglu<16><<<grid, 256, 0, st>>>(A_q8, wg, wu, out_mid_q8, M, N, K); return true;
        case 17: k_dense_int8_gate_up_swiglu<17><<<grid, 256, 0, st>>>(A_q8, wg, wu, out_mid_q8, M, N, K); return true;
        case 18: k_dense_int8_gate_up_swiglu<18><<<grid, 256, 0, st>>>(A_q8, wg, wu, out_mid_q8, M, N, K); return true;
        case 20: k_dense_int8_gate_up_swiglu<20><<<grid, 256, 0, st>>>(A_q8, wg, wu, out_mid_q8, M, N, K); return true;
        case 21: k_dense_int8_gate_up_swiglu<21><<<grid, 256, 0, st>>>(A_q8, wg, wu, out_mid_q8, M, N, K); return true;
        case 22: k_dense_int8_gate_up_swiglu<22><<<grid, 256, 0, st>>>(A_q8, wg, wu, out_mid_q8, M, N, K); return true;
        case 23: k_dense_int8_gate_up_swiglu<23><<<grid, 256, 0, st>>>(A_q8, wg, wu, out_mid_q8, M, N, K); return true;
        case 42: k_dense_int8_gate_up_swiglu<42><<<grid, 256, 0, st>>>(A_q8, wg, wu, out_mid_q8, M, N, K); return true;
        default: return false;
    }
}

} // namespace core_v4
} // namespace wizza
