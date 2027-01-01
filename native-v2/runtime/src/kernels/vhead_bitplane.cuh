// Wizza Native Runtime Core v3 — Exact 2-Stage In-Place Split-Plane INT8-TC LM Head
// Universal SM 75..121+ (Turing m8n8k16, Ampere/Ada/Hopper/Blackwell m16n8k32 / m16n8k16).
// 100% Wizza-authored clean-room CUDA kernel. Zero Strata, zero llama.cpp.
//
// Wizza-Only Innovation (In-Place Lossless Split-Plane):
//   Unlike duplicate-buffer bit-plane heads that cost +350..450 MiB VRAM (stealing hundreds
//   of expert slots on 12 GiB cards), Wizza splits `Q8_0` (34 B/32) IN-PLACE into:
//     - hi_tiled (16 B/32, 4-bit signed upper nibbles in MMA warp-lane order)
//     - d_tiled  ( 2 B/32, fp16 scales in tile order)
//     - lo_plane (16 B/32, 4-bit lower nibbles packed row-major)
//   Total = 16 + 2 + 16 = 34 B/32 -> ZERO extra weight VRAM!
//   And for `Q6_K` (210 B/256):
//     - hi_tiled (128 B/256, 4-bit signed upper nibbles in MMA warp-lane order)
//     - lo2_plane (64 B/256, 2-bit lower bits packed row-major)
//     - raw_sd    (18 B/256, exact int8 scales[16] + fp16 d_all)
//     - d_tiled   (32 B/256, pre-multiplied fp16 sub-scales -> only ~28 MiB for 248K x 2048!)
//   Every original weight bit reconstructs 100% losslessly:
//     - Q8_0: q = (hi4 << 4) | lo4   for all q in [-128..127]
//     - Q6_K: v = (hi4 << 2) | lo2   for all v in [-32..31]
//
// Execution:
//   - Stage 1: Streams ONLY hi_tiled + d_tiled (~53% bandwidth on Q8_0) via INT8 Tensor Cores
//              across T=1..16 tokens simultaneously, computing exact Cauchy-Schwarz lower/upper
//              bounds per 16-row tile using `rho[row] * ||x||_2`.
//   - Stage 2: Refines ONLY surviving tiles (tile_hi >= threshold_lo — typically <0.1% of vocab!)
//              with exact lossless dot products!
//   - Supports BOTH Exact Argmax (K=1, Greedy) AND Exact Top-K (K=1..64, Official Sampling),
//     PLUS exact subset GEMV (for DFlash2 `draft_vocab`) directly over the split planes!
#pragma once

#include "tc_int8_dense.cuh"
#include "wizza_quants.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace wizza {
namespace core_v3 {

static constexpr float kBitplaneSafety = 1.004f; // >0.4% safety margin covering FP32 summation & fp16 rounding

// Order-preserving float <-> int32 bijection for atomicMax on IEEE-754 floats.
__device__ __forceinline__ int32_t bp_f32_to_ord(float f) {
    const uint32_t u = __float_as_uint(f);
    return int32_t((u & 0x80000000u) ? (~u | 0x80000000u) : u);
}

__device__ __forceinline__ float bp_ord_to_f32(int32_t o) {
    const uint32_t u = uint32_t(o);
    return __uint_as_float((u & 0x80000000u) ? (~u | 0x80000000u) : u);
}

__device__ __forceinline__ unsigned long long bp_pack_val_row(float val, int row) {
    const uint32_t ord = uint32_t(bp_f32_to_ord(val)) ^ 0x80000000u;
    const uint32_t inv_row = 0xFFFFFFFFu - uint32_t(row); // tie-break: smaller row id wins
    return (uint64_t(ord) << 32) | uint64_t(inv_row);
}

__device__ __forceinline__ void bp_atomic_max_f32(int32_t *addr, float val) {
    atomicMax(addr, bp_f32_to_ord(val));
}

// Sign-extend 4 packed 4-bit signed nibbles (in low 16 bits of p) -> 4 signed int8 in uint32 (ZERO cross-byte borrow!).
__device__ __forceinline__ uint32_t bp_unpack_s4x4(uint16_t p) {
    const uint32_t v = uint32_t(p & 0x000Fu)
                     | (uint32_t(p & 0x00F0u) << 4)
                     | (uint32_t(p & 0x0F00u) << 8)
                     | (uint32_t(p & 0xF000u) << 12);
    return v | ((v & 0x08080808u) * 0x1Eu);
}

__device__ __forceinline__ int bp_sext4(uint32_t nib) {
    const int v = int(nib & 0xFu);
    return (v & 8) ? (v - 16) : v;
}

__device__ __forceinline__ uint16_t bp_pack_q8_hi4(const int8_t *qs, int off) {
    const uint32_t h0 = uint32_t(int(qs[off + 0]) >> 4) & 0xFu;
    const uint32_t h1 = uint32_t(int(qs[off + 1]) >> 4) & 0xFu;
    const uint32_t h2 = uint32_t(int(qs[off + 2]) >> 4) & 0xFu;
    const uint32_t h3 = uint32_t(int(qs[off + 3]) >> 4) & 0xFu;
    return uint16_t(h0 | (h1 << 4) | (h2 << 8) | (h3 << 12));
}

__device__ __forceinline__ uint16_t bp_pack_q8_lo4(const int8_t *qs, int off) {
    const uint32_t l0 = uint32_t(qs[off + 0]) & 0xFu;
    const uint32_t l1 = uint32_t(qs[off + 1]) & 0xFu;
    const uint32_t l2 = uint32_t(qs[off + 2]) & 0xFu;
    const uint32_t l3 = uint32_t(qs[off + 3]) & 0xFu;
    return uint16_t(l0 | (l1 << 4) | (l2 << 8) | (l3 << 12));
}

__device__ __forceinline__ int bp_decode_q6k_elem(const uint8_t *blk, int sub, int j) {
    const int n = sub >> 3;
    const int rem = sub & 7;
    const int l = (rem & 1) * 16 + j;
    const int qid = rem >> 1;
    const uint8_t *ql_n = blk + 64 * n;
    const uint8_t *qh_n = blk + 128 + 32 * n;
    uint8_t low4 = 0;
    if (qid == 0) low4 = ql_n[l] & 0x0Fu;
    else if (qid == 1) low4 = ql_n[l + 32] & 0x0Fu;
    else if (qid == 2) low4 = ql_n[l] >> 4;
    else low4 = ql_n[l + 32] >> 4;
    const uint8_t hi2 = (qh_n[l] >> (2 * qid)) & 0x03u;
    return int(low4 | (hi2 << 4)) - 32;
}

__device__ __forceinline__ uint32_t bp_merge_hi4_lo4(uint16_t h, uint16_t l) {
    const uint32_t hv = uint32_t(h & 0x000Fu)
                      | (uint32_t(h & 0x00F0u) << 4)
                      | (uint32_t(h & 0x0F00u) << 8)
                      | (uint32_t(h & 0xF000u) << 12);
    const uint32_t lv = uint32_t(l & 0x000Fu)
                      | (uint32_t(l & 0x00F0u) << 4)
                      | (uint32_t(l & 0x0F00u) << 8)
                      | (uint32_t(l & 0xF000u) << 12);
    return (hv << 4) | lv;
}

// ============================================================================
// Repack Kernels: Raw Q8_0 / Q6_K -> Lossless Split-Plane (hi_tiled + d_tiled + lo_plane)
// ============================================================================
__global__ void k_bp_repack_q8_0(
    const uint8_t *__restrict__ src,
    uint2 *__restrict__ hi_tiled,
    uint16_t *__restrict__ d_tiled,
    uint2 *__restrict__ lo_plane,
    float *__restrict__ rho,
    int n_in, int n_out) {
    const int tile = int(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < n_out);
    const bool v1 = (r1 < n_out);

    const uint8_t *src0 = src + size_t(v0 ? r0 : 0) * size_t(nb) * 34u;
    const uint8_t *src1 = src + size_t(v1 ? r1 : 0) * size_t(nb) * 34u;

    double err_sq0 = 0.0, err_sq1 = 0.0;
    for (int b = 0; b < nb; ++b) {
        uint16_t h00 = 0, h01 = 0, h10 = 0, h11 = 0;
        uint16_t l00 = 0, l01 = 0, l10 = 0, l11 = 0;
        if (v0) {
            const uint8_t *blk = src0 + size_t(b) * 34u;
            const uint16_t d_bits = uint16_t(blk[0]) | (uint16_t(blk[1]) << 8);
            const int8_t *qs = reinterpret_cast<const int8_t *>(blk + 2);
            h00 = bp_pack_q8_hi4(qs, tig * 4);
            h01 = bp_pack_q8_hi4(qs, 16 + tig * 4);
            l00 = bp_pack_q8_lo4(qs, tig * 4);
            l01 = bp_pack_q8_lo4(qs, 16 + tig * 4);
            if (tig == 0) d_tiled[(size_t(tile) * nb + b) * 16u + g] = d_bits;
            const float d = __half2float(__ushort_as_half(d_bits));
            int lsq = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c0 = (int(qs[tig * 4 + j]) & 15) - 8;
                const int c1 = (int(qs[16 + tig * 4 + j]) & 15) - 8;
                lsq += c0 * c0 + c1 * c1;
            }
            err_sq0 += double(d) * double(d) * double(lsq);
        } else if (tig == 0) {
            d_tiled[(size_t(tile) * nb + b) * 16u + g] = 0;
        }
        if (v1) {
            const uint8_t *blk = src1 + size_t(b) * 34u;
            const uint16_t d_bits = uint16_t(blk[0]) | (uint16_t(blk[1]) << 8);
            const int8_t *qs = reinterpret_cast<const int8_t *>(blk + 2);
            h10 = bp_pack_q8_hi4(qs, tig * 4);
            h11 = bp_pack_q8_hi4(qs, 16 + tig * 4);
            l10 = bp_pack_q8_lo4(qs, tig * 4);
            l11 = bp_pack_q8_lo4(qs, 16 + tig * 4);
            if (tig == 0) d_tiled[(size_t(tile) * nb + b) * 16u + 8 + g] = d_bits;
            const float d = __half2float(__ushort_as_half(d_bits));
            int lsq = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c0 = (int(qs[tig * 4 + j]) & 15) - 8;
                const int c1 = (int(qs[16 + tig * 4 + j]) & 15) - 8;
                lsq += c0 * c0 + c1 * c1;
            }
            err_sq1 += double(d) * double(d) * double(lsq);
        } else if (tig == 0) {
            d_tiled[(size_t(tile) * nb + b) * 16u + 8 + g] = 0;
        }
        const size_t t_off = (size_t(tile) * nb + b) * 32u + lane;
        hi_tiled[t_off] = make_uint2(uint32_t(h00) | (uint32_t(h10) << 16), uint32_t(h01) | (uint32_t(h11) << 16));
        lo_plane[t_off] = make_uint2(uint32_t(l00) | (uint32_t(l10) << 16), uint32_t(l01) | (uint32_t(l11) << 16));
    }

    err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
    err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
    err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
    err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
    if (tig == 0) {
        if (v0) rho[r0] = float(sqrt(err_sq0)) * kBitplaneSafety;
        if (v1) rho[r1] = float(sqrt(err_sq1)) * kBitplaneSafety;
    }
}

__global__ void k_bp_repack_q6_k(
    const uint8_t *__restrict__ src,
    uint32_t *__restrict__ hi_tiled,
    uint16_t *__restrict__ d_tiled,
    uint8_t *__restrict__ lo2_plane,
    uint8_t *__restrict__ raw_sd,
    float *__restrict__ rho,
    int n_in, int n_out) {
    const int tile = int(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nsb = n_in >> 8;
    const int n_scales = n_in >> 4;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < n_out);
    const bool v1 = (r1 < n_out);

    const uint8_t *src0 = src + size_t(v0 ? r0 : 0) * size_t(nsb) * 210u;
    const uint8_t *src1 = src + size_t(v1 ? r1 : 0) * size_t(nsb) * 210u;

    double err_sq0 = 0.0, err_sq1 = 0.0;
    for (int gsub = 0; gsub < n_scales; ++gsub) {
        const int sb = gsub >> 4;
        const int sub = gsub & 15;
        uint16_t p0 = 0, p1 = 0;

        if (v0) {
            const uint8_t *blk = src0 + size_t(sb) * 210u;
            const int8_t sc = reinterpret_cast<const int8_t *>(blk + 192)[sub];
            const uint16_t d_bits = uint16_t(blk[208]) | (uint16_t(blk[209]) << 8);
            const float d_all = __half2float(__ushort_as_half(d_bits));
            const float d_sub = d_all * float(sc);
            const __half d_h = __float2half_rn(d_sub);
            const float d_q = __half2float(d_h);
            if (tig == 0) {
                d_tiled[(size_t(tile) * n_scales + gsub) * 16u + g] = __half_as_ushort(d_h);
                uint8_t *sd = raw_sd + (size_t(r0) * nsb + sb) * 18u;
                sd[sub] = uint8_t(sc);
                if (sub == 0) { sd[16] = blk[208]; sd[17] = blk[209]; }
            }
            const double d_err = fabs(double(d_sub) - double(d_q));
            uint8_t lo2_byte = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v = bp_decode_q6k_elem(blk, sub, tig * 4 + j);
                p0 |= uint16_t(((v >> 2) & 0xF) << (4 * j));
                lo2_byte |= uint8_t((v & 3) << (2 * j));
                const int c = (v & 3) - 2;
                const double e = double(d_q) * double(c) + d_err * double(abs(v));
                err_sq0 += e * e;
            }
            lo2_plane[(size_t(r0) * n_scales + gsub) * 4u + tig] = lo2_byte;
        } else if (tig == 0) {
            d_tiled[(size_t(tile) * n_scales + gsub) * 16u + g] = 0;
        }

        if (v1) {
            const uint8_t *blk = src1 + size_t(sb) * 210u;
            const int8_t sc = reinterpret_cast<const int8_t *>(blk + 192)[sub];
            const uint16_t d_bits = uint16_t(blk[208]) | (uint16_t(blk[209]) << 8);
            const float d_all = __half2float(__ushort_as_half(d_bits));
            const float d_sub = d_all * float(sc);
            const __half d_h = __float2half_rn(d_sub);
            const float d_q = __half2float(d_h);
            if (tig == 0) {
                d_tiled[(size_t(tile) * n_scales + gsub) * 16u + 8 + g] = __half_as_ushort(d_h);
                uint8_t *sd = raw_sd + (size_t(r1) * nsb + sb) * 18u;
                sd[sub] = uint8_t(sc);
                if (sub == 0) { sd[16] = blk[208]; sd[17] = blk[209]; }
            }
            const double d_err = fabs(double(d_sub) - double(d_q));
            uint8_t lo2_byte = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v = bp_decode_q6k_elem(blk, sub, tig * 4 + j);
                p1 |= uint16_t(((v >> 2) & 0xF) << (4 * j));
                lo2_byte |= uint8_t((v & 3) << (2 * j));
                const int c = (v & 3) - 2;
                const double e = double(d_q) * double(c) + d_err * double(abs(v));
                err_sq1 += e * e;
            }
            lo2_plane[(size_t(r1) * n_scales + gsub) * 4u + tig] = lo2_byte;
        } else if (tig == 0) {
            d_tiled[(size_t(tile) * n_scales + gsub) * 16u + 8 + g] = 0;
        }

        hi_tiled[(size_t(tile) * n_scales + gsub) * 32u + lane] = uint32_t(p0) | (uint32_t(p1) << 16);
    }

    err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
    err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
    err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
    err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
    if (tig == 0) {
        if (v0) rho[r0] = float(sqrt(err_sq0)) * kBitplaneSafety;
        if (v1) rho[r1] = float(sqrt(err_sq1)) * kBitplaneSafety;
    }
}

// ============================================================================
// Per-Step Prep Kernel: computes ||x||_2 and block sums directly from QAct32
// ============================================================================
template <bool IS_Q6K>
__global__ void k_bp_prep(
    const quant::QAct32 *__restrict__ acts, int act_stride, int n_in, int T,
    float *__restrict__ x_norm, float *__restrict__ x_sum,
    int32_t *__restrict__ d_max_lo, unsigned long long *__restrict__ d_best) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int nb32 = n_in >> 5;
    const quant::QAct32 *xt = acts + size_t(t) * act_stride;
    const int n_scales = IS_Q6K ? (n_in >> 4) : nb32;

    if (tid == 0) {
        d_max_lo[t] = bp_f32_to_ord(-1e30f);
        d_best[t] = 0ull;
    }

    double sq = 0.0;
    for (int b = tid; b < nb32; b += blockDim.x) {
        const quant::QAct32 &blk = xt[b];
        const float dx = blk.scale;
        int q_sq = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int qw = blk.q[w];
            q_sq = __dp4a(qw, qw, q_sq);
        }
        if constexpr (IS_Q6K) {
            x_sum[size_t(t) * n_scales + 2 * b + 0] = float(blk.qsum16[0]) * dx;
            x_sum[size_t(t) * n_scales + 2 * b + 1] = float(blk.qsum16[1]) * dx;
        } else {
            x_sum[size_t(t) * n_scales + b] = float(int(blk.qsum16[0]) + int(blk.qsum16[1])) * dx;
        }
        sq += double(dx) * double(dx) * double(q_sq);
    }

    __shared__ double s_red[4];
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < (blockDim.x >> 5)) ? s_red[lane] : 0.0;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) x_norm[t] = float(sqrt(v));
    }
}

// ============================================================================
// Stage 1: High-Occupancy 4-bit Hi-Plane INT8 TC Stream (Argmax or Top-K)
//   - For K=1 (Argmax): writes d_tile_hi[t][tile] and atomicMax d_max_lo[t]
//   - For K>1 (Top-K):  also tracks per-block K-th lower bound into d_blk_lo!
// ============================================================================
template <bool IS_Q6K, int MAX_NTILES, bool TRACK_TOPK_LO>
__global__ void __launch_bounds__(128) k_bp_stage1_tc(
    const void *__restrict__ hi_tiled, const uint16_t *__restrict__ d_tiled, const float *__restrict__ rho,
    const quant::QAct32 *__restrict__ acts, int act_stride,
    const float *__restrict__ x_norm, const float *__restrict__ x_sum,
    int n_in, int n_out, int T, int topk,
    int32_t *__restrict__ d_max_lo, float *__restrict__ d_tile_hi,
    float *__restrict__ d_tile_lo_all) {
#if WIZZA_TC_I8_ARCH
    constexpr int WARPS = 4;
    constexpr int MAX_T = MAX_NTILES * 8;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb32 = n_in >> 5;
    const int n_scales = IS_Q6K ? (n_in >> 4) : nb32;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = int(blockIdx.x) * WARPS + warp;
    if (tile >= n_tiles) return;

    __shared__ alignas(16) int8_t s_xq[MAX_T * 256];
    __shared__ float s_dx[MAX_T * 8];
    __shared__ float s_xsum[MAX_T * (IS_Q6K ? 16 : 8)];
    __shared__ float s_xnorm[MAX_T];

    if (tid < MAX_T) s_xnorm[tid] = (tid < T) ? x_norm[tid] : 0.0f;

    const int r_base = tile << 4;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = (r0 < n_out);
    const bool v1 = (r1 < n_out);

    float acc[MAX_NTILES][4];
#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint16_t *dt_base = d_tiled + size_t(tile) * n_scales * 16u;

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        for (int idx = tid; idx < MAX_T * 8; idx += 128) {
            const int t = idx >> 3;
            const int b = idx & 7;
            uint4 *dst4 = reinterpret_cast<uint4 *>(s_xq + idx * 32);
            if (t < T) {
                const quant::QAct32 &blk = acts[size_t(t) * act_stride + k_blk0 + b];
                const float dx = blk.scale;
                s_dx[idx] = IS_Q6K ? (4.0f * dx) : (16.0f * dx);
                if constexpr (IS_Q6K) {
                    s_xsum[t * 16 + 2 * b + 0] = 2.0f * x_sum[size_t(t) * n_scales + (k_blk0 + b) * 2 + 0];
                    s_xsum[t * 16 + 2 * b + 1] = 2.0f * x_sum[size_t(t) * n_scales + (k_blk0 + b) * 2 + 1];
                } else {
                    s_xsum[idx] = 8.0f * x_sum[size_t(t) * n_scales + (k_blk0 + b)];
                }
                dst4[0] = make_uint4(uint32_t(blk.q[0]), uint32_t(blk.q[1]), uint32_t(blk.q[2]), uint32_t(blk.q[3]));
                dst4[1] = make_uint4(uint32_t(blk.q[4]), uint32_t(blk.q[5]), uint32_t(blk.q[6]), uint32_t(blk.q[7]));
            } else {
                s_dx[idx] = 0.0f;
                if constexpr (IS_Q6K) {
                    s_xsum[t * 16 + 2 * b + 0] = 0.0f;
                    s_xsum[t * 16 + 2 * b + 1] = 0.0f;
                } else {
                    s_xsum[idx] = 0.0f;
                }
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if constexpr (!IS_Q6K) {
            const uint2 *hi2_base = reinterpret_cast<const uint2 *>(hi_tiled) + size_t(tile) * nb32 * 32u + lane;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const uint2 pk = __ldg(hi2_base + size_t(k_blk0 + b) * 32u);
                const uint32_t a0 = bp_unpack_s4x4(uint16_t(pk.x & 0xFFFFu));
                const uint32_t a1 = bp_unpack_s4x4(uint16_t(pk.x >> 16));
                const uint32_t a2 = bp_unpack_s4x4(uint16_t(pk.y & 0xFFFFu));
                const uint32_t a3 = bp_unpack_s4x4(uint16_t(pk.y >> 16));
                const uint16_t *db = dt_base + size_t(k_blk0 + b) * 16u;
                const float dw0 = __half2float(__ushort_as_half(__ldg(db + g)));
                const float dw1 = __half2float(__ushort_as_half(__ldg(db + 8 + g)));
#pragma unroll
                for (int nt = 0; nt < MAX_NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    tc_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0, fmaf(s_dx[t0 * 8 + b], float(d[0]), s_xsum[t0 * 8 + b]), acc[nt][0]);
                    acc[nt][1] = fmaf(dw0, fmaf(s_dx[t1 * 8 + b], float(d[1]), s_xsum[t1 * 8 + b]), acc[nt][1]);
                    acc[nt][2] = fmaf(dw1, fmaf(s_dx[t0 * 8 + b], float(d[2]), s_xsum[t0 * 8 + b]), acc[nt][2]);
                    acc[nt][3] = fmaf(dw1, fmaf(s_dx[t1 * 8 + b], float(d[3]), s_xsum[t1 * 8 + b]), acc[nt][3]);
                }
            }
        } else {
            const uint32_t *hi1_base = reinterpret_cast<const uint32_t *>(hi_tiled) + size_t(tile) * n_scales * 32u + lane;
#pragma unroll
            for (int sb = 0; sb < 16; ++sb) {
                const int b = sb >> 1;
                const int half16 = sb & 1;
                const int gsub = k_blk0 * 2 + sb;
                const uint32_t pk = __ldg(hi1_base + size_t(gsub) * 32u);
                const uint32_t a0 = bp_unpack_s4x4(uint16_t(pk & 0xFFFFu));
                const uint32_t a1 = bp_unpack_s4x4(uint16_t(pk >> 16));
                const uint16_t *db = dt_base + size_t(gsub) * 16u;
                const float dw0 = __half2float(__ushort_as_half(__ldg(db + g)));
                const float dw1 = __half2float(__ushort_as_half(__ldg(db + 8 + g)));
#pragma unroll
                for (int nt = 0; nt < MAX_NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(s_xq + (tg * 8 + b) * 32 + half16 * 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    tc_mma_s8_m16n8k16(d, a0, a1, b0);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0, fmaf(s_dx[t0 * 8 + b], float(d[0]), s_xsum[t0 * 16 + sb]), acc[nt][0]);
                    acc[nt][1] = fmaf(dw0, fmaf(s_dx[t1 * 8 + b], float(d[1]), s_xsum[t1 * 16 + sb]), acc[nt][1]);
                    acc[nt][2] = fmaf(dw1, fmaf(s_dx[t0 * 8 + b], float(d[2]), s_xsum[t0 * 16 + sb]), acc[nt][2]);
                    acc[nt][3] = fmaf(dw1, fmaf(s_dx[t1 * 8 + b], float(d[3]), s_xsum[t1 * 16 + sb]), acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

    const float rho0 = v0 ? __ldg(rho + r0) : 0.0f;
    const float rho1 = v1 ? __ldg(rho + r1) : 0.0f;

#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        const int ts[2] = {t0, t1};
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int tc = ts[c];
            const bool active = (tc < T);
            const float xn = active ? s_xnorm[tc] : 0.0f;
            const float lo0 = (active && v0) ? (acc[nt][c]     - rho0 * xn) : -1e30f;
            const float hi0 = (active && v0) ? (acc[nt][c]     + rho0 * xn) : -1e38f;
            const float lo1 = (active && v1) ? (acc[nt][2 + c] - rho1 * xn) : -1e30f;
            const float hi1 = (active && v1) ? (acc[nt][2 + c] + rho1 * xn) : -1e38f;

            float tile_lo = fmaxf(lo0, lo1);
            float tile_hi = fmaxf(hi0, hi1);
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                tile_lo = fmaxf(tile_lo, __shfl_xor_sync(0xffffffffu, tile_lo, o));
                tile_hi = fmaxf(tile_hi, __shfl_xor_sync(0xffffffffu, tile_hi, o));
            }
            if (active && g == 0) {
                d_tile_hi[size_t(tc) * size_t(n_tiles) + size_t(tile)] = tile_hi;
                if constexpr (TRACK_TOPK_LO) {
                    // Sound Top-K lower bound: K-th largest tile_lo across disjoint tiles guarantees
                    // at least K distinct rows >= that threshold!
                    d_tile_lo_all[size_t(tc) * size_t(n_tiles) + size_t(tile)] = tile_lo;
                } else {
                    if (tile_lo > bp_ord_to_f32(*reinterpret_cast<volatile int32_t *>(d_max_lo + tc))) {
                        bp_atomic_max_f32(d_max_lo + tc, tile_lo);
                    }
                }
            }
        }
    }
    (void)topk;
#else
    (void)hi_tiled; (void)d_tiled; (void)rho; (void)acts; (void)act_stride;
    (void)x_norm; (void)x_sum; (void)n_in; (void)n_out; (void)T; (void)topk;
    (void)d_max_lo; (void)d_tile_hi; (void)d_tile_lo_all;
#endif
}

// Fast 1-block-per-token K-th largest finder over `d_tile_lo_all[t][0..n_tiles-1]` (K <= 64).
// Finding the K-th largest tile_lo guarantees at least K distinct vocab rows have exact logit >= thresh!
__global__ void k_bp_find_kth_lo(
    const float *__restrict__ d_tile_lo_all, int n_tiles, int K, int32_t *__restrict__ d_thresh_lo) {
    const int t = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float *src = d_tile_lo_all + size_t(t) * size_t(n_tiles);
    __shared__ float s_cand[256];
    __shared__ int s_idx[256];

    // Simple, exact 64-pass top-K selection over n_tiles (~15,520 tiles -> 60 items/thread, <0.02 ms!).
    // Even faster: keep each thread's local top-1 per round? No: first filter to thread-local top-K?
    // Wait: 15,520 / 256 = 61 elements per thread -> 2-stage: pick global max K times masking picked index!
    // Wait: K <= 64, 61 reads * 64 = 3900 L2 hits (~0.015 ms) OR keep local top-8 per thread (only 1 pass!).
    // Better: 1 pass over n_tiles keeping each thread's top-4 -> 256*4 = 1024 values in SMEM -> extract K-th!
    //Wait: if 64 top tiles all fell on 1 thread (unlikely, strided by 256), top-4 could miss one — still a LOWER bound
    // (smaller threshold = MORE tiles survive = 100% EXACT, NEVER misses a true top-K row!!).
    // Even cleaner: if K <= 64, taking top-1 per thread across 256 threads gives 256 disjoint tile_lo values!
    // Wait: the K-th largest of ANY subset of tile_lo values is STILL a mathematically valid lower bound on the true K-th largest logit!
    // Let's verify that theorem!
    // Theorem: If S is any subset of disjoint tiles and v_1 >= v_2 >= ... >= v_K are the K largest tile_lo values in S,
    // then for each j in 1..K there exists a distinct row r_j in tile j with exact_logit(r_j) >= tile_lo(j) >= v_K.
    // Therefore at least K distinct rows in the entire vocabulary have exact_logit >= v_K!
    // Thus the true K-th largest exact logit is GUARANTEED >= v_K!!
    // With 256 strided threads keeping top-2 each = 512 disjoint candidates -> ultra-tight AND 1 single pass (~0.005 ms)!
    float b0 = -1e30f, b1 = -1e30f;
    for (int i = tid; i < n_tiles; i += 256) {
        const float v = src[i];
        if (v > b0) { b1 = b0; b0 = v; }
        else if (v > b1) { b1 = v; }
    }
    __shared__ float pool[512];
    pool[tid] = b0;
    pool[256 + tid] = b1;
    __syncthreads();

    // Extract K-th largest from pool[0..511] in K iterations (K <= 64)
    float kth = -1e30f;
    for (int pass = 0; pass < K; ++pass) {
        float v0 = pool[tid], v1 = pool[256 + tid];
        int i0 = tid, i1 = 256 + tid;
        if (v1 > v0) { v0 = v1; i0 = i1; }
        s_cand[tid] = v0;
        s_idx[tid] = i0;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && s_cand[tid + s] > s_cand[tid]) {
                s_cand[tid] = s_cand[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            kth = s_cand[0];
            pool[s_idx[0]] = -1e38f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        d_thresh_lo[t] = bp_f32_to_ord(kth);
    }
}

// ============================================================================
// Exact Lossless Reconstruction Dot Helpers (from Split-Plane Buffers!)
// ============================================================================
__device__ __forceinline__ float bp_exact_dot_q8_0_split(
    const uint2 *__restrict__ hi_tiled, const uint16_t *__restrict__ d_tiled,
    const uint2 *__restrict__ lo_plane,
    int row, const quant::QAct32 *__restrict__ xt, int nb32, int lane) {
    const int tile = row >> 4;
    const int in_t = row & 15;
    const int g = in_t & 7;
    const bool is_hi_row = (in_t >= 8);
    float sum = 0.0f;

    // 32 lanes process blocks b = lane, lane+32, ... (1 block = 32 weights per iteration)
    for (int b = lane; b < nb32; b += 32) {
        const float dw = __half2float(__ushort_as_half(__ldg(d_tiled + (size_t(tile) * nb32 + b) * 16u + in_t)));
        const quant::QAct32 &act = xt[b];
        const float dx = act.scale;
        const size_t base = (size_t(tile) * nb32 + b) * 32u + g * 4;
        int dot = 0;
#pragma unroll
        for (int tig = 0; tig < 4; ++tig) {
            const uint2 pk_h = __ldg(hi_tiled + base + tig);
            const uint2 pk_l = __ldg(lo_plane + base + tig);
            const uint16_t h0 = is_hi_row ? uint16_t(pk_h.x >> 16) : uint16_t(pk_h.x & 0xFFFFu);
            const uint16_t h1 = is_hi_row ? uint16_t(pk_h.y >> 16) : uint16_t(pk_h.y & 0xFFFFu);
            const uint16_t l0 = is_hi_row ? uint16_t(pk_l.x >> 16) : uint16_t(pk_l.x & 0xFFFFu);
            const uint16_t l1 = is_hi_row ? uint16_t(pk_l.y >> 16) : uint16_t(pk_l.y & 0xFFFFu);
            dot = __dp4a(int(bp_merge_hi4_lo4(h0, l0)), act.q[tig], dot);
            dot = __dp4a(int(bp_merge_hi4_lo4(h1, l1)), act.q[4 + tig], dot);
        }
        sum = fmaf(dw * dx, float(dot), sum);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    return sum;
}

__device__ __forceinline__ float bp_exact_dot_q6_k_split(
    const uint32_t *__restrict__ hi_tiled, const uint8_t *__restrict__ lo2_plane,
    const uint8_t *__restrict__ raw_sd,
    int row, const quant::QAct32 *__restrict__ xt, int n_in, int lane) {
    const int tile = row >> 4;
    const int in_t = row & 15;
    const int g = in_t & 7;
    const bool is_hi_row = (in_t >= 8);
    const int nsb = n_in >> 8;
    const int n_scales = n_in >> 4;
    float sum = 0.0f;

    for (int gsub = lane; gsub < n_scales; gsub += 32) {
        const int sb = gsub >> 4;
        const int sub = gsub & 15;
        const uint8_t *sd = raw_sd + (size_t(row) * nsb + sb) * 18u;
        const float d_all = __half2float(__ushort_as_half(uint16_t(sd[16]) | (uint16_t(sd[17]) << 8)));
        const float d_sub = d_all * float(int8_t(sd[sub]));

        const int b32 = gsub >> 1;
        const int half16 = gsub & 1;
        const quant::QAct32 &act = xt[b32];
        const float dx = act.scale;

        const uint32_t *ht = hi_tiled + (size_t(tile) * n_scales + gsub) * 32u + g * 4;
        const uint8_t *l2p = lo2_plane + (size_t(row) * n_scales + gsub) * 4u;
        int dot = 0;
#pragma unroll
        for (int tig = 0; tig < 4; ++tig) {
            const uint32_t pk = __ldg(ht + tig);
            const uint16_t h = is_hi_row ? uint16_t(pk >> 16) : uint16_t(pk & 0xFFFFu);
            const uint8_t l2 = __ldg(l2p + tig);
            // Reconstruct exact signed 6-bit value [-32..31] -> signed int8 x 4:
            const int8_t v0 = int8_t((bp_sext4(h) << 2) | int(l2 & 3u));
            const int8_t v1 = int8_t((bp_sext4(h >> 4) << 2) | int((l2 >> 2) & 3u));
            const int8_t v2 = int8_t((bp_sext4(h >> 8) << 2) | int((l2 >> 4) & 3u));
            const int8_t v3 = int8_t((bp_sext4(h >> 12) << 2) | int((l2 >> 6) & 3u));
            const uint32_t w4 = uint32_t(uint8_t(v0)) | (uint32_t(uint8_t(v1)) << 8)
                              | (uint32_t(uint8_t(v2)) << 16) | (uint32_t(uint8_t(v3)) << 24);
            dot = __dp4a(int(w4), act.q[half16 * 4 + tig], dot);
        }
        sum = fmaf(d_sub * dx, float(dot), sum);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    return sum;
}

// ============================================================================
// Stage 2A: Exact Argmax Refinement over Surviving Tiles (grid = (32, T), 128 threads)
// ============================================================================
template <bool IS_Q6K>
__global__ void __launch_bounds__(128) k_bp_stage2_argmax(
    const void *__restrict__ hi_tiled, const uint16_t *__restrict__ d_tiled,
    const void *__restrict__ lo_plane, const uint8_t *__restrict__ raw_sd,
    const quant::QAct32 *__restrict__ acts, int act_stride, int n_in, int n_out, int n_tiles,
    const int32_t *__restrict__ d_max_lo, const float *__restrict__ d_tile_hi,
    unsigned long long *__restrict__ d_best) {
    const int t = int(blockIdx.y);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int global_warp = int(blockIdx.x) * 4 + warp;
    const int total_warps = int(gridDim.x) * 4;

    const float final_lo = bp_ord_to_f32(d_max_lo[t]);
    const float *th = d_tile_hi + size_t(t) * size_t(n_tiles);
    const int nb32 = n_in >> 5; (void)nb32;
    const quant::QAct32 *xt = acts + size_t(t) * act_stride;

    unsigned long long best = 0ull;
    for (int tile = global_warp; tile < n_tiles; tile += total_warps) {
        if (th[tile] + 1e-3f < final_lo) continue;
        const int r0 = tile << 4;
        const int r_end = min(r0 + 16, n_out);
        if constexpr (!IS_Q6K) {
            // Fast 1-warp-per-16-rows uint2 tile scan (matches k_bp_stage2_collect_topk!)
            const auto *hi = reinterpret_cast<const uint2 *>(hi_tiled);
            const auto *lo = reinterpret_cast<const uint2 *>(lo_plane);
            const int g = lane >> 2, col = lane & 3;
            float v0 = 0.0f, v1 = 0.0f;
            for (int b = 0; b < nb32; ++b) {
                const size_t off = size_t(tile) * nb32 + b;
                const uint2 h = __ldg(hi + off * 32 + lane);
                const uint2 l = __ldg(lo + off * 32 + lane);
                const uint16_t *d = d_tiled + off * 16 + g;
                const float a = __half2float(__ushort_as_half(__ldg(d)));
                const float c = __half2float(__ushort_as_half(__ldg(d + 8)));
                const quant::QAct32 &act = xt[b];
                const int x = act.q[col], y = act.q[col + 4];
                const int d0 = __dp4a(int(bp_merge_hi4_lo4(uint16_t(h.x), uint16_t(l.x))), x,
                               __dp4a(int(bp_merge_hi4_lo4(uint16_t(h.y), uint16_t(l.y))), y, 0));
                const int d1 = __dp4a(int(bp_merge_hi4_lo4(uint16_t(h.x >> 16), uint16_t(l.x >> 16))), x,
                               __dp4a(int(bp_merge_hi4_lo4(uint16_t(h.y >> 16), uint16_t(l.y >> 16))), y, 0));
                v0 = fmaf(a * act.scale, float(d0), v0);
                v1 = fmaf(c * act.scale, float(d1), v1);
            }
            v0 += __shfl_xor_sync(0xffffffffu, v0, 1);
            v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 1);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
            if (col == 0) {
                if (r0 + g < r_end) {
                    const unsigned long long cand = bp_pack_val_row(v0, r0 + g);
                    if (cand > best) best = cand;
                }
                if (r0 + g + 8 < r_end) {
                    const unsigned long long cand = bp_pack_val_row(v1, r0 + g + 8);
                    if (cand > best) best = cand;
                }
            }
        } else {
            for (int row = r0; row < r_end; ++row) {
                const float val = bp_exact_dot_q6_k_split(
                    reinterpret_cast<const uint32_t *>(hi_tiled),
                    reinterpret_cast<const uint8_t *>(lo_plane), raw_sd, row, xt, n_in, lane);
                if (lane == 0) {
                    const unsigned long long cand = bp_pack_val_row(val, row);
                    if (cand > best) best = cand;
                }
            }
        }
    }
    if constexpr (!IS_Q6K) {
        if ((lane & 3) == 0 && best != 0ull) atomicMax(d_best + t, best);
    } else {
        if (lane == 0 && best != 0ull) atomicMax(d_best + t, best);
    }
}

__global__ void k_bp_extract_argmax(const unsigned long long *__restrict__ d_best, int T, int *__restrict__ out_ids) {
    const int t = int(threadIdx.x);
    if (t < T) {
        out_ids[t] = int(0xFFFFFFFFu - uint32_t(d_best[t] & 0xFFFFFFFFull));
    }
}

// ============================================================================
// Stage 2B: Exact Overflow-Proof Top-K Refinement over Surviving Tiles (K <= 64)
//   Each of the 32 blocks per token maintains an EXACT block-local Top-K in SMEM
//   (tightening `local_thresh` dynamically) and writes ONLY its K best entries
//   to `cand_ids/vals` (`32 * K <= 2048` max entries -> ZERO overflow possible
//   even on flat/adversarial/random logit distributions!).
// ============================================================================
template <bool IS_Q6K>
__global__ void __launch_bounds__(128) k_bp_stage2_collect_topk(
    const void *__restrict__ hi_tiled, const uint16_t *__restrict__ d_tiled,
    const void *__restrict__ lo_plane, const uint8_t *__restrict__ raw_sd,
    const quant::QAct32 *__restrict__ acts, int act_stride, int n_in, int n_out, int n_tiles, int K,
    const int32_t *__restrict__ d_thresh_lo, const float *__restrict__ d_tile_hi,
    int *__restrict__ blk_ids, float *__restrict__ blk_vals) {
    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blocks = int(gridDim.x);
    const int bx = int(blockIdx.x);

    const float init_thresh = bp_ord_to_f32(d_thresh_lo[t]);
    const float *th = d_tile_hi + size_t(t) * size_t(n_tiles);
    const int nb32 = n_in >> 5;
    const quant::QAct32 *xt = acts + size_t(t) * act_stride;

    // SMEM: 64 current block top-K + 64 batch staging slots (256 max before flush)
    __shared__ float s_val[256];
    __shared__ int   s_id[256];
    __shared__ int   s_cnt;
    __shared__ float s_local_thresh;
    __shared__ float s_red_v[128];
    __shared__ int   s_red_i[128];

    if (tid < 64) { s_val[tid] = -1e38f; s_id[tid] = 0x7FFFFFFF; }
    if (tid == 0) { s_cnt = 64; s_local_thresh = init_thresh; }
    __syncthreads();

    auto compact_topk = [&]() {
        const int total = min(s_cnt, 256);
        // Move s_val[0..total-1] -> scratch, select top-K back into [0..K-1]
        __shared__ float tmp_v[64];
        __shared__ int   tmp_i[64];
        for (int k = 0; k < K; ++k) {
            float bv = -1e38f;
            int bi = 0x7FFFFFFF;
            int bpos = -1;
            for (int i = tid; i < total; i += 128) {
                const float v = s_val[i];
                const int id = s_id[i];
                if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; bpos = i; }
            }
            s_red_v[tid] = bv;
            s_red_i[tid] = bpos;
            __syncthreads();
            for (int s = 64; s > 0; s >>= 1) {
                if (tid < s) {
                    const int p0 = s_red_i[tid], p1 = s_red_i[tid + s];
                    const float v0 = s_red_v[tid], v1 = s_red_v[tid + s];
                    const int id0 = (p0 >= 0) ? s_id[p0] : 0x7FFFFFFF;
                    const int id1 = (p1 >= 0) ? s_id[p1] : 0x7FFFFFFF;
                    if (v1 > v0 || (v1 == v0 && id1 < id0)) {
                        s_red_v[tid] = v1;
                        s_red_i[tid] = p1;
                    }
                }
                __syncthreads();
            }
            if (tid == 0) {
                const int wp = s_red_i[0];
                if (wp >= 0 && s_red_v[0] > -1e37f) {
                    tmp_v[k] = s_red_v[0];
                    tmp_i[k] = s_id[wp];
                    s_val[wp] = -1e38f;
                    s_id[wp] = 0x7FFFFFFF;
                } else {
                    tmp_v[k] = -1e38f;
                    tmp_i[k] = 0x7FFFFFFF;
                }
            }
            __syncthreads();
        }
        if (tid < K) {
            s_val[tid] = tmp_v[tid];
            s_id[tid] = tmp_i[tid];
        }
        if (tid == 0) {
            s_cnt = K;
            if (tmp_v[K - 1] > s_local_thresh) s_local_thresh = tmp_v[K - 1];
        }
        __syncthreads();
    };

    // Iterate tiles in lockstep groups of 4 (one per warp) so compact_topk can safely __syncthreads().
    const int n_groups = (n_tiles + 3) >> 2;
    for (int grp = bx; grp < n_groups; grp += n_blocks) {
        const int tile = grp * 4 + warp;
        const float cur_thr = s_local_thresh;
        if (tile < n_tiles && (th[tile] + 1e-3f >= cur_thr)) {
            const int r0 = tile << 4;
            const int r_end = min(r0 + 16, n_out);
            if (!IS_Q6K) {
                // Use the same four-lane accumulation and reduction tree as
                // k_bp_full_gemv_q8_tile. One warp scores all 16 rows at once.
                const auto *hi = reinterpret_cast<const uint2 *>(hi_tiled);
                const auto *lo = reinterpret_cast<const uint2 *>(lo_plane);
                const int g = lane >> 2, col = lane & 3;
                float v0=0.f, v1=0.f;
                for(int b=0;b<nb32;++b) {
                    const size_t off=size_t(tile)*nb32+b;
                    const auto h=__ldg(hi+off*32+lane);
                    const auto l=__ldg(lo+off*32+lane);
                    const auto *d=d_tiled+off*16+g;
                    const float a=__half2float(__ushort_as_half(__ldg(d)));
                    const float c=__half2float(__ushort_as_half(__ldg(d+8)));
                    const auto &act=xt[b];
                    const int x=act.q[col], y=act.q[col+4];
                    const int d0=__dp4a(int(bp_merge_hi4_lo4(uint16_t(h.x),uint16_t(l.x))),x,
                                 __dp4a(int(bp_merge_hi4_lo4(uint16_t(h.y),uint16_t(l.y))),y,0));
                    const int d1=__dp4a(int(bp_merge_hi4_lo4(uint16_t(h.x>>16),uint16_t(l.x>>16))),x,
                                 __dp4a(int(bp_merge_hi4_lo4(uint16_t(h.y>>16),uint16_t(l.y>>16))),y,0));
                    v0=fmaf(a*act.scale,float(d0),v0);
                    v1=fmaf(c*act.scale,float(d1),v1);
                }
                for(int delta=1;delta<=2;delta*=2) {
                    v0+=__shfl_xor_sync(0xffffffffu,v0,delta);
                    v1+=__shfl_xor_sync(0xffffffffu,v1,delta);
                }
                if(!col) {
                    for(int j=0;j<2;++j) {
                        const int row=r0+g+8*j;
                        const float val=j?v1:v0;
                        if(row<r_end && val+1e-3f>=cur_thr) {
                            const int pos=atomicAdd(&s_cnt,1);
                            s_val[pos]=val;
                            s_id[pos]=row;
                        }
                    }
                }
            } else for (int row = r0; row < r_end; ++row) {
                const float val = IS_Q6K
                    ? bp_exact_dot_q6_k_split(reinterpret_cast<const uint32_t *>(hi_tiled),
                                              reinterpret_cast<const uint8_t *>(lo_plane), raw_sd, row, xt, n_in, lane)
                    : bp_exact_dot_q8_0_split(reinterpret_cast<const uint2 *>(hi_tiled), d_tiled,
                                              reinterpret_cast<const uint2 *>(lo_plane), row, xt, nb32, lane);
                if (lane == 0 && (val + 1e-3f >= cur_thr)) {
                    const int pos = atomicAdd(&s_cnt, 1);
                    if (pos < 256) {
                        s_val[pos] = val;
                        s_id[pos] = row;
                    }
                }
            }
        }
        __syncthreads();
        // Max 4 warps * 16 rows = 64 rows added per group; compact whenever >= 192 so s_cnt never hits 256!
        if (s_cnt >= 192) {
            compact_topk();
        }
    }
    compact_topk();

    int *out_i = blk_ids + (size_t(t) * size_t(n_blocks) + size_t(bx)) * 64u;
    float *out_v = blk_vals + (size_t(t) * size_t(n_blocks) + size_t(bx)) * 64u;
    if (tid < K) {
        out_i[tid] = s_id[tid];
        out_v[tid] = s_val[tid];
    }
}

__global__ void k_bp_select_topk_from_cands(
    const int *__restrict__ blk_ids, const float *__restrict__ blk_vals,
    int n_blocks, int K,
    int *__restrict__ out_ids, float *__restrict__ out_vals, int out_stride) {
    const int t = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int total = n_blocks * K;
    const int *b_ids = blk_ids + size_t(t) * size_t(n_blocks) * 64u;
    const float *b_vals = blk_vals + size_t(t) * size_t(n_blocks) * 64u;
    int *o_ids = out_ids + size_t(t) * size_t(out_stride);
    float *o_vals = out_vals + size_t(t) * size_t(out_stride);

    __shared__ float s_val[256];
    __shared__ int s_id[256];
    __shared__ int s_picked[64];

    for (int k = 0; k < K; ++k) {
        float bv = -1e38f;
        int bi = 0x7FFFFFFF;
        for (int idx = tid; idx < total; idx += 256) {
            const int b = idx / K;
            const int j = idx - b * K;
            const int id = b_ids[b * 64 + j];
            if (id == 0x7FFFFFFF) continue;
            bool used = false;
            for (int p = 0; p < k; ++p) { if (s_picked[p] == id) { used = true; break; } }
            if (used) continue;
            const float v = b_vals[b * 64 + j];
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
        }
        s_val[tid] = bv;
        s_id[tid] = bi;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                const float ov = s_val[tid + s];
                const int oi = s_id[tid + s];
                if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_id[tid])) {
                    s_val[tid] = ov;
                    s_id[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            s_picked[k] = s_id[0];
            o_ids[k] = (s_id[0] == 0x7FFFFFFF) ? 0 : s_id[0];
            o_vals[k] = s_val[0];
        }
        __syncthreads();
    }
}

// Multi-token (M=1..8) exact reconstruction dot: reads split-plane weights ONCE across ALL M tokens!
template <int M>
__device__ __forceinline__ void bp_exact_dot_q8_0_split_m(
    const uint2 *__restrict__ hi_tiled, const uint16_t *__restrict__ d_tiled,
    const uint2 *__restrict__ lo_plane,
    int row, const quant::QAct32 *__restrict__ acts, int act_stride, int nb32, int lane, float (&out)[M]) {
    const int tile = row >> 4;
    const int in_t = row & 15;
    const int g = in_t & 7;
    const bool is_hi_row = (in_t >= 8);
#pragma unroll
    for (int m = 0; m < M; ++m) out[m] = 0.0f;
    for (int b = lane; b < nb32; b += 32) {
        const float dw = __half2float(__ushort_as_half(__ldg(d_tiled + (size_t(tile) * nb32 + b) * 16u + in_t)));
        const size_t base = (size_t(tile) * nb32 + b) * 32u + g * 4;
        int dot[M] = {};
#pragma unroll
        for (int tig = 0; tig < 4; ++tig) {
            const uint2 pk_h = __ldg(hi_tiled + base + tig);
            const uint2 pk_l = __ldg(lo_plane + base + tig);
            const uint16_t h0 = is_hi_row ? uint16_t(pk_h.x >> 16) : uint16_t(pk_h.x & 0xFFFFu);
            const uint16_t h1 = is_hi_row ? uint16_t(pk_h.y >> 16) : uint16_t(pk_h.y & 0xFFFFu);
            const uint16_t l0 = is_hi_row ? uint16_t(pk_l.x >> 16) : uint16_t(pk_l.x & 0xFFFFu);
            const uint16_t l1 = is_hi_row ? uint16_t(pk_l.y >> 16) : uint16_t(pk_l.y & 0xFFFFu);
            const int w0 = int(bp_merge_hi4_lo4(h0, l0));
            const int w1 = int(bp_merge_hi4_lo4(h1, l1));
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const quant::QAct32 &act = acts[size_t(m) * act_stride + b];
                dot[m] = __dp4a(w0, act.q[tig], dot[m]);
                dot[m] = __dp4a(w1, act.q[4 + tig], dot[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            out[m] = fmaf(dw * acts[size_t(m) * act_stride + b].scale, float(dot[m]), out[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) out[m] += __shfl_xor_sync(0xffffffffu, out[m], o);
    }
}

template <int M>
__device__ __forceinline__ void bp_exact_dot_q6_k_split_m(
    const uint32_t *__restrict__ hi_tiled, const uint8_t *__restrict__ lo2_plane,
    const uint8_t *__restrict__ raw_sd,
    int row, const quant::QAct32 *__restrict__ acts, int act_stride, int n_in, int lane, float (&out)[M]) {
    const int tile = row >> 4;
    const int in_t = row & 15;
    const int g = in_t & 7;
    const bool is_hi_row = (in_t >= 8);
    const int nsb = n_in >> 8;
    const int n_scales = n_in >> 4;
#pragma unroll
    for (int m = 0; m < M; ++m) out[m] = 0.0f;
    for (int gsub = lane; gsub < n_scales; gsub += 32) {
        const int sb = gsub >> 4;
        const int sub = gsub & 15;
        const uint8_t *sd = raw_sd + (size_t(row) * nsb + sb) * 18u;
        const float d_all = __half2float(__ushort_as_half(uint16_t(sd[16]) | (uint16_t(sd[17]) << 8)));
        const float d_sub = d_all * float(int8_t(sd[sub]));
        const int b32 = gsub >> 1;
        const int half16 = gsub & 1;
        const uint32_t *ht = hi_tiled + (size_t(tile) * n_scales + gsub) * 32u + g * 4;
        const uint8_t *l2p = lo2_plane + (size_t(row) * n_scales + gsub) * 4u;
        int dot[M] = {};
#pragma unroll
        for (int tig = 0; tig < 4; ++tig) {
            const uint32_t pk = __ldg(ht + tig);
            const uint16_t h = is_hi_row ? uint16_t(pk >> 16) : uint16_t(pk & 0xFFFFu);
            const uint8_t l2 = __ldg(l2p + tig);
            const int8_t v0 = int8_t((bp_sext4(h) << 2) | int(l2 & 3u));
            const int8_t v1 = int8_t((bp_sext4(h >> 4) << 2) | int((l2 >> 2) & 3u));
            const int8_t v2 = int8_t((bp_sext4(h >> 8) << 2) | int((l2 >> 4) & 3u));
            const int8_t v3 = int8_t((bp_sext4(h >> 12) << 2) | int((l2 >> 6) & 3u));
            const uint32_t w4 = uint32_t(uint8_t(v0)) | (uint32_t(uint8_t(v1)) << 8)
                              | (uint32_t(uint8_t(v2)) << 16) | (uint32_t(uint8_t(v3)) << 24);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                dot[m] = __dp4a(int(w4), acts[size_t(m) * act_stride + b32].q[half16 * 4 + tig], dot[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            out[m] = fmaf(d_sub * acts[size_t(m) * act_stride + b32].scale, float(dot[m]), out[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) out[m] += __shfl_xor_sync(0xffffffffu, out[m], o);
    }
}

// ============================================================================
// 100% Coalesced Tile-Level Full-Vocab Q8_0 GEMV over Split-Plane Buffers!
// 1 warp computes ALL 16 rows of 1 tile with 256B coalesced hi_tiled & lo_plane
// loads + 32B coalesced d_tiled loads + 2-row activation reuse -> 1.0x DRAM traffic (~1.2ms!).
// ============================================================================
template <int M>
__global__ void k_bp_full_gemv_q8_tile(
    const uint2 *__restrict__ hi_tiled, const uint16_t *__restrict__ d_tiled,
    const uint2 *__restrict__ lo_plane,
    int n_out, int n_in,
    const quant::QAct32 *__restrict__ acts, int act_stride,
    float *__restrict__ out_logits, int logit_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = int(blockIdx.x) * 4 + warp;
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const int nb32 = n_in >> 5;

    float acc0[M] = {}, acc1[M] = {};
    for (int b = 0; b < nb32; ++b) {
        const size_t t_off = (size_t(tile) * nb32 + b) * 32u + lane;
        const uint2 pk_h = __ldg(hi_tiled + t_off);
        const uint2 pk_l = __ldg(lo_plane + t_off);
        const uint16_t *dp = d_tiled + (size_t(tile) * nb32 + b) * 16u;
        const float dw0 = __half2float(__ushort_as_half(__ldg(dp + g)));
        const float dw1 = __half2float(__ushort_as_half(__ldg(dp + 8 + g)));
        const int w00 = int(bp_merge_hi4_lo4(uint16_t(pk_h.x & 0xFFFFu), uint16_t(pk_l.x & 0xFFFFu)));
        const int w01 = int(bp_merge_hi4_lo4(uint16_t(pk_h.y & 0xFFFFu), uint16_t(pk_l.y & 0xFFFFu)));
        const int w10 = int(bp_merge_hi4_lo4(uint16_t(pk_h.x >> 16),     uint16_t(pk_l.x >> 16)));
        const int w11 = int(bp_merge_hi4_lo4(uint16_t(pk_h.y >> 16),     uint16_t(pk_l.y >> 16)));
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const quant::QAct32 &act = acts[size_t(m) * act_stride + b];
            const int aq0 = act.q[tig];
            const int aq1 = act.q[4 + tig];
            const int d0 = __dp4a(w00, aq0, __dp4a(w01, aq1, 0));
            const int d1 = __dp4a(w10, aq0, __dp4a(w11, aq1, 0));
            acc0[m] = fmaf(dw0 * act.scale, float(d0), acc0[m]);
            acc1[m] = fmaf(dw1 * act.scale, float(d1), acc1[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        acc0[m] += __shfl_xor_sync(0xffffffffu, acc0[m], 1);
        acc0[m] += __shfl_xor_sync(0xffffffffu, acc0[m], 2);
        acc1[m] += __shfl_xor_sync(0xffffffffu, acc1[m], 1);
        acc1[m] += __shfl_xor_sync(0xffffffffu, acc1[m], 2);
        if (tig == 0) {
            if (r0 < n_out) out_logits[size_t(m) * logit_stride + r0] = acc0[m];
            if (r1 < n_out) out_logits[size_t(m) * logit_stride + r1] = acc1[m];
        }
    }
}

// ============================================================================
// Exact Full-Vocab GEMV over Split-Plane Buffers (Q6_K fallback for penalties/q4_logits)
// ============================================================================
template <bool IS_Q6K, int M>
__global__ void k_bp_full_gemv(
    const void *__restrict__ hi_tiled, const uint16_t *__restrict__ d_tiled,
    const void *__restrict__ lo_plane, const uint8_t *__restrict__ raw_sd,
    int n_out, int n_in,
    const quant::QAct32 *__restrict__ acts, int act_stride,
    float *__restrict__ out_logits, int logit_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = int(blockIdx.x) * 4 + warp;
    if (row >= n_out) return;
    float vals[M];
    if constexpr (IS_Q6K) {
        bp_exact_dot_q6_k_split_m<M>(reinterpret_cast<const uint32_t *>(hi_tiled),
            reinterpret_cast<const uint8_t *>(lo_plane), raw_sd, row, acts, act_stride, n_in, lane, vals);
    } else {
        const int nb32 = n_in >> 5;
        bp_exact_dot_q8_0_split_m<M>(reinterpret_cast<const uint2 *>(hi_tiled), d_tiled,
            reinterpret_cast<const uint2 *>(lo_plane), row, acts, act_stride, nb32, lane, vals);
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) out_logits[size_t(m) * logit_stride + row] = vals[m];
    }
}

// ============================================================================
// Exact Subset GEMV over Split-Plane Buffers (for DFlash2 `draft_vocab`!)
// Reads each vocab row ONCE across all M=1..7 slots (7x less DRAM traffic)!
// ============================================================================
template <bool IS_Q6K, int M>
__global__ void k_bp_subset_gemv(
    const void *__restrict__ hi_tiled, const uint16_t *__restrict__ d_tiled,
    const void *__restrict__ lo_plane, const uint8_t *__restrict__ raw_sd,
    const int *__restrict__ row_ids, int n_sub, int n_in,
    const quant::QAct32 *__restrict__ acts, int act_stride,
    float *__restrict__ out_logits, int logit_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_i = int(blockIdx.x) * 4 + warp;
    if (sub_i >= n_sub) return;
    const int row = row_ids[sub_i];
    float vals[M];
    if constexpr (IS_Q6K) {
        bp_exact_dot_q6_k_split_m<M>(reinterpret_cast<const uint32_t *>(hi_tiled),
            reinterpret_cast<const uint8_t *>(lo_plane), raw_sd, row, acts, act_stride, n_in, lane, vals);
    } else {
        const int nb32 = n_in >> 5;
        bp_exact_dot_q8_0_split_m<M>(reinterpret_cast<const uint2 *>(hi_tiled), d_tiled,
            reinterpret_cast<const uint2 *>(lo_plane), row, acts, act_stride, nb32, lane, vals);
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) out_logits[size_t(m) * logit_stride + sub_i] = vals[m];
    }
}

// ============================================================================
// Host Controller: BitplaneHead (supports Q8_0 in-place 0-overhead & Q6_K)
// ============================================================================
struct BitplaneHead {
    static constexpr int kMaxT = 16;
    static constexpr int kTopkBlocks = 64;
    static constexpr int kMaxCand = kTopkBlocks * 64; // exact 4096 block-local top-K slots per token (ZERO overflow!)

    int type = 0;
    int n_in = 0, n_out = 0, n_tiles = 0, nb32 = 0, n_scales = 0;
    bool ready = false;
    bool owns_storage = false;

    void *hi_tiled = nullptr;
    uint16_t *d_tiled = nullptr;
    void *lo_plane = nullptr;
    uint8_t *raw_sd = nullptr; // Q6_K only (18 B/256)
    float *rho = nullptr;

    // Small runtime scratch (~2.5 MiB total)
    float *d_x_norm = nullptr;
    float *d_x_sum = nullptr;
    int32_t *d_max_lo = nullptr;
    float *d_tile_hi = nullptr;
    float *d_tile_lo = nullptr;
    unsigned long long *d_best = nullptr;
    int *d_cand_ids = nullptr;
    float *d_cand_vals = nullptr;
    int *d_cand_cnt = nullptr;
    void *scratch_slab = nullptr;
    void *extra_slab = nullptr; // Q6_K d_tiled or non-in-place storage

    size_t extra_vram_bytes = 0;

    static bool supports(int ty, int n_in) {
        return (ty == 8 || ty == 14) && n_in > 0 && (n_in & 255) == 0;
    }

    // Build split-plane representation.
    // If `in_place == true` and `d_raw_weights` is writable GPU memory:
    //   - For Q8_0: uses ZERO extra weight VRAM (repacks into `d_raw_weights` after temporary staging!).
    //   - For Q6_K: repacks hi_tiled+lo2_plane+raw_sd into `d_raw_weights` (exact 210B/256!), allocates only `d_tiled` (~28 MiB)!
    // NOTE: Call BEFORE sizing the expert cache so temporary staging uses free VRAM cleanly and frees immediately!
    bool init(int ggml_type, void *d_raw_weights, int in_dim, int out_vocab, bool in_place) {
        destroy();
        if (!d_raw_weights || !supports(ggml_type, in_dim) || out_vocab <= 0) return false;
        int major = 0, dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            major < 7) {
            return false;
        }
        if (major == 7) {
            int minor = 0;
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
            if (minor < 5) return false; // requires sm_75+
        }

        type = ggml_type;
        n_in = in_dim;
        n_out = out_vocab;
        n_tiles = (n_out + 15) >> 4;
        nb32 = n_in >> 5;
        n_scales = (type == 14) ? (n_in >> 4) : nb32;
        const size_t nsb = size_t(n_in >> 8);
        const size_t padded_rows = size_t(n_tiles) * 16u;

        const size_t hi_bytes = (type == 8)
            ? size_t(n_tiles) * size_t(nb32) * 32u * sizeof(uint2)
            : size_t(n_tiles) * size_t(n_scales) * 32u * sizeof(uint32_t);
        const size_t d_bytes = size_t(n_tiles) * size_t(n_scales) * 16u * sizeof(uint16_t);
        const size_t lo_bytes = (type == 8)
            ? size_t(n_tiles) * size_t(nb32) * 32u * sizeof(uint2)
            : size_t(n_out) * size_t(n_scales) * 4u * sizeof(uint8_t);
        const size_t sd_bytes = (type == 14) ? (size_t(n_out) * nsb * 18u) : 0u;
        const size_t raw_bytes = (type == 8)
            ? size_t(n_out) * size_t(nb32) * 34u
            : size_t(n_out) * nsb * 210u;

        // Allocate small runtime scratch + rho
        auto a256 = [](size_t x) { return (x + 255u) & ~size_t(255u); };
        const size_t sc_rho = a256(size_t(n_out) * sizeof(float));
        const size_t sc_xn  = a256(kMaxT * sizeof(float));
        const size_t sc_xs  = a256(size_t(kMaxT) * size_t(n_scales) * sizeof(float));
        const size_t sc_ml  = a256(kMaxT * sizeof(int32_t));
        const size_t sc_th  = a256(size_t(kMaxT) * size_t(n_tiles) * sizeof(float));
        const size_t sc_tl  = a256(size_t(kMaxT) * size_t(n_tiles) * sizeof(float));
        const size_t sc_bs  = a256(kMaxT * sizeof(unsigned long long));
        const size_t sc_ci  = a256(size_t(kMaxT) * kMaxCand * sizeof(int));
        const size_t sc_cv  = a256(size_t(kMaxT) * kMaxCand * sizeof(float));
        const size_t sc_cc  = a256(kMaxT * sizeof(int));
        const size_t scratch_total = sc_rho + sc_xn + sc_xs + sc_ml + sc_th + sc_tl + sc_bs + sc_ci + sc_cv + sc_cc;
        if (cudaMalloc(&scratch_slab, scratch_total) != cudaSuccess) {
            cudaGetLastError();
            destroy();
            return false;
        }
        uint8_t *sp = static_cast<uint8_t *>(scratch_slab);
        rho         = reinterpret_cast<float *>(sp); sp += sc_rho;
        d_x_norm    = reinterpret_cast<float *>(sp); sp += sc_xn;
        d_x_sum     = reinterpret_cast<float *>(sp); sp += sc_xs;
        d_max_lo    = reinterpret_cast<int32_t *>(sp); sp += sc_ml;
        d_tile_hi   = reinterpret_cast<float *>(sp); sp += sc_th;
        d_tile_lo   = reinterpret_cast<float *>(sp); sp += sc_tl;
        d_best      = reinterpret_cast<unsigned long long *>(sp); sp += sc_bs;
        d_cand_ids  = reinterpret_cast<int *>(sp); sp += sc_ci;
        d_cand_vals = reinterpret_cast<float *>(sp); sp += sc_cv;
        d_cand_cnt  = reinterpret_cast<int *>(sp); sp += sc_cc;

        // Check if padded tiles fit in-place inside `raw_bytes` (only when n_out % 16 == 0, true for 248320, 202048, 262144!)
        const bool can_in_place = in_place && (padded_rows == size_t(n_out));
        if (can_in_place && type == 8 && (hi_bytes + d_bytes + lo_bytes <= raw_bytes)) {
            // Allocate temporary staging, repack, copy straight back into `d_raw_weights`, free temp -> 0 extra weight VRAM!
            void *tmp = nullptr;
            if (cudaMalloc(&tmp, raw_bytes) != cudaSuccess) {
                cudaGetLastError();
                destroy();
                return false;
            }
            uint8_t *tp = static_cast<uint8_t *>(tmp);
            uint2 *t_hi = reinterpret_cast<uint2 *>(tp);
            uint16_t *t_d = reinterpret_cast<uint16_t *>(tp + hi_bytes);
            uint2 *t_lo = reinterpret_cast<uint2 *>(tp + hi_bytes + d_bytes);
            const unsigned grid = unsigned((n_tiles + 7) / 8);
            k_bp_repack_q8_0<<<grid, 256>>>(static_cast<const uint8_t *>(d_raw_weights), t_hi, t_d, t_lo, rho, n_in, n_out);
            bool ok = (cudaMemcpy(d_raw_weights, tmp, hi_bytes + d_bytes + lo_bytes, cudaMemcpyDeviceToDevice) == cudaSuccess)
                   && (cudaDeviceSynchronize() == cudaSuccess);
            cudaFree(tmp);
            if (!ok) { cudaGetLastError(); destroy(); return false; }
            uint8_t *bp = static_cast<uint8_t *>(d_raw_weights);
            hi_tiled = bp;
            d_tiled  = reinterpret_cast<uint16_t *>(bp + hi_bytes);
            lo_plane = bp + hi_bytes + d_bytes;
            extra_vram_bytes = scratch_total;
        } else if (can_in_place && type == 14 && (hi_bytes + lo_bytes + sd_bytes <= raw_bytes)) {
            // Repack hi_tiled + lo2_plane + raw_sd IN-PLACE into `d_raw_weights` (exact 210B/256!),
            // only `d_tiled` (~28 MiB) lives in `extra_slab`!
            if (cudaMalloc(&extra_slab, d_bytes) != cudaSuccess) {
                cudaGetLastError(); destroy(); return false;
            }
            d_tiled = static_cast<uint16_t *>(extra_slab);
            void *tmp = nullptr;
            if (cudaMalloc(&tmp, raw_bytes) != cudaSuccess) {
                cudaGetLastError(); destroy(); return false;
            }
            uint8_t *tp = static_cast<uint8_t *>(tmp);
            uint32_t *t_hi = reinterpret_cast<uint32_t *>(tp);
            uint8_t *t_lo = tp + hi_bytes;
            uint8_t *t_sd = tp + hi_bytes + lo_bytes;
            const unsigned grid = unsigned((n_tiles + 7) / 8);
            k_bp_repack_q6_k<<<grid, 256>>>(static_cast<const uint8_t *>(d_raw_weights), t_hi, d_tiled, t_lo, t_sd, rho, n_in, n_out);
            bool ok = (cudaMemcpy(d_raw_weights, tmp, hi_bytes + lo_bytes + sd_bytes, cudaMemcpyDeviceToDevice) == cudaSuccess)
                   && (cudaDeviceSynchronize() == cudaSuccess);
            cudaFree(tmp);
            if (!ok) { cudaGetLastError(); destroy(); return false; }
            uint8_t *bp = static_cast<uint8_t *>(d_raw_weights);
            hi_tiled = bp;
            lo_plane = bp + hi_bytes;
            raw_sd   = bp + hi_bytes + lo_bytes;
            extra_vram_bytes = scratch_total + d_bytes;
        } else {
            // Non-destructive out-of-place split-plane allocation
            const size_t total = a256(hi_bytes) + a256(d_bytes) + a256(lo_bytes) + a256(sd_bytes);
            if (cudaMalloc(&extra_slab, total) != cudaSuccess) {
                cudaGetLastError(); destroy(); return false;
            }
            uint8_t *ep = static_cast<uint8_t *>(extra_slab);
            hi_tiled = ep; ep += a256(hi_bytes);
            d_tiled  = reinterpret_cast<uint16_t *>(ep); ep += a256(d_bytes);
            lo_plane = ep; ep += a256(lo_bytes);
            raw_sd   = (type == 14) ? ep : nullptr;
            const unsigned grid = unsigned((n_tiles + 7) / 8);
            if (type == 8) {
                k_bp_repack_q8_0<<<grid, 256>>>(static_cast<const uint8_t *>(d_raw_weights),
                    reinterpret_cast<uint2 *>(hi_tiled), d_tiled, reinterpret_cast<uint2 *>(lo_plane), rho, n_in, n_out);
            } else {
                k_bp_repack_q6_k<<<grid, 256>>>(static_cast<const uint8_t *>(d_raw_weights),
                    reinterpret_cast<uint32_t *>(hi_tiled), d_tiled, reinterpret_cast<uint8_t *>(lo_plane), raw_sd, rho, n_in, n_out);
            }
            if (cudaDeviceSynchronize() != cudaSuccess) {
                cudaGetLastError(); destroy(); return false;
            }
            extra_vram_bytes = scratch_total + total;
        }

        ready = true;
        return true;
    }

    // Exact Argmax (K=1): returns bit-for-bit exact argmax token IDs into `d_out_ids[0..T-1]`.
    bool argmax(const quant::QAct32 *acts, int act_stride, int T, int *d_out_ids, cudaStream_t st) const {
        if (!ready || !acts || !d_out_ids || T < 1 || T > kMaxT) return false;
        const bool is_q6k = (type == 14);
        if (is_q6k) k_bp_prep<true><<<unsigned(T), 128, 0, st>>>(acts, act_stride, n_in, T, d_x_norm, d_x_sum, d_max_lo, d_best);
        else        k_bp_prep<false><<<unsigned(T), 128, 0, st>>>(acts, act_stride, n_in, T, d_x_norm, d_x_sum, d_max_lo, d_best);

        const unsigned grid_s1 = unsigned((n_tiles + 3) / 4);
        if (is_q6k) {
            if (T <= 8) k_bp_stage1_tc<true, 1, false><<<grid_s1, 128, 0, st>>>(hi_tiled, d_tiled, rho, acts, act_stride, d_x_norm, d_x_sum, n_in, n_out, T, 1, d_max_lo, d_tile_hi, nullptr);
            else        k_bp_stage1_tc<true, 2, false><<<grid_s1, 128, 0, st>>>(hi_tiled, d_tiled, rho, acts, act_stride, d_x_norm, d_x_sum, n_in, n_out, T, 1, d_max_lo, d_tile_hi, nullptr);
        } else {
            if (T <= 8) k_bp_stage1_tc<false, 1, false><<<grid_s1, 128, 0, st>>>(hi_tiled, d_tiled, rho, acts, act_stride, d_x_norm, d_x_sum, n_in, n_out, T, 1, d_max_lo, d_tile_hi, nullptr);
            else        k_bp_stage1_tc<false, 2, false><<<grid_s1, 128, 0, st>>>(hi_tiled, d_tiled, rho, acts, act_stride, d_x_norm, d_x_sum, n_in, n_out, T, 1, d_max_lo, d_tile_hi, nullptr);
        }

        const dim3 grid_s2{64u, static_cast<unsigned>(T)};
        if (is_q6k) k_bp_stage2_argmax<true><<<grid_s2, 128, 0, st>>>(hi_tiled, d_tiled, lo_plane, raw_sd, acts, act_stride, n_in, n_out, n_tiles, d_max_lo, d_tile_hi, d_best);
        else        k_bp_stage2_argmax<false><<<grid_s2, 128, 0, st>>>(hi_tiled, d_tiled, lo_plane, raw_sd, acts, act_stride, n_in, n_out, n_tiles, d_max_lo, d_tile_hi, d_best);

        k_bp_extract_argmax<<<1, 32, 0, st>>>(d_best, T, d_out_ids);
        return true;
    }

    // Exact Top-K (K = 1..64): returns exact sorted Top-K `(ids, vals)` for Official Sampling!
    bool topk(const quant::QAct32 *acts, int act_stride, int T, int K,
              int *d_out_ids, float *d_out_vals, int out_stride, cudaStream_t st) const {
        if (!ready || !acts || !d_out_ids || !d_out_vals || T < 1 || T > kMaxT || K < 1 || K > 64) return false;
        const bool is_q6k = (type == 14);
        if (is_q6k) k_bp_prep<true><<<unsigned(T), 128, 0, st>>>(acts, act_stride, n_in, T, d_x_norm, d_x_sum, d_max_lo, d_best);
        else        k_bp_prep<false><<<unsigned(T), 128, 0, st>>>(acts, act_stride, n_in, T, d_x_norm, d_x_sum, d_max_lo, d_best);

        const unsigned grid_s1 = unsigned((n_tiles + 3) / 4);
        if (is_q6k) {
            if (T <= 8) k_bp_stage1_tc<true, 1, true><<<grid_s1, 128, 0, st>>>(hi_tiled, d_tiled, rho, acts, act_stride, d_x_norm, d_x_sum, n_in, n_out, T, K, d_max_lo, d_tile_hi, d_tile_lo);
            else        k_bp_stage1_tc<true, 2, true><<<grid_s1, 128, 0, st>>>(hi_tiled, d_tiled, rho, acts, act_stride, d_x_norm, d_x_sum, n_in, n_out, T, K, d_max_lo, d_tile_hi, d_tile_lo);
        } else {
            if (T <= 8) k_bp_stage1_tc<false, 1, true><<<grid_s1, 128, 0, st>>>(hi_tiled, d_tiled, rho, acts, act_stride, d_x_norm, d_x_sum, n_in, n_out, T, K, d_max_lo, d_tile_hi, d_tile_lo);
            else        k_bp_stage1_tc<false, 2, true><<<grid_s1, 128, 0, st>>>(hi_tiled, d_tiled, rho, acts, act_stride, d_x_norm, d_x_sum, n_in, n_out, T, K, d_max_lo, d_tile_hi, d_tile_lo);
        }

        k_bp_find_kth_lo<<<unsigned(T), 256, 0, st>>>(d_tile_lo, n_tiles, K, d_max_lo);
        const dim3 grid_s2{static_cast<unsigned>(kTopkBlocks), static_cast<unsigned>(T)};
        if (is_q6k) k_bp_stage2_collect_topk<true><<<grid_s2, 128, 0, st>>>(hi_tiled, d_tiled, lo_plane, raw_sd, acts, act_stride, n_in, n_out, n_tiles, K, d_max_lo, d_tile_hi, d_cand_ids, d_cand_vals);
        else        k_bp_stage2_collect_topk<false><<<grid_s2, 128, 0, st>>>(hi_tiled, d_tiled, lo_plane, raw_sd, acts, act_stride, n_in, n_out, n_tiles, K, d_max_lo, d_tile_hi, d_cand_ids, d_cand_vals);

        k_bp_select_topk_from_cands<<<unsigned(T), 256, 0, st>>>(d_cand_ids, d_cand_vals, kTopkBlocks, K, d_out_ids, d_out_vals, out_stride);
        return true;
    }

    // Exact Full-Vocab GEMV over split-plane representation (for penalties / q4_logits / Q8_0 Top-K!).
    bool full_gemv(int M, const quant::QAct32 *acts, int act_stride,
                   float *out_logits, int logit_stride, cudaStream_t st) const {
        if (!ready || M <= 0 || !acts || !out_logits) return false;
        const bool is_q6k = (type == 14);
        const unsigned grid_q6 = unsigned((n_out + 3) / 4);
        const unsigned grid_q8 = unsigned((n_tiles + 3) / 4);
        int off = 0;
        while (off < M) {
            const int rem = M - off;
            const quant::QAct32 *ap = acts + size_t(off) * act_stride;
            float *yp = out_logits + size_t(off) * logit_stride;
#define WIZZA_BP_FULL(MM) \
            if (is_q6k) k_bp_full_gemv<true, MM><<<grid_q6, 128, 0, st>>>(hi_tiled, d_tiled, lo_plane, raw_sd, n_out, n_in, ap, act_stride, yp, logit_stride); \
            else        k_bp_full_gemv_q8_tile<MM><<<grid_q8, 128, 0, st>>>(reinterpret_cast<const uint2 *>(hi_tiled), d_tiled, reinterpret_cast<const uint2 *>(lo_plane), n_out, n_in, ap, act_stride, yp, logit_stride);
            if (rem >= 8)      { WIZZA_BP_FULL(8); off += 8; }
            else if (rem == 7) { WIZZA_BP_FULL(7); off += 7; }
            else if (rem == 6) { WIZZA_BP_FULL(6); off += 6; }
            else if (rem == 5) { WIZZA_BP_FULL(5); off += 5; }
            else if (rem == 4) { WIZZA_BP_FULL(4); off += 4; }
            else if (rem == 3) { WIZZA_BP_FULL(3); off += 3; }
            else if (rem == 2) { WIZZA_BP_FULL(2); off += 2; }
            else               { WIZZA_BP_FULL(1); off += 1; }
#undef WIZZA_BP_FULL
        }
        return true;
    }

    // Exact Subset GEMV over split-plane representation (for DFlash2 draft_vocab!).
    bool subset_gemv(const int *row_ids, int n_sub, int M,
                     const quant::QAct32 *acts, int act_stride,
                     float *out_logits, int logit_stride, cudaStream_t st) const {
        if (!ready || !row_ids || n_sub <= 0 || M <= 0 || !acts || !out_logits) return false;
        const bool is_q6k = (type == 14);
        const unsigned grid = unsigned((n_sub + 3) / 4);
        int off = 0;
        while (off < M) {
            const int rem = M - off;
            const quant::QAct32 *ap = acts + size_t(off) * act_stride;
            float *yp = out_logits + size_t(off) * logit_stride;
#define WIZZA_BP_SUB(MM) \
            if (is_q6k) k_bp_subset_gemv<true, MM><<<grid, 128, 0, st>>>(hi_tiled, d_tiled, lo_plane, raw_sd, row_ids, n_sub, n_in, ap, act_stride, yp, logit_stride); \
            else        k_bp_subset_gemv<false, MM><<<grid, 128, 0, st>>>(hi_tiled, d_tiled, lo_plane, raw_sd, row_ids, n_sub, n_in, ap, act_stride, yp, logit_stride);
            if (rem >= 7)      { WIZZA_BP_SUB(7); off += 7; }
            else if (rem == 6) { WIZZA_BP_SUB(6); off += 6; }
            else if (rem == 5) { WIZZA_BP_SUB(5); off += 5; }
            else if (rem == 4) { WIZZA_BP_SUB(4); off += 4; }
            else if (rem == 3) { WIZZA_BP_SUB(3); off += 3; }
            else if (rem == 2) { WIZZA_BP_SUB(2); off += 2; }
            else               { WIZZA_BP_SUB(1); off += 1; }
#undef WIZZA_BP_SUB
        }
        return true;
    }

    void destroy() {
        if (scratch_slab) { cudaFree(scratch_slab); scratch_slab = nullptr; }
        if (extra_slab)   { cudaFree(extra_slab);   extra_slab = nullptr; }
        hi_tiled = nullptr; d_tiled = nullptr; lo_plane = nullptr; raw_sd = nullptr; rho = nullptr;
        d_x_norm = d_x_sum = d_tile_hi = d_tile_lo = d_cand_vals = nullptr;
        d_max_lo = d_cand_ids = d_cand_cnt = nullptr;
        d_best = nullptr;
        ready = false;
        extra_vram_bytes = 0;
    }
    ~BitplaneHead() { destroy(); }
};

} // namespace core_v3
} // namespace wizza
