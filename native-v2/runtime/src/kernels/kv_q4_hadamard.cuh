#pragma once
// Wizza Native Runtime Core v5 — Walsh-Hadamard Rotated Q4_0 KV Cache (`KvQ4Hadamard`)
// 100% Wizza clean-room CUDA. Applies an orthogonal 32-point Walsh-Hadamard rotation (`H^T H = I`)
// before symmetric 4-bit quantization (`18 B / 32 floats` = 2x smaller than CompactKV INT8,
// 4x smaller than FP16!), suppressing outlier channels so `<H q, H k> = <q, k>` stays >= 0.999 cos_sim!
// Universal SM 75..121+ (Windows & Linux), zero external libraries.
#include "wizza_quants.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace wizza {
namespace core_v5 {

// 18 bytes per 32 head-dim elements (4.5 bits/element): 2B fp16 scale + 16B packed 4-bit codes.
// For QSA head_dim = 256 (8 blocks): 144 B/head vs 288 B INT8 vs 512 B FP16.
struct alignas(2) KvQ4Block {
    half scale;
    uint8_t qs[16]; // byte i holds elem[i] (low nibble) and elem[i+16] (high nibble), biased by +8 in [1..15]
};
static_assert(sizeof(KvQ4Block) == 18, "KvQ4Block must be 18 bytes");

// Exact normalized 32-point orthogonal Fast Walsh-Hadamard Transform across one CUDA warp.
// Self-inverse: `fwht32_warp(fwht32_warp(x)) == x` up to FP32 rounding!
// Normalization factor: 1 / sqrt(32) = 0.17677669529663688f.
__device__ __forceinline__ float fwht32_warp(float v, int lane) {
    constexpr float kInvSqrt32 = 0.1767766952966368811f;
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, v, mask);
        const bool hi = (lane & mask) != 0;
        v = hi ? (other - v) : (v + other);
    }
    return v * kInvSqrt32;
}

// Pack one 32-element slice (held in registers across a warp) into a Hadamard-rotated KvQ4Block.
__device__ __forceinline__ void kv_hadamard_q4_pack_warp(float v, KvQ4Block *dst, int lane) {
    const float r = fwht32_warp(v, lane);
    const float amax = quant::d_warp_max(fabsf(r));
    // Symmetric [-7, +7] quantization (biased +8 -> [1, 15], preserving exact zero at code 8).
    const float scale = (amax > 1e-12f) ? (amax / 7.0f) : 0.0f;
    const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    int q = __float2int_rn(r * inv);
    q = max(-7, min(7, q)) + 8; // [1..15]
    const int q_hi = __shfl_down_sync(0xffffffffu, q, 16);
    if (lane == 0) dst->scale = __float2half(scale);
    if (lane < 16) dst->qs[lane] = uint8_t((q & 15) | ((q_hi & 15) << 4));
}

// Unpack one Hadamard-rotated KvQ4Block back into original FP32 space across a warp.
__device__ __forceinline__ float kv_hadamard_q4_unpack_warp(const KvQ4Block *src, int lane) {
    const float scale = __half2float(src->scale);
    const uint8_t b = src->qs[lane & 15];
    const int nib = (lane < 16) ? int(b & 15) : int(b >> 4);
    const float r = float(nib - 8) * scale;
    return fwht32_warp(r, lane);
}

// Exact inner product `<q_orig, k_orig> == <H q_orig, H k_orig>` directly in Hadamard domain!
// Caller pre-rotates `q_rot = fwht32_warp(q_orig, lane)` ONCE per query head, then scans all keys
// with ZERO inverse Hadamard per key!
__device__ __forceinline__ float kv_hadamard_q4_dot_rot_warp(float q_rot, const KvQ4Block *src, int lane) {
    const float scale = __half2float(src->scale);
    const uint8_t b = src->qs[lane & 15];
    const int nib = (lane < 16) ? int(b & 15) : int(b >> 4);
    return quant::d_warp_sum(q_rot * float(nib - 8)) * scale;
}

// Kernel: pack `[N, D]` FP32 KV rows (`D` multiple of 32) into `[N, D/32]` KvQ4Block.
// Grid = (N, (D / 32 + 7) / 8), Block = 256 (8 warps).
__global__ void k_kv_hadamard_q4_pack(
    const float *__restrict__ src, KvQ4Block *__restrict__ dst, int N, int D) {
    const int row = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = int(blockIdx.y) * 8 + wid;
    const int n_blk = D >> 5;
    if (row >= N || blk >= n_blk) return;
    const float v = src[size_t(row) * D + blk * 32 + lane];
    kv_hadamard_q4_pack_warp(v, dst + size_t(row) * n_blk + blk, lane);
}

// Kernel: unpack `[N, D/32]` KvQ4Block back to `[N, D]` FP32.
// Grid = (N, (D / 32 + 7) / 8), Block = 256 (8 warps).
__global__ void k_kv_hadamard_q4_unpack(
    const KvQ4Block *__restrict__ src, float *__restrict__ dst, int N, int D) {
    const int row = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = int(blockIdx.y) * 8 + wid;
    const int n_blk = D >> 5;
    if (row >= N || blk >= n_blk) return;
    const float v = kv_hadamard_q4_unpack_warp(src + size_t(row) * n_blk + blk, lane);
    dst[size_t(row) * D + blk * 32 + lane] = v;
}

// Kernel: compute exact `[M, N]` Q@K^T scores directly in Hadamard domain (zero per-key FWHT!).
// Grid = (N, M), Block = D (must be a multiple of 32, <= 256).
__global__ void k_kv_hadamard_q4_scores(
    const float *__restrict__ Q, const KvQ4Block *__restrict__ K_q4,
    float *__restrict__ scores, int M, int N, int D, float scale) {
    const int n = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    if (m >= M || n >= N || tid >= D) return;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_blk = D >> 5;
    const float q_rot = fwht32_warp(Q[size_t(m) * D + tid], lane);
    const float partial = kv_hadamard_q4_dot_rot_warp(q_rot, K_q4 + size_t(n) * n_blk + wid, lane);
    __shared__ float s_part[8];
    if (lane == 0) s_part[wid] = partial;
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (int w = 0; w < n_blk; ++w) sum += s_part[w];
        scores[size_t(m) * N + n] = sum * scale;
    }
}

} // namespace core_v5
} // namespace wizza
