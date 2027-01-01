#pragma once
// Wizza Native Runtime Core v3 — 256-Thread Parallel 8-Bit Radix Top-K for QSA Indexer
// 100% Wizza-owned clean-room CUDA (SM 75..121+). Replaces single-warp heap selection!
//
// Selects exact top `group_budget` (`<= 512`) indices from `scores[m, 0..n_groups-1]`
// in 4 histogram passes (32-bit order-preserving IEEE float keys -> 8 bits/pass) + 1 collect pass!
// Complexity: O(n_groups / 256) per token instead of O(n_groups * log(512)) serial heap on 1 warp!
#include <cuda_runtime.h>
#include <stdint.h>

namespace wizza {
namespace core_v3 {

__device__ __forceinline__ uint32_t qsa_f32_to_u32_ord(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Grid = (M), Block = 256. Exact top-K selection for ANY `n_groups` and `group_budget <= 512`.
__global__ void __launch_bounds__(256) k_qsa_radix_topk(
    const float *__restrict__ scores, int n_groups, int group_budget,
    int score_stride, int *__restrict__ out_groups, int out_stride) {
    const int m = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int cap = (group_budget < 512) ? group_budget : 512;
    if (cap <= 0) return;

    const float *row = scores + size_t(m) * size_t(score_stride);
    int *dst = out_groups + size_t(m) * size_t(out_stride);

    if (n_groups <= cap) {
        for (int i = tid; i < n_groups; i += 256) dst[i] = i;
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ int      s_eq_idx[512];
    __shared__ uint32_t s_prefix_val;
    __shared__ int      s_rem;
    __shared__ int      s_gt_cnt;
    __shared__ int      s_eq_cnt;
    __shared__ int      s_exact_done;

    if (tid == 0) {
        s_prefix_val = 0u;
        s_rem = cap;
        s_exact_done = 0;
    }
    __syncthreads();

    // 4-pass MSB-first 8-bit radix threshold discovery with warp-level ballot aggregation
    // (cuts 32-way SMEM atomic contention on float exponent buckets by up to 32x!).
    uint32_t mask = 0u;
    const int lane = tid & 31;
    for (int pass = 0; pass < 4; ++pass) {
        if (s_exact_done) break;
        const int shift = 24 - 8 * pass;
        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t pref = s_prefix_val;
        const int n_round = (n_groups + 255) & ~255;
        for (int i = tid; i < n_round; i += 256) {
            bool active = (i < n_groups);
            uint32_t bucket = 0u;
            if (active) {
                const uint32_t key = qsa_f32_to_u32_ord(row[i]);
                if ((key & mask) == pref) {
                    bucket = (key >> shift) & 0xFFu;
                } else {
                    active = false;
                }
            }
            const uint32_t act_mask = __ballot_sync(0xffffffffu, active);
            if (active) {
                const uint32_t same = __match_any_sync(act_mask, bucket);
                if (__ffs(same) - 1 == lane) {
                    atomicAdd(&s_hist[bucket], uint32_t(__popc(same)));
                }
            }
        }
        __syncthreads();

        // Single-thread scan from bucket 255 down to 0 (256 iterations in SMEM)
        if (tid == 0) {
            int rem = s_rem;
            uint32_t chosen = 0u;
            int chosen_cnt = 0;
            for (int b = 255; b >= 0; --b) {
                const int cnt = int(s_hist[b]);
                if (cnt >= rem) {
                    chosen = uint32_t(b);
                    chosen_cnt = cnt;
                    break;
                }
                rem -= cnt;
            }
            s_prefix_val = pref | (chosen << shift);
            s_rem = rem;
            if (chosen_cnt == rem) {
                // Every element in `chosen` belongs to top-K (zero tie-breaking needed beyond this byte!)
                s_exact_done = 1;
            }
        }
        __syncthreads();
        mask |= (0xFFu << shift);
    }

    const uint32_t thresh = s_prefix_val;
    const uint32_t cmp_mask = s_exact_done ? mask : 0xffffffffu;
    if (tid == 0) { s_gt_cnt = 0; s_eq_cnt = 0; }
    __syncthreads();

    // Single-pass collect: `key > thresh` goes directly to `dst`, `key == thresh` buffers into SMEM `s_eq_idx`!
    for (int i = tid; i < n_groups; i += 256) {
        const uint32_t key = qsa_f32_to_u32_ord(row[i]) & cmp_mask;
        if (key > thresh) {
            const int pos = atomicAdd(&s_gt_cnt, 1);
            if (pos < cap) dst[pos] = i;
        } else if (key == thresh) {
            const int pos = atomicAdd(&s_eq_cnt, 1);
            if (pos < 512) s_eq_idx[pos] = i;
        }
    }
    __syncthreads();

    // Copy exact remaining tie slots from SMEM (eliminates second DRAM scan!)
    const int gt = s_gt_cnt;
    const int need_eq = cap - gt;
    if (need_eq > 0) {
        const int avail = (s_eq_cnt < 512) ? s_eq_cnt : 512;
        const int take = (need_eq < avail) ? need_eq : avail;
        for (int i = tid; i < take; i += 256) {
            dst[gt + i] = s_eq_idx[i];
        }
    }
}

} // namespace core_v3
} // namespace wizza
