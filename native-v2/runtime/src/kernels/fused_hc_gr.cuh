#pragma once
// Wizza Native Runtime Core v3 — Fused Hyper-Connection Down+SiLU+Inject & Warp-Sum-8
// 100% Wizza-owned clean-room CUDA (SM 75..121+). Zero Strata, zero llama.cpp.
//
// Fuses 3 separate launches per HC block (80x/layer-pass on Qwen4, 96x on Flash Next!):
//   1. `hc_down`   [R x D]
//   2. `scale_silu` (x / C -> SiLU)
//   3. `hc_inject` [C x D]
// into ONE single kernel launch (`grid = R + C`, `block = 128`) keeping `d_hn` hot in L2,
// plus 4-shuffle-per-element `warp_sum8` reducing 8 tokens in 9 shuffles instead of 40!
#include "wizza_quants.cuh"
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace wizza {
namespace core_v3 {

// Reduce 8 float values across a 32-thread warp in ONLY 9 shuffles (vs 40 for 8x d_warp_sum)!
// Output: lane m (for m in 0..7) holds the warp sum of v[m].
__device__ __forceinline__ float warp_sum8_to_lane(const float (&v)[8], int lane) {
    // Stage 1: pair-reduce within groups of 4 lanes? Simpler & exact:
    // Reduce across 32 lanes by first splitting 8 streams across 8 lane-groups of 4 lanes each?
    // Even simpler: butterfly exchange between pairs so each lane accumulates its assigned token!
    // Lane ownership: group g = lane & 7 owns token g across all 4 quadrants (lane >> 3 = 0..3).
    // Step 1: 4-way reduce within each quadrant? Let's use the exact 9-shuffle butterfly:
    //   Pairwise sum (v[0],v[1]), (v[2],v[3]), (v[4],v[5]), (v[6],v[7]) across xor 1 -> 4 values
    //   Then across xor 2 -> 2 values, then xor 4 -> 1 value (lane & 7 now owns token `lane & 7`!)
    //   Then sum that 1 value across xor 8 and xor 16 (2 shuffles) -> total = 4 + 2 + 1 + 2 = 9 shuffles!
    const int b0 = lane & 1;
    float a0 = b0 ? v[0] : v[1];
    float s0 = (b0 ? v[1] : v[0]) + __shfl_xor_sync(0xffffffffu, a0, 1);
    float a1 = b0 ? v[2] : v[3];
    float s1 = (b0 ? v[3] : v[2]) + __shfl_xor_sync(0xffffffffu, a1, 1);
    float a2 = b0 ? v[4] : v[5];
    float s2 = (b0 ? v[5] : v[4]) + __shfl_xor_sync(0xffffffffu, a2, 1);
    float a3 = b0 ? v[6] : v[7];
    float s3 = (b0 ? v[7] : v[6]) + __shfl_xor_sync(0xffffffffu, a3, 1);

    const int b1 = (lane >> 1) & 1;
    float p0 = b1 ? s0 : s1;
    float q0 = (b1 ? s1 : s0) + __shfl_xor_sync(0xffffffffu, p0, 2);
    float p1 = b1 ? s2 : s3;
    float q1 = (b1 ? s3 : s2) + __shfl_xor_sync(0xffffffffu, p1, 2);

    const int b2 = (lane >> 2) & 1;
    float r0 = b2 ? q0 : q1;
    float val = (b2 ? q1 : q0) + __shfl_xor_sync(0xffffffffu, r0, 4);

    val += __shfl_xor_sync(0xffffffffu, val, 8);
    val += __shfl_xor_sync(0xffffffffu, val, 16);
    // Now lane `m` (and lane `m+8`, `m+16`, `m+24`) holds exact warp-sum of v[m]!
    return val;
}

template <int M, int NWARP>
__device__ __forceinline__ void hc_store_fused_out(
    const float (&acc)[M], int wid, int lane, bool is_inject, int r_out,
    float *__restrict__ d_down, int R, float *__restrict__ d_inj, int C, float inv_C) {
    __shared__ float smem[M][NWARP];
    if constexpr (M == 8) {
        float ws = warp_sum8_to_lane(acc, lane);
        if (lane < 8) smem[lane][wid] = ws;
    } else {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float ws = quant::d_warp_sum(acc[m]);
            if (lane == 0) smem[m][wid] = ws;
        }
    }
    __syncthreads();
    if (wid == 0 && lane < M) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < NWARP; ++w) s += smem[lane][w];
        if (is_inject) {
            d_inj[size_t(lane) * size_t(C) + size_t(r_out)] = s;
        } else {
            float sc = s * inv_C;
            d_down[size_t(lane) * size_t(R) + size_t(r_out)] = sc / (1.0f + expf(-sc));
        }
    }
}

// Fused HC Down (Q8_0) + scale_silu + HC Inject (Q8_0 or BF16)!
// Grid = (R + C), Block = NWARP * 32 (128 threads = 4 warps).
template <int M, int NWARP, bool INJ_Q8>
__global__ void __launch_bounds__(128) k_hc_down_silu_inject_q8(
    const uint8_t *__restrict__ W_down, size_t down_stride,
    const uint8_t *__restrict__ W_inj,  size_t inj_stride,
    const float *__restrict__ X_f32, const quant::QAct32 *__restrict__ acts, int act_stride,
    float *__restrict__ Y_down, float *__restrict__ Y_inj,
    int R, int C, int K, float inv_C) {
    const int bx = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const bool is_inj = (bx >= R);
    const int r_out = is_inj ? (bx - R) : bx;
    if (is_inj && r_out >= C) return;

    float acc[M] = {};
    if (!is_inj || INJ_Q8) {
        const uint8_t *w_row = is_inj
            ? (W_inj  + size_t(r_out) * inj_stride)
            : (W_down + size_t(r_out) * down_stride);
        const int nb32 = K >> 5;
        for (int j = tid; j < nb32; j += NWARP * 32) {
            const uint8_t *p = w_row + size_t(j) * 34u;
            const float d = quant::d_half_at(p);
            const uintptr_t a = reinterpret_cast<uintptr_t>(p + 2);
            const unsigned u = unsigned(a & 2u);
            const unsigned sh = u << 3;
            const unsigned *ptr = reinterpret_cast<const unsigned *>(a & ~uintptr_t(3));
            unsigned prev = __ldg(ptr);
            int v[M] = {};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                unsigned cur = (i < 7 || u) ? __ldg(ptr + i + 1) : 0u;
                int qw = int(__funnelshift_r(prev, cur, sh));
                prev = cur;
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    v[m] = __dp4a(qw, acts[size_t(m) * act_stride + j].q[i], v[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[m] += d * acts[size_t(m) * act_stride + j].scale * float(v[m]);
            }
        }
    } else {
        // W_inj is BF16 (16-byte aligned uint4 vectorized)
        const uint4 *w_u4 = reinterpret_cast<const uint4 *>(W_inj + size_t(r_out) * inj_stride);
        const int n8 = K >> 3;
        for (int i = tid; i < n8; i += NWARP * 32) {
            uint4 wv = __ldg(w_u4 + i);
            float w0 = __uint_as_float((wv.x & 0xFFFFu) << 16);
            float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
            float w2 = __uint_as_float((wv.y & 0xFFFFu) << 16);
            float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
            float w4 = __uint_as_float((wv.z & 0xFFFFu) << 16);
            float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
            float w6 = __uint_as_float((wv.w & 0xFFFFu) << 16);
            float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
            const int xoff = i << 3;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float *xm = X_f32 + size_t(m) * size_t(K) + xoff;
                float4 x0 = __ldg(reinterpret_cast<const float4 *>(xm));
                float4 x1 = __ldg(reinterpret_cast<const float4 *>(xm + 4));
                float s = acc[m];
                s = fmaf(w0, x0.x, s); s = fmaf(w1, x0.y, s);
                s = fmaf(w2, x0.z, s); s = fmaf(w3, x0.w, s);
                s = fmaf(w4, x1.x, s); s = fmaf(w5, x1.y, s);
                s = fmaf(w6, x1.z, s); s = fmaf(w7, x1.w, s);
                acc[m] = s;
            }
        }
    }
    hc_store_fused_out<M, NWARP>(acc, wid, lane, is_inj, r_out, Y_down, R, Y_inj, C, inv_C);
}

// Fused HC Down (BF16) + scale_silu + HC Inject (BF16)!
template <int M, int NWARP>
__global__ void __launch_bounds__(128) k_hc_down_silu_inject_bf16(
    const uint8_t *__restrict__ W_down, size_t down_stride,
    const uint8_t *__restrict__ W_inj,  size_t inj_stride,
    const float *__restrict__ X_f32,
    float *__restrict__ Y_down, float *__restrict__ Y_inj,
    int R, int C, int K, float inv_C) {
    const int bx = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const bool is_inj = (bx >= R);
    const int r_out = is_inj ? (bx - R) : bx;
    if (is_inj && r_out >= C) return;

    const uint4 *w_u4 = reinterpret_cast<const uint4 *>(
        is_inj ? (W_inj + size_t(r_out) * inj_stride) : (W_down + size_t(r_out) * down_stride));
    const int n8 = K >> 3;
    float acc[M] = {};
    for (int i = tid; i < n8; i += NWARP * 32) {
        uint4 wv = __ldg(w_u4 + i);
        float w0 = __uint_as_float((wv.x & 0xFFFFu) << 16);
        float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
        float w2 = __uint_as_float((wv.y & 0xFFFFu) << 16);
        float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
        float w4 = __uint_as_float((wv.z & 0xFFFFu) << 16);
        float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
        float w6 = __uint_as_float((wv.w & 0xFFFFu) << 16);
        float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
        const int xoff = i << 3;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float *xm = X_f32 + size_t(m) * size_t(K) + xoff;
            float4 x0 = __ldg(reinterpret_cast<const float4 *>(xm));
            float4 x1 = __ldg(reinterpret_cast<const float4 *>(xm + 4));
            float s = acc[m];
            s = fmaf(w0, x0.x, s); s = fmaf(w1, x0.y, s);
            s = fmaf(w2, x0.z, s); s = fmaf(w3, x0.w, s);
            s = fmaf(w4, x1.x, s); s = fmaf(w5, x1.y, s);
            s = fmaf(w6, x1.z, s); s = fmaf(w7, x1.w, s);
            acc[m] = s;
        }
    }
    hc_store_fused_out<M, NWARP>(acc, wid, lane, is_inj, r_out, Y_down, R, Y_inj, C, inv_C);
}

// Host dispatcher: fuses `hc_down + scale_silu + hc_inject` into 1 kernel launch!
// Returns true if handled, false to fall back to separate launches.
// Stage quantized activations once per block and reuse them across two
// projection rows. Keep the 4-warp reduction and element order per row.
template<int M>
__global__ void hc_q8_pair(const uint8_t *down,const uint8_t *inject,
    const quant::QAct32 *acts,int stride,int K,int R,int C,float *out,float *inj,int projected) {
    constexpr int threads=128;
    const int t=threadIdx.x, count=K/32;
    int row=2*blockIdx.x;
    __shared__ __align__(16) quant::QAct32 staged[M][threads];
    float acc[2][M]={};
    for(int start=0;start<count;start+=threads) {
        const int j=start+t;
        if(j<count) {
#pragma unroll
            for(int m=0;m<M;++m) {
                auto *dst=&staged[m][t];
                const auto *src=acts+size_t(m)*stride+j;
#if __CUDA_ARCH__ >= 800
                auto address=static_cast<unsigned>(__cvta_generic_to_shared(dst));
#pragma unroll
                for(int i=0;i<5;++i) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::
                        "r"(address+8*i),"l"(reinterpret_cast<const char*>(src)+8*i) : "memory");
                }
#else
                *dst=*src;
#endif
            }
#if __CUDA_ARCH__ >= 800
            asm volatile("cp.async.commit_group;" ::: "memory");
#endif
            const uint8_t *w[2];
            float scale[2];
#pragma unroll
            for(int i=0;i<2;i++) {
                int r=min(row+i,projected-1);
                w[i]=(r<R?down:inject)+size_t((r<R?r:r-R)*count+j)*34;
                scale[i]=quant::d_half_at(w[i]);
            }
#if __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
#pragma unroll
            for(int i=0;i<2;i++) {
                const uintptr_t a = reinterpret_cast<uintptr_t>(w[i] + 2);
                const unsigned u = unsigned(a & 2u);
                const unsigned sh = u << 3;
                const unsigned *ptr = reinterpret_cast<const unsigned *>(a & ~uintptr_t(3));
                unsigned prev = __ldg(ptr);
                int vals[M]={};
#pragma unroll
                for(int h=0;h<8;++h) {
                    const unsigned cur = (h < 7 || u) ? __ldg(ptr + h + 1) : 0u;
                    const int qw = int(__funnelshift_r(prev, cur, sh));
                    prev = cur;
#pragma unroll
                    for(int m=0;m<M;++m) vals[m]=__dp4a(qw,staged[m][t].q[h],vals[m]);
                }
#pragma unroll
                for(int m=0;m<M;++m) acc[i][m]+=scale[i]*staged[m][t].scale*float(vals[m]);
            }
        }
    }
#pragma unroll
    for(int i=0;i<2;++i) {
        int r=row+i;
        if(r<projected) hc_store_fused_out<M,4>(acc[i],t/32,t%32,r>=R,r>=R?r-R:r,out,R,inj,C,1.f/C);
        __syncthreads();
    }
}

static inline bool launch_hc_down_silu_inject(
    int ty_down, const void *W_down,
    int ty_inj,  const void *W_inj,
    int R, int C, int K, int M,
    const float *X_f32, const quant::QAct32 *acts, int act_stride,
    float *Y_down, float *Y_inj, cudaStream_t st, bool stage_pair=false) {
    if (M < 1 || M > 8 || (K & 31) != 0 || (reinterpret_cast<uintptr_t>(X_f32) & 15u) != 0u) return false;
    const float inv_C = 1.0f / float(C);
    unsigned grid = unsigned(R + C);

    if(stage_pair && ty_down==8 && (ty_inj==8 || (ty_inj==30 && !(reinterpret_cast<uintptr_t>(W_inj)&15u))) && acts && !(reinterpret_cast<uintptr_t>(acts)&7u)) {
        const int projected=ty_inj==8 ? R+C:R;
        switch(M) {
            case 1: hc_q8_pair<1><<<(projected+1)/2,128,0,st>>>(static_cast<const uint8_t *>(W_down),static_cast<const uint8_t *>(W_inj),acts,act_stride,K,R,C,Y_down,Y_inj,projected); if(ty_inj==8) return true; break;
            case 2: hc_q8_pair<2><<<(projected+1)/2,128,0,st>>>(static_cast<const uint8_t *>(W_down),static_cast<const uint8_t *>(W_inj),acts,act_stride,K,R,C,Y_down,Y_inj,projected); if(ty_inj==8) return true; break;
            case 3: hc_q8_pair<3><<<(projected+1)/2,128,0,st>>>(static_cast<const uint8_t *>(W_down),static_cast<const uint8_t *>(W_inj),acts,act_stride,K,R,C,Y_down,Y_inj,projected); if(ty_inj==8) return true; break;
            case 4: hc_q8_pair<4><<<(projected+1)/2,128,0,st>>>(static_cast<const uint8_t *>(W_down),static_cast<const uint8_t *>(W_inj),acts,act_stride,K,R,C,Y_down,Y_inj,projected); if(ty_inj==8) return true; break;
            case 5: hc_q8_pair<5><<<(projected+1)/2,128,0,st>>>(static_cast<const uint8_t *>(W_down),static_cast<const uint8_t *>(W_inj),acts,act_stride,K,R,C,Y_down,Y_inj,projected); if(ty_inj==8) return true; break;
            case 6: hc_q8_pair<6><<<(projected+1)/2,128,0,st>>>(static_cast<const uint8_t *>(W_down),static_cast<const uint8_t *>(W_inj),acts,act_stride,K,R,C,Y_down,Y_inj,projected); if(ty_inj==8) return true; break;
            case 7: hc_q8_pair<7><<<(projected+1)/2,128,0,st>>>(static_cast<const uint8_t *>(W_down),static_cast<const uint8_t *>(W_inj),acts,act_stride,K,R,C,Y_down,Y_inj,projected); if(ty_inj==8) return true; break;
            case 8: hc_q8_pair<8><<<(projected+1)/2,128,0,st>>>(static_cast<const uint8_t *>(W_down),static_cast<const uint8_t *>(W_inj),acts,act_stride,K,R,C,Y_down,Y_inj,projected); if(ty_inj==8) return true; break;
        }
        // Mixed BF16 injection uses the original reduction, starting at row 0.
        R=0; grid=unsigned(C);
    }
    if (ty_down == 8 && (ty_inj == 8 || ty_inj == 30) && acts) {
        const size_t ds = size_t(K / 32) * 34u;
        const size_t is = (ty_inj == 8) ? (size_t(K / 32) * 34u) : (size_t(K) * 2u);
        if (ty_inj == 30 && ((reinterpret_cast<uintptr_t>(W_inj) & 15u) != 0u || (is & 15u) != 0u)) return false;
        const uint8_t *wd = static_cast<const uint8_t *>(W_down);
        const uint8_t *wi = static_cast<const uint8_t *>(W_inj);
#define WIZZA_FHC_Q8(MM) case MM: \
        if (ty_inj == 8) k_hc_down_silu_inject_q8<MM, 4, true><<<grid, 128, 0, st>>>(wd, ds, wi, is, X_f32, acts, act_stride, Y_down, Y_inj, R, C, K, inv_C); \
        else             k_hc_down_silu_inject_q8<MM, 4, false><<<grid, 128, 0, st>>>(wd, ds, wi, is, X_f32, acts, act_stride, Y_down, Y_inj, R, C, K, inv_C); \
        return true;
        switch (M) {
            WIZZA_FHC_Q8(1) WIZZA_FHC_Q8(2) WIZZA_FHC_Q8(3) WIZZA_FHC_Q8(4)
            WIZZA_FHC_Q8(5) WIZZA_FHC_Q8(6) WIZZA_FHC_Q8(7) WIZZA_FHC_Q8(8)
            default: return false;
        }
#undef WIZZA_FHC_Q8
    }
    if (ty_down == 30 && ty_inj == 30) {
        const size_t ds = size_t(K) * 2u;
        if ((reinterpret_cast<uintptr_t>(W_down) & 15u) != 0u ||
            (reinterpret_cast<uintptr_t>(W_inj)  & 15u) != 0u || (ds & 15u) != 0u) return false;
        const uint8_t *wd = static_cast<const uint8_t *>(W_down);
        const uint8_t *wi = static_cast<const uint8_t *>(W_inj);
#define WIZZA_FHC_BF(MM) case MM: \
        k_hc_down_silu_inject_bf16<MM, 4><<<grid, 128, 0, st>>>(wd, ds, wi, ds, X_f32, Y_down, Y_inj, R, C, K, inv_C); \
        return true;
        switch (M) {
            WIZZA_FHC_BF(1) WIZZA_FHC_BF(2) WIZZA_FHC_BF(3) WIZZA_FHC_BF(4)
            WIZZA_FHC_BF(5) WIZZA_FHC_BF(6) WIZZA_FHC_BF(7) WIZZA_FHC_BF(8)
            default: return false;
        }
#undef WIZZA_FHC_BF
    }
    return false;
}

} // namespace core_v3
} // namespace wizza
