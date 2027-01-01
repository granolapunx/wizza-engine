#pragma once
#include "../kernels/wizza_quants.cuh"

// Each warp projects one feature for all four streams. Keep the original
// 8-lane FMA order (BF16) or exact Q8_0 DP4A order and avoid writing and
// rereading the projected gates (`d_hc_up` eliminated!).
namespace wizza::runtime {

template<int M> __global__ void hc_gate_mix(const uint4 *__restrict__ weights,
    const float *__restrict__ x, const float *__restrict__ hn, float *out, int H, int K) {
    int j = blockIdx.x * 4 + threadIdx.x / 32;
    if (j >= H) return;
    int lane = threadIdx.x & 31;
    int stream = lane >> 3;
    int row = j + stream * H;
    float y[M] = {};
    for (int k = lane & 7; k < K / 8; k += 8) {
        uint4 v = __ldg(&weights[size_t(row) * (K / 8) + k]);
        unsigned pair[] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int a = 0; a < 4; a++) {
            float l = __uint_as_float(pair[a] << 16), h = __uint_as_float(pair[a] & 0xffff0000);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                int i = m * K + k * 8 + a * 2;
                y[m] = fmaf(l, x[i], y[m]); y[m] = fmaf(h, x[i + 1], y[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float sum = y[m];
        #pragma unroll
        for (int mask = 4; mask; mask >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, mask);
        float gate = 1.f / (1.f + expf(-sum));
        float f = hn[size_t(m) * H * 4 + row], v = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            v = fmaf(__shfl_sync(0xffffffff, gate, 8 * c), __shfl_sync(0xffffffff, f, 8 * c), v);
        if (!lane) out[size_t(m) * H + j] = v * .25f;
    }
}

// Fused Q8_0 DP4A Hyper-Connection up-projection + sigmoid gate + 4-stream read-mix!
// Matches `WIZZA_HC_Q8=1`: reads 2x fewer bytes than BF16 AND skips intermediate `d_hc_up` write/read!
template<int M> __global__ void hc_gate_mix_q8(const uint8_t *__restrict__ weights,
    const quant::QAct32 *__restrict__ acts, int act_stride,
    const float *__restrict__ hn, float *out, int H, int nb32) {
    const int j = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (j >= H) return;
    const int lane = threadIdx.x & 31;
    const int stream = lane >> 3;
    const int lane8 = lane & 7;
    const int row = j + stream * H;
    const uint8_t *w_row = weights + size_t(row) * size_t(nb32) * 34u;
    float y[M] = {};
    for (int b = lane8; b < nb32; b += 8) {
        const uint8_t *p = w_row + size_t(b) * 34u;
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
                v[m] = __dp4a(qw, acts[size_t(m) * act_stride + b].q[i], v[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            y[m] += d * __ldg(&acts[size_t(m) * act_stride + b].scale) * float(v[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float sum = y[m];
        #pragma unroll
        for (int mask = 4; mask; mask >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, mask);
        float gate = 1.f / (1.f + expf(-sum));
        float f = hn[size_t(m) * H * 4 + row], v = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            v = fmaf(__shfl_sync(0xffffffff, gate, 8 * c), __shfl_sync(0xffffffff, f, 8 * c), v);
        if (!lane) out[size_t(m) * H + j] = v * .25f;
    }
}

inline bool hc_mix(int m, const void *w, const float *x, const float *hn, float *out, int H, int K, cudaStream_t st) {
    if (K % 64 || K > 384 || H < 128 || size_t(w) % 16) return false;
#define WIZZA_GATE_MIX(M) case M: hc_gate_mix<M><<<(H + 3) / 4, 128, 0, st>>>((const uint4 *)w, x, hn, out, H, K); return true;
    switch (m) {
        WIZZA_GATE_MIX(1) WIZZA_GATE_MIX(2) WIZZA_GATE_MIX(3) WIZZA_GATE_MIX(4)
        WIZZA_GATE_MIX(5) WIZZA_GATE_MIX(6) WIZZA_GATE_MIX(7) WIZZA_GATE_MIX(8)
        default: return false;
    }
#undef WIZZA_GATE_MIX
}

inline bool hc_mix_q8(int m, const void *w, const quant::QAct32 *acts, int act_stride,
                      const float *hn, float *out, int H, int K, cudaStream_t st) {
    if (!acts || (K & 31) || K > 512 || H < 128) return false;
    const int nb32 = K >> 5;
#define WIZZA_GATE_MIX_Q8(M) case M: hc_gate_mix_q8<M><<<(H + 3) / 4, 128, 0, st>>>((const uint8_t *)w, acts, act_stride, hn, out, H, nb32); return true;
    switch (m) {
        WIZZA_GATE_MIX_Q8(1) WIZZA_GATE_MIX_Q8(2) WIZZA_GATE_MIX_Q8(3) WIZZA_GATE_MIX_Q8(4)
        WIZZA_GATE_MIX_Q8(5) WIZZA_GATE_MIX_Q8(6) WIZZA_GATE_MIX_Q8(7) WIZZA_GATE_MIX_Q8(8)
        default: return false;
    }
#undef WIZZA_GATE_MIX_Q8
}

} // namespace wizza::runtime
