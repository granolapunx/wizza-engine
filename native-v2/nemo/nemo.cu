// Single-sequence NemoChonk Nano target, independent of the GGML runtime.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
#include <cuda_runtime.h>
#include <atomic>
#include <thread>
#include <condition_variable>
#include <mutex>
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#endif
#include <cstring>
#include <cuda_fp16.h>
#include <cstdint>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <stdexcept>
#include <system_error>
#include <algorithm>
#include "../runtime/src/hardware/device_probe.cuh"
namespace nemo {
using namespace std;
using byte_t = unsigned char;
constexpr int P = 65536, STATE = 24 * 64 * 128, HIST = 3 * 16896;
constexpr int E = 3072, K = 10, F = 4096, D = 768, V = 262144, C = 16896;
#define CU(call)                                                                                             \
    do {                                                                                                     \
        cudaError_t e_ = (call);                                                                             \
        if (e_ != cudaSuccess)                                                                               \
            throw runtime_error(string(#call) + ": " + cudaGetErrorString(e_));                              \
    } while (0)
// One grid over verification rows. Keep the order of the routed experts.
__global__ void nano_reduce(const float *parts,const float *weights,float *out) {
    static_assert(D % 256 == 0);
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    parts+=blockIdx.y*P;
    weights+=blockIdx.y*K;
    float s=0;
#pragma unroll
    for(int e=0;e<K;e++) s=fmaf(parts[e*D+i],weights[e],s);
    out[blockIdx.y*P+i]=s;
}
__device__ float sum(float a) {
#pragma unroll
    for (int i = 16; i; i /= 2)
        a += __shfl_xor_sync(0xffffffff, a, i);
    return a;
}
__device__ float mx(float a) {
#pragma unroll
    for (int i = 16; i; i /= 2)
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, i));
    return a;
}
__device__ float sig(float a) { return 1.f / (1.f + expf(-a)); }
__device__ float silu(float a) { return a * sig(a); }
struct W {
    const byte_t *p;
    int type, n, m, bytes;
    const int *map=nullptr;
    bool tiled=false;
    bool file_backed=false;
    __device__ int row(int r) const { return map && r>=32768 ? map[r-32768] : r; }
};
#include "nano_formats.cuh"
__device__ int width(int type) {
    switch (type) {
    case 0:
    case 1:
    case 30:
    case 43:
        return 1;
    case 2:
    case 3:
    case 6:
    case 7:
    case 8:
    case 20:
    case 39:
        return 32;
    case 40:
    case 42:
        return 64;
    case 41:
    case 143:
        return 128;
    default:
        return 256;
    }
}
__global__ void generic(W w, const float *x, float *y, int stride, const byte_t **slots) {
    x += blockIdx.z * P; y += blockIdx.z * (w.m == V ? V : P);
    if (slots) slots += blockIdx.z * 2 * K;
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32, e = blockIdx.y;
    if (r >= w.m)
        return;
    int n = width(w.type), blocks = w.n / n, bytes = w.bytes / blocks;
    const byte_t *row = (slots ? slots[e] : w.p) + size_t(w.row(r)) * w.bytes;
    float partial = 0, vec[256];
    for (int j = lane; j < blocks; j += 32) {
        decode_block(w.type, row + j * bytes, vec, n);
        for (int i = 0; i < n; i++)
            partial += x[e * stride + n * j + i] * vec[i];
    }
    partial = sum(partial);
    if (!lane)
        y[e * w.m + r] = partial;
}
#include "mx.cuh"
// UD-Q3_K_XL uses MXFP4 experts, Q6_K projections and a Q5_K LM head.
// Keep the generic block/lane reduction order, but consume each group in
// registers instead of dispatching a 256-float temporary for every block.
template<int Q,bool packed=true>
__global__ void mixed_linear(W w, const float *x, float *y, int stride, const byte_t **slots) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (r >= w.m) return;
    const int lane=threadIdx.x%32, e=blockIdx.y;
    x += blockIdx.z*P + e*stride;
    y += blockIdx.z*(w.m==V ? V : P);
    const byte_t *base=slots ? slots[blockIdx.z*2*K+e] : w.p;
    if constexpr(Q==39) if(!base) { if(!lane) y[e*w.m+r]=0; return; }
    const byte_t *row=base + size_t(w.row(r))*w.bytes;
    float s=0.f;
    constexpr int N=Q==39 ? 32 : 256;
    for(int j=lane;j<w.n/N;j+=32) {
        const float *a=x+j*N;
        if constexpr(Q==39) {
            if(packed && (w.bytes&3)==0) {
                s=mx_block_dot(reinterpret_cast<const unsigned*>(row),j,a,s);
                continue;
            }
            const auto &b=((const block_mxfp4 *)row)[j];
            const float d=e8m0_to_fp32_half(b.e);
#pragma unroll
            for(int h=0;h<32;h++) {
                // Inline the 8 MXFP4 magnitudes without divergent constant loads.
                unsigned q=b.qs[h%16]>>(4*(h/16));
                int mag=int((0xc8643210u>>((q&7)*4))&15);
                s+=a[h]*(d*((q&8) ? -mag : mag));
            }
        } else if constexpr(Q==18 || Q==21) {
            // Expand IQ3 in 32-value groups. Preserve generic's lane assignment,
            // scale rounding and FMA sequence, without the local float[256].
            const byte_t *p=row+j*(Q==18 ? 98 : sizeof(block_iq3_s));
            const float d=fp16_to_fp32(((const uint16_t*)p)[0]);
#pragma unroll 1
            for(int g=0;g<8;g++) {
                const auto *qs=p+2+8*g;
                unsigned aux=0;
                float scale;
                if constexpr(Q==18) {
                    memcpy(&aux,p+66+4*g,sizeof(aux));
                    scale=d*(0.5f+(aux>>28))*0.5f;
                } else {
                    const auto &b=*(const block_iq3_s*)p;
                    aux=b.qh[g];
                    scale=d*(1+2*((b.scales[g/2]>>(4*(g%2)))&15));
                }
#pragma unroll
                for(int l=0;l<4;l++) {
                    unsigned signs;
                    if constexpr(Q==18) signs=sign_byte((aux>>(7*l))&127);
                    else signs=((const block_iq3_s*)p)->signs[g*4+l];
#pragma unroll
                    for(int u=0;u<2;u++) {
                        int k=2*l+u;
                        unsigned v;
                        if constexpr(Q==18) v=iq3xxs_grid[qs[k]];
                        else v=iq3s_grid[qs[k]|(((aux>>k)&1)<<8)];
#pragma unroll
                        for(int h=0;h<4;h++) {
                            const float w=scale*((v>>(8*h))&255);
                            s+=a[g*32+k*4+h]*((signs>>(4*u+h))&1 ? -w : w);
                        }
                    }
                }
            }
        } else if constexpr(Q==29) {
            const byte_t *p = row + j * 56;
            unsigned bits = ((p[49] >> 4)) | ((p[51] >> 4) << 4) | ((p[53] >> 4) << 8) | ((p[55] >> 4) << 12);
            const float d = fp16_to_fp32(uint16_t(bits));
#pragma unroll 1
            for (int u = 0; u < 16; u++) {
                int sub = (nano16(p + 48 + 2 * (u >> 2)) >> (3 * (u & 3))) & 7;
                float scale = d * float(1 + 2 * sub);
#pragma unroll
                for (int o = 0; o < 2; o++) {
                    int m = nibble(p[32 + u], o);
                    unsigned code = p[2 * u + o] | ((m & 7) << 8);
                    float delta = (m & 8) ? -0.125f : 0.125f;
                    uint64_t grid = iq1s_grid[code];
#pragma unroll
                    for (int h = 0; h < 8; h++) {
                        int coeff = int8_t(grid >> (8 * h));
                        s += a[u * 16 + o * 8 + h] * (scale * (coeff + delta));
                    }
                }
            }
        } else if constexpr(Q==14) {
            const auto &b=((const block_q6_K *)row)[j];
            const float d=fp16_to_fp32(b.d);
#pragma unroll 1
            for(int g=0;g<8;g++) {
                const int t=g%4;
                const uint8_t *lo=b.ql+64*(g/4)+32*(t%2), *hi=b.qh+32*(g/4);
#pragma unroll
                for(int k=0;k<32;k++) {
                    const int q=((lo[k]>>(4*(t/2)))&15) | (((hi[k]>>(2*t))&3)<<4);
                    s+=a[g*32+k]*(d*b.scales[2*g+k/16]*(q-32));
                }
            }
        } else {
            const auto &b=((const block_q5_K *)row)[j];
#pragma unroll 1
            for(int g=0;g<8;g++) {
                uint8_t sc,m;
                get_scale_min_k4(g,b.scales,&sc,&m);
                const float d=fp16_to_fp32(b.data.d)*sc, off=fp16_to_fp32(b.data.dmin)*m;
#pragma unroll
                for(int k=0;k<32;k++) {
                    int q=((b.qs[(g/2)*32+k]>>(4*(g%2)))&15) | (((b.qh[k]>>g)&1)<<4);
                    s+=a[g*32+k]*(d*q-off);
                }
            }
        }
    }
    s=sum(s);
    if(!lane) y[e*w.m+r]=s;
}
// K-quant striping and kernels live in verify_k.cuh (transpose_k + striped_k).

#include "quant_kernels.cuh"
#include "verify_k.cuh"
__global__ void embed_any(W w, const int *id, float *out, int lanes) {
    id += blockIdx.z + blockIdx.y; out += blockIdx.z * 3 * E + blockIdx.y * P;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w.n)
        return;
    int n = width(w.type), blk = i / n, off = i % n;
    float v = coefficient(w.type, w.p + size_t(*id) * w.bytes + blk * (w.bytes / (w.n / n)), off, n);
    for (int l = 0; l < lanes; l++)
        out[i * lanes + l] = v;
}
// Reuse each dense Q8 weight across token rows without changing the
// accumulation order or quantizing a second time.
template<int N>
__global__ void q8_tile(W w, const Act *a, float *y) {
    int r=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if (r>=w.m) return;
    auto row=w.p + size_t(w.row(r))*w.bytes;
    float acc[N]={};
    for (int j=lane; j<w.n/32; j+=32) {
#pragma unroll
        for (int t=0; t<N; ++t) acc[t]+=dot32<8>(row,j,a[t*2048+j]);
    }
#pragma unroll
    for (int t=0; t<N; ++t) {
        float v=sum(acc[t]);
        if (!lane) y[t*(w.m==V?V:P)+r]=v;
    }
}
// Keep each group of 32 original Q8_0 blocks in exactly 1088 bytes.
// Store scales and DP4A words in separate warp-contiguous stripes.
__global__ void stripe_q8(byte_t *data) {
    __shared__ unsigned short raw[32*17];
    auto group=data+size_t(blockIdx.x)*1088;
    int t=threadIdx.x;
    for(int i=t;i<544;i+=256) raw[i]=reinterpret_cast<unsigned short*>(group)[i];
    __syncthreads();
    if(t<32) reinterpret_cast<unsigned short*>(group)[t]=raw[t*17];
    int j=(t%32)*17+1+(t/32)*2;
    reinterpret_cast<unsigned*>(group+64)[t]=raw[j]|(unsigned(raw[j+1])<<16);
}

template<int N>
__global__ void striped_q8(W w,const Act *a,float *y) {
    int r=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    if(r>=w.m) return;
    const auto row=w.p+size_t(w.row(r))*w.bytes;
    float acc[N]={};
    for(int j=lane;j<w.n/32;j+=32) {
        auto group=row+size_t(j/32)*1088;
        float d=float(reinterpret_cast<const half*>(group)[lane]);
        int v[N]={};
#pragma unroll
        for(int i=0;i<8;i++) {
            int z=reinterpret_cast<const int*>(group+64)[i*32+lane];
#pragma unroll
            for(int t=0;t<N;t++)
                v[t]=__dp4a(z,a[t*2048+j].q[i],v[t]);
        }
#pragma unroll
        for(int t=0;t<N;t++) acc[t]+=d*a[t*2048+j].scale*v[t];
    }
#pragma unroll
    for(int t=0;t<N;t++) {
        float z=sum(acc[t]);
        if(!lane)y[t*(w.m==V?V:P)+r]=z;
    }
}

template <int Q,int Groups=0>
__global__ void linear(W w, const float *x, const Act *a, float *y, int stride, const byte_t **slots) {
    x += blockIdx.z * P; a += blockIdx.z * 2048; y += blockIdx.z * (w.m == V ? V : P);
    if (slots) slots += blockIdx.z * 2 * K;
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32, e = blockIdx.y;
    if (r >= w.m)
        return;
    const byte_t *base = slots ? slots[e] : w.p;
    if (!base) {
        if (lane == 0) y[e * w.m + r] = 0.f;
        return;
    }
    const byte_t *row = base + size_t(w.row(r)) * w.bytes;
    float s = 0;
    if constexpr (Q == 0 || Q == 1 || Q == 30 || Q == 43) {
        for (int i = lane; i < w.n; i += 32) {
            float v = Q == 0    ? ((const float *)row)[i]
                      : Q == 1  ? float(((const half *)row)[i])
                      : Q == 30 ? __uint_as_float(unsigned(((const uint16_t *)row)[i]) << 16)
                                : fast_fp8(row[i]);
            s += v * x[e * stride + i];
        }
    } else {
        float acc[1] = {0.f};
        for (int j = lane; j < (Groups ? Groups : w.n / 32); j += 32) {
            const Act *ptrs[1] = {a + e * (stride / 32) + j};
            dot32_m<Q, 1>(row, j, ptrs, acc);
        }
        s = acc[0];
    }
    s = sum(s);
    if (lane == 0)
        y[e * w.m + r] = s;
}
__global__ void embed(W w, int *in, float *state) {
    in += blockIdx.z; state += blockIdx.z * 3 * E;
    int i = blockIdx.x * 256 + threadIdx.x;
    auto &b = ((const block_q8_0 *)(w.p + size_t(*in) * w.bytes))[i / 32];
    float v = float(b.d) * b.qs[i & 31];
    state[3 * i] = state[3 * i + 1] = state[3 * i + 2] = v;
}
__device__ float blocksum(float a) {
    __shared__ float tmp[32];
    int i = threadIdx.x;
    a = sum(a);
    if (i % 32 == 0)
        tmp[i / 32] = a;
    __syncthreads();
    float v = sum(i % 32 < blockDim.x / 32 ? tmp[i % 32] : 0.f);
    __syncthreads();
    return v;
}
__global__ void norm(const float *x, const float *read, const float *weight, float *out, int n, float eps,
                     const float *bias = nullptr, int pitch = P, Act *qout = nullptr) {
    x += blockIdx.z * (read ? 3 * E : P); out += blockIdx.z * pitch;
    if (qout) qout += blockIdx.z * 2048;
    int j = threadIdx.x;
    float v = 0, m = 0;
    if (bias) {
        for (int i = j; i < n; i += blockDim.x)
            m += x[i];
        m = blocksum(m) / n;
    }
    if ((n & 31) == 0 && n <= blockDim.x * 12) {
        int nw = blockDim.x >> 5, w = j >> 5, l = j & 31, ng = n >> 5;
        float vals[12];
        int c = 0;
        for (int g = w; g < ng; g += nw) {
            int i = (g << 5) + l;
            float t = read ? fmaf(read[0], x[3 * i], fmaf(read[1], x[3 * i + 1], read[2] * x[3 * i + 2]))
                           : x[i] - m;
            vals[c++] = t;
            v += t * t;
        }
        float f = rsqrtf(blocksum(v) / n + eps);
        c = 0;
        for (int g = w; g < ng; g += nw) {
            int i = (g << 5) + l;
            float y = vals[c++] * f * weight[i] + (bias ? bias[i] : 0.f);
            out[i] = y;
            if (qout) quant_warp_write(y, qout + g, l);
        }
    } else {
        for (int i = j; i < n; i += blockDim.x) {
            float t = read ? fmaf(read[0], x[3 * i], fmaf(read[1], x[3 * i + 1], read[2] * x[3 * i + 2]))
                           : x[i] - m;
            out[i] = t;
            v += t * t;
        }
        float f = rsqrtf(blocksum(v) / n + eps);
        for (int i = j; i < n; i += blockDim.x)
            out[i] = out[i] * f * weight[i] + (bias ? bias[i] : 0.f);
    }
}
template<class T>
__global__ void merge(float *s, const T *mix, const float *w, const float *x, const float *z) {
    s += blockIdx.z * 3 * E; x += blockIdx.z * P; if(z) z += blockIdx.z * P;
    int i = blockIdx.x * 256 + threadIdx.x;
    float u = x[i] + (z ? z[i] : 0.f), a = float(__float2half(s[i * 3])),
          b = float(__float2half(s[i * 3 + 1])), c = float(__float2half(s[i * 3 + 2]));
#pragma unroll
    for (int l = 0; l < 3; l++) {
        float h = a * float(mix[3 * l]) + b * float(mix[3 * l + 1]) + c * float(mix[3 * l + 2]);
        s[3 * i + l] = __fadd_rn(float(__float2half(h)), __fmul_rn(w[l], u));
    }
}
__global__ void act(float *x) {
    x += blockIdx.z * P;
    int i = blockIdx.x * 256 + threadIdx.x;
    float y = fmaxf(0.f, 16.f * tanhf(x[i] / 16.f));
    x[i] = y * y;
}
__global__ void act_quant(const float *x, Act *qout) {
    x += blockIdx.z * P;
    qout += blockIdx.z * 2048;
    int i = blockIdx.x * 256 + threadIdx.x;
    float y = fmaxf(0.f, 16.f * tanhf(x[i] / 16.f));
    y = y * y;
    quant_warp_write(y, qout + (i >> 5), i & 31);
}
__global__ void reduce_norm_quant(const float *parts, const float *weights, const float *rw,
                                  float *out, Act *qout) {
    static_assert(D == 768);
    parts += blockIdx.z * P;
    weights += blockIdx.z * K;
    out += blockIdx.z * P;
    if (qout) qout += blockIdx.z * 2048;
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float vals[3], v = 0.f;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        int g = w + c * 8;
        int i = (g << 5) + lane;
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < K; ++e) s = fmaf(parts[e * D + i], weights[e], s);
        vals[c] = s;
        v += s * s;
    }
    float f = rsqrtf(blocksum(v) / D + 1e-5f);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        int g = w + c * 8;
        int i = (g << 5) + lane;
        float y = vals[c] * f * rw[i];
        out[i] = y;
        if (qout) quant_warp_write(y, qout + g, lane);
    }
}
__global__ void conv_l2(float *x, float *hist, const float *w, float *next) {
    int i = blockIdx.x * 128 + threadIdx.x;
    hist += 3 * i;
    w += 4 * i;
    float xi = x[i];
    float y = silu(w[0] * hist[0] + w[1] * hist[1] + w[2] * hist[2] + w[3] * xi);
    next += 3 * i;
    next[0] = hist[1];
    next[1] = hist[2];
    next[2] = xi;
    if (blockIdx.x < 96)
        y *= rsqrtf(blocksum(y * y) + 1e-6f);
    x[i] = y;
}
template <int M>
__global__ void conv_l2_batch(float *x, float *hist, const float *w, float *branch, bool verify) {
    int i = blockIdx.x * 128 + threadIdx.x;
    float h0 = hist[3 * i], h1 = hist[3 * i + 1], h2 = hist[3 * i + 2];
    float w0 = w[4 * i], w1 = w[4 * i + 1], w2 = w[4 * i + 2], w3 = w[4 * i + 3];
    constexpr int span = HIST + STATE;
#pragma unroll
    for (int t = 0; t < M; ++t) {
        float xi = x[t * P + i];
        float y = silu(w0 * h0 + w1 * h1 + w2 * h2 + w3 * xi);
        h0 = h1; h1 = h2; h2 = xi;
        if (verify) {
            float *dst = branch + t * span + 3 * i;
            dst[0] = h0; dst[1] = h1; dst[2] = h2;
        }
        if (blockIdx.x < 96)
            y *= rsqrtf(blocksum(y * y) + 1e-6f);
        x[t * P + i] = y;
    }
    if (!verify) {
        hist[3 * i] = h0; hist[3 * i + 1] = h1; hist[3 * i + 2] = h2;
    }
}
static constexpr int SAMPLE_CAP = 512;
__global__ void filter_minp(const float *logits_base, const int *answer,
                            float inv_temp, float log_minp, int need_sum,
                            int *counts, float *sums, int *out_ids, float *out_vals) {
    int r = blockIdx.y;
    const float *row = logits_base + size_t(r) * V;
    const int *ans = answer + r * 1025;
    float m = row[ans[ans[1024]]];
    float thresh = m + (log_minp / inv_temp) - 1e-4f;
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    int base_id = idx4 * 4;
    float4 v4 = reinterpret_cast<const float4 *>(row)[idx4];
    float vs[4] = {v4.x, v4.y, v4.z, v4.w};
    int lane = threadIdx.x & 31;
    if (need_sum) {
        float ls = expf((vs[0] - m) * inv_temp) + expf((vs[1] - m) * inv_temp) +
                   expf((vs[2] - m) * inv_temp) + expf((vs[3] - m) * inv_temp);
        ls = sum(ls);
        if (lane == 0) atomicAdd(&sums[r], ls);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        bool hit = (vs[k] >= thresh);
        unsigned mask = __ballot_sync(0xffffffff, hit);
        if (mask) {
            int wcnt = __popc(mask);
            int wbase = 0;
            if (lane == 0) wbase = atomicAdd(&counts[r], wcnt);
            wbase = __shfl_sync(0xffffffff, wbase, 0);
            if (hit) {
                int pos = wbase + __popc(mask & ((1u << lane) - 1u));
                if (pos < SAMPLE_CAP) {
                    out_ids[r * SAMPLE_CAP + pos] = base_id + k;
                    out_vals[r * SAMPLE_CAP + pos] = vs[k];
                }
            }
        }
    }
}
__global__ void conv(float *x, float *hist, const float *w, float *next) {
    int i = blockIdx.x * 256 + threadIdx.x;
    hist += 3 * i;
    w += 4 * i;
    float y = w[0] * hist[0] + w[1] * hist[1] + w[2] * hist[2] + w[3] * x[i];
    next += 3 * i;
    next[0] = hist[1];
    next[1] = hist[2];
    next[2] = x[i];
    x[i] = silu(y);
}
template <int M>
__global__ void conv_batch(float *x, float *hist, const float *w, float *branch, bool verify) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float h0 = hist[3 * i], h1 = hist[3 * i + 1], h2 = hist[3 * i + 2];
    float w0 = w[4 * i], w1 = w[4 * i + 1], w2 = w[4 * i + 2], w3 = w[4 * i + 3];
    constexpr int span = HIST + STATE;
#pragma unroll
    for (int t = 0; t < M; ++t) {
        float xi = x[t * P + i];
        float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xi;
        h0 = h1; h1 = h2; h2 = xi;
        x[t * P + i] = silu(y);
        if (verify) {
            float *dst = branch + t * span + 3 * i;
            dst[0] = h0; dst[1] = h1; dst[2] = h2;
        }
    }
    if (!verify) {
        hist[3 * i] = h0; hist[3 * i + 1] = h1; hist[3 * i + 2] = h2;
    }
}
__global__ void l2(float *x) {
    x += blockIdx.z * P;
    int i = blockIdx.x * 128 + threadIdx.x;
    float a = x[i];
    x[i] = a * rsqrtf(blocksum(a * a) + 1e-6f);
}
__global__ void gdp(float *state, const float *x, const float *alpha, const float *beta, const float *A,
                    const float *dt, float *out, float *next) {
    int h = blockIdx.y, i = blockIdx.x * 8 + threadIdx.x / 32, l = threadIdx.x % 32;
    float b = alpha[h] + dt[h], g = expf(A[h] * (b > 20.f ? b : log1pf(expf(b))));
    state += (64 * h + i) * 128;
    next += (64 * h + i) * 128;
    float s[4];
#pragma unroll
    for (int r = 0; r < 4; r++)
        s[r] = state[l + 32 * r] * g;
#pragma unroll
    for (int t = 0; t < 3; t++) {
        const float *k = x + 3072 + (24 * t + h) * 128;
        float dot = 0;
#pragma unroll
        for (int r = 0; r < 4; r++)
            dot += k[l + 32 * r] * s[r];
        float dv = (x[12288 + (24 * t + h) * 64 + i] - sum(dot)) * sig(beta[t * 24 + h]);
#pragma unroll
        for (int r = 0; r < 4; r++)
            s[r] += dv * k[l + 32 * r];
    }
    float v = 0;
#pragma unroll
    for (int r = 0; r < 4; r++) {
        v += x[h * 128 + l + 32 * r] * s[r];
        next[l + 32 * r] = s[r];
    }
    v = sum(v);
    if (!l)
        out[h * 64 + i] = v * 0.08838834764831845f;
}
template <int M>
__global__ void gdp_batch(float *state, const float *x, const float *alpha, const float *beta, const float *A,
                          const float *dt, float *out, float *branch, bool verify) {
    int h = blockIdx.y, i = blockIdx.x * 8 + threadIdx.x / 32, l = threadIdx.x % 32;
    float a_h = A[h], dt_h = dt[h];
    float *st_ptr = state + (64 * h + i) * 128;
    float s[4];
#pragma unroll
    for (int r = 0; r < 4; r++) s[r] = st_ptr[l + 32 * r];
    constexpr int span = HIST + STATE;
    for (int tok = 0; tok < M; ++tok) {
        float b = alpha[tok * P + h] + dt_h;
        float g = expf(a_h * (b > 20.f ? b : log1pf(expf(b))));
#pragma unroll
        for (int r = 0; r < 4; r++) s[r] *= g;
        const float *xt = x + tok * P;
        const float *bt = beta + tok * P;
#pragma unroll
        for (int t = 0; t < 3; t++) {
            const float *k = xt + 3072 + (24 * t + h) * 128;
            float dot = 0;
#pragma unroll
            for (int r = 0; r < 4; r++) dot += k[l + 32 * r] * s[r];
            float dv = (xt[12288 + (24 * t + h) * 64 + i] - sum(dot)) * sig(bt[t * 24 + h]);
#pragma unroll
            for (int r = 0; r < 4; r++) s[r] += dv * k[l + 32 * r];
        }
        float v = 0;
#pragma unroll
        for (int r = 0; r < 4; r++) v += xt[h * 128 + l + 32 * r] * s[r];
        if (verify) {
            float *dst = branch + tok * span + HIST + (64 * h + i) * 128;
#pragma unroll
            for (int r = 0; r < 4; r++) dst[l + 32 * r] = s[r];
        }
        v = sum(v);
        if (!l) out[tok * P + h * 64 + i] = v * 0.08838834764831845f;
    }
    if (!verify) {
#pragma unroll
        for (int r = 0; r < 4; r++) st_ptr[l + 32 * r] = s[r];
    }
}
__global__ void gated(float *x, const float *gate, const float *w) {
    x += blockIdx.z * P; gate += blockIdx.z * P;
    int i = blockIdx.x * 64 + threadIdx.x;
    float t = x[i] * silu(gate[i]);
    float f = rsqrtf(blocksum(t * t) / 64 + 1e-5f);
    x[i] = t * f * w[i];
}

__device__ int maxloc(float v, int id) {
    float m = mx(v);
    int t = v == m ? id : INT_MAX;
    for (int i = 16; i; i /= 2)
        t = min(t, __shfl_xor_sync(0xffffffff, t, i));
    return t;
}
__global__ void top(const float *x, int *ids, float *vals, int n) {
    x += blockIdx.z * (vals ? V : P); ids += blockIdx.z * 1025; if(vals) vals += blockIdx.z * P;
    __shared__ float a[32];
    __shared__ int b[32];
    int j = threadIdx.x, t = blockIdx.x * blockDim.x + j;
    float v = t < n ? x[t] : -INFINITY;
    int p = maxloc(v, t);
    v = mx(v);
    if (j % 32 == 0) {
        a[j >> 5] = v;
        b[j >> 5] = p;
    }
    __syncthreads();
    if (j < 32) {
        float u = j < blockDim.x / 32 ? a[j] : -INFINITY;
        int z = maxloc(u, j < blockDim.x / 32 ? b[j] : INT_MAX);
        float m = mx(u);
        if (!j) {
            ids[blockIdx.x] = z;
            if (vals)
                vals[blockIdx.x] = m;
        }
    }
}
__global__ void route(float *logit, const float *bias, int *ids, float *weights) {
    logit += blockIdx.z * P; ids += blockIdx.z * K; weights += blockIdx.z * K;
    int l = threadIdx.x;
    float v[16], s[16], den = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) {
        v[i] = sig(logit[32 * i + l]);
        s[i] = v[i] + bias[32 * i + l];
    }
    for (int k = 0; k < 10; k++) {
        int j = 0;
#pragma unroll
        for (int i = 1; i < 16; i++)
            if (s[i] > s[j])
                j = i;
        int id = maxloc(s[j], 32 * j + l);
        float w = __shfl_sync(0xffffffff, v[j], id % 32);
        den += w;
        if (l == id % 32)
            s[j] = -INFINITY;
        if (!l) {
            ids[k] = id;
            weights[k] = w;
        }
    }
    __syncwarp();
    if (l < 10)
        weights[l] = weights[l] / fmaxf(den, 6.103515625e-5f) * 3.16f;
}
// Routing is exact. Cache scores affect eviction only, never expert selection.
// A temporary slot belongs to one device KV allocation. "until" is
// the first token whose KV bytes would overlap the slot.
struct Spare { byte_t *ptr; int until; };
struct Bank {
    int *keys, *age;
    byte_t *pool;
    int count;
    const Spare *spare=nullptr;
    int fixed=0;
    int *usage=nullptr;
    // Per-expert reuse deadlines survive eviction within one request.
    // Device-only metadata, independent of token order and router weights.
    int *reuse=nullptr;
};
__global__ void select_slots(Bank b, int *ids, int *dest, int *miss, int *step, int *stats) {
    __shared__ int age[512], hit[10];
    int t = threadIdx.x;
    if (t < 10)
        hit[t] = -1;
    __syncthreads();
    for (int j = t; j < b.count; j += 128) {
        int key = b.keys[j], a = b.age[j];
#pragma unroll
        for (int k = 0; k < K; k++)
            if (ids[k] == key) {
                hit[k] = j;
                a = *step + 1;
            }
        age[j] = a;
    }
    __syncthreads();
    // One writer per ordered launch on the transfer stream. Include cache reuse
    // within a batch and speculative work even when its suffix is rejected.
    if (!t) {
        int hits = 0;
        for (int k = 0; k < K; k++) hits += hit[k] >= 0;
        if(b.usage) {b.usage[0]+=K-hits; b.usage[1]+=K;}
        stats[0] += hits;
        stats[1] += K;
    }
    if (t < 32) {
        for (int k = 0; k < K; k++) {
            int slot = hit[k];
            if (slot < 0) {
                int val = INT_MAX;
                for (int j = t; j < b.count; j += 32)
                    val = min(val, age[j] * 512 + j);
                for (int x = 16; x; x >>= 1)
                    val = min(val, __shfl_xor_sync(0xffffffff, val, x));
                slot = val % 512;
                if (!t) {
                    age[slot] = *step + 1;
                    b.keys[slot] = ids[k];
                }
                __syncwarp();
            }
            if (!t) {
                dest[k] = slot;
                miss[k] = (hit[k] < 0);
                b.age[slot] = *step + 1;
            }
        }
    }
}
// Protect the whole batch before assigning misses. Repeated IDs in the
// batch share one transfer. Rank victims concurrently for small banks.
template<int N>
__global__ void select_batch(Bank b,const int *ids,int *dest,int *miss,
                             const int *epoch,int *stats,int n,const int *step=nullptr,bool cpu=false,int cpu_cap=1) {
    static_assert((N==128 || N==512) && K==10, "cache rank and ballot layout");
    __shared__ int first[512], slot[512], pending[8*K], wanted, bypassed;
    __shared__ unsigned scores[N], bypass;
    if(!threadIdx.x) { bypass=~0u; bypassed=0; }
    int t=threadIdx.x;
    int now=*epoch;
    for(int j=t;j<512;j+=N) {first[j]=INT_MAX;slot[j]=-1;}
    __shared__ int counts[3];
    __syncthreads();
    int id=t<n ? ids[t] : 0;
    if(t<n) atomicMin(first+id,t);
    __syncthreads();
    unsigned score=~0u;
    if(t<b.count && b.spare && t>=b.fixed && *step+n/K>b.spare[t-b.fixed].until) {
        // Invalidate even if this speculative suffix is later discarded.
        // The next batch may be shorter and expose the same storage again.
        b.keys[t]=-1;
        b.age[t]=0;
    } else if(t<b.count) {
        int key=b.keys[t];
        int last=b.age[t];
        if(key>=0 && first[key]!=INT_MAX) {
            slot[key]=t;
            // Reward a recent hit for roughly half a bank turnover,
            // capped at two turnovers so that stale experts still age out.
            int bonus=b.reuse ? min(b.count/8,max(0,b.reuse[key]-now)/2) : 0;
            b.age[t]=min(now+b.count/5,max(last,now)+max(1,b.count/18)+bonus);
        } else {
            score=(unsigned(last)<<9)|t;
        }
    }
    scores[t]=score;
    __syncthreads();
    bool fetch=t<n && first[id]==t && slot[id]<0;
    // Select CPU work before installing replacement keys. Only unique
    // misses may bypass. A CPU assignment then never evicts a valid GPU slot.
    if(cpu && cpu_cap>0) {
        int cap = cpu_cap > 4 ? 4 : cpu_cap;
        for(int s=0; s<cap; ++s) {
            if(fetch) {
                bool unique=true;
                for(int j=t+1;j<n;j++) if(ids[j]==id) unique=false;
                if(unique) {
                    unsigned cost=b.reuse ? max(0,b.reuse[id]-now) : 0;
                    atomicMin(&bypass,(cost<<8)|unsigned(t));
                }
            }
            __syncthreads();
            if(bypass!=~0u) {
                if(t==int(bypass&255)) fetch=false;
                if(!t) { bypassed++; bypass=~0u; }
                __syncthreads();
            } else {
                break;
            }
        }
    }
    if(b.reuse && t<n && first[id]==t) {
        int live=max(0,b.reuse[id]-now);
        // One vote per distinct expert per batch. A burst earns at most
        // 32 steps, then the entry cools without any scan of the table.
        b.reuse[id]=now+min(32,live+6);
    }
    unsigned mask=__ballot_sync(0xffffffff,fetch);
    int warp=t/32, lane=t%32;
    if(!lane && warp<3) counts[warp]=__popc(mask);
    __syncthreads();
    if(t<n) miss[t]=fetch;
    if(fetch) {
        int prior=__popc(mask & ((1u<<lane)-1u));
        if(warp>=1) prior+=counts[0];
        if(warp>=2) prior+=counts[1];
        pending[prior]=id;
    }
    if(!t) {
        wanted=counts[0]+counts[1]+counts[2];
        int absent=wanted+bypassed;
        if(b.usage) {b.usage[0]+=absent; b.usage[1]+=n;}
        stats[0]+=n-absent;
        stats[1]+=n;
    }
    __syncthreads();
    if(score!=~0u && wanted) {
        int rank=0;
        int lim=b.count;
#pragma unroll 8
        for(int j=0;j<lim;j++) rank+=scores[j]<score;
        if(rank<wanted) {
            int key=pending[rank];
            slot[key]=t;
            int bonus=b.reuse ? min(b.count/8,max(0,b.reuse[key]-now-6)/2) : 0;
            b.age[t]=now+bonus;
            b.keys[t]=key;
        }
    }
    __syncthreads();
    if(t<n) dest[t]=slot[id];
}
__device__ __forceinline__ int4 load_pcie_int4(const int4 *p) {
#if __CUDA_ARCH__ >= 800
    unsigned int x, y, z, w;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(p));
    return make_int4(int(x), int(y), int(z), int(w));
#else
    return __ldg(p);
#endif
}
__device__ __forceinline__ void store_cache_int4(int4 *p, int4 v) {
#if __CUDA_ARCH__ >= 800
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy));
#else
    *p = v;
#endif
}
__global__ void preload_experts(Bank b, const byte_t *up, const byte_t *dn, int a, int c) {
    int e = blockIdx.y;
    if (!blockIdx.x && !threadIdx.x) {
        b.keys[e] = e;
        b.age[e] = 1;
    }
    auto out = reinterpret_cast<int4 *>(b.pool + size_t(e) * (a + c));
    auto x = reinterpret_cast<const int4 *>(up + size_t(e) * a);
    auto y = reinterpret_cast<const int4 *>(dn + size_t(e) * c);
    int j = blockIdx.x * 256 + threadIdx.x, stride = gridDim.x * 256, end = (a + c) / 16, split = a / 16;
    for (; j < end; j += stride) {
        int4 v = load_pcie_int4(j < split ? x + j : y + (j - split));
        out[j] = v;
    }
}
__global__ void fetch(Bank b, const byte_t *up, const byte_t *dn, int a, int c, const int *ids,
                      const int *dest, const int *miss, const byte_t **slots, bool staged=false) {
    ids += blockIdx.z * K; dest += blockIdx.z * K; miss += blockIdx.z * K; slots += blockIdx.z * 2 * K;
    int k = blockIdx.y;
    int slot=dest[k];
    if(slot<0) {
        if(!blockIdx.x && !threadIdx.x) slots[k]=slots[k+K]=nullptr;
        return;
    }
    auto p=(b.spare && slot>=b.fixed) ? b.spare[slot-b.fixed].ptr : b.pool+size_t(slot)*(a+c);
    if (!blockIdx.x && !threadIdx.x) {
        slots[k] = p;
        slots[k + K] = p + a;
    }
    if (!miss[k])
        return;
    int id = staged ? int(blockIdx.z) * K + k : ids[k];
    auto x = (const int4 *)(up + size_t(id) * a);
    auto y = (const int4 *)(dn + size_t(id) * c);
    // Pipeline independent PCIe reads with L1::no_allocate + L2::evict_last (SM 80+).
    int j=blockIdx.x*256+threadIdx.x, stride=gridDim.x*256, end=(a+c)/16, split=a/16;
    auto out=reinterpret_cast<int4*>(p);
    for(;j+3*stride<end;j+=4*stride) {
        int4 v[4];
#pragma unroll
        for(int z=0;z<4;z++) {
            int idx=j+stride*z;
            v[z]=load_pcie_int4(idx<split ? x+idx : y+(idx-split));
        }
#pragma unroll
        for(int z=0;z<4;z++) store_cache_int4(out+j+stride*z,v[z]);
    }
    for(;j<end;j+=stride) store_cache_int4(out+j,load_pcie_int4(j<split ? x+j : y+(j-split)));
}
__global__ void append(half *kv, const float *k, const float *v, const float *idx, int *step) {
    k += blockIdx.z * P; v += blockIdx.z * P; idx += blockIdx.z * P; step += blockIdx.z;
    int i = threadIdx.x;
    auto p = kv + size_t(*step) * 640;
    p[i] = __float2half(k[i]);
    p[i + 256] = __float2half(v[i]);
    if (i < 128)
        p[i + 512] = __float2half(idx[i]);
}
__global__ void score(const half *kv, const float *q, const float *w, float *s, int *step, int ctx) {
    q += blockIdx.z * P; w += blockIdx.z * P; s += size_t(blockIdx.z) * ctx; step += blockIdx.z;
    int lane = threadIdx.x % 32;
    for (int t = blockIdx.x * 8 + threadIdx.x / 32; t <= *step; t += gridDim.x * 8) {
        float r = 0;
        for (int j = 0; j < 4; j++) {
            float x = 0;
            for (int i = lane; i < 128; i += 32)
                x += q[128 * j + i] * float(kv[640 * t + 512 + i]);
            r += fmaxf(0.f, sum(x)) * w[j];
        }
        if (!lane)
            s[t] = r;
    }
}
__device__ unsigned ordered(float f) {
    auto u = __float_as_uint(f);
    return u & 0x80000000u ? ~u : u ^ 0x80000000u;
}
__global__ void shortlist(const float *s, int *ids, int *step, int ctx) {
    s += size_t(blockIdx.z) * ctx; ids += blockIdx.z * 2048; step += blockIdx.z;
    __shared__ int count;
    int n = *step + 1, j = threadIdx.x;
    // Read a tile once for every radix pass. Keep the fallback for positions
    // beyond 8K. One thread owns each original 1024-strided column.
    constexpr int CACHED=8;
    unsigned values[CACHED];
#pragma unroll
    for(int i=0;i<CACHED;++i) {
        int a=j+i*1024;
        values[i]=a<n ? ordered(s[a]) : 0u;
    }
    unsigned key=0;
    for(int i=31;i>=0;--i) {
        unsigned v=key|(1u<<i);
        int c=0;
#pragma unroll
        for(int k=0;k<CACHED;++k) c+=values[k]>=v;
        for(int a=j+CACHED*1024;a<n;a+=1024) c+=ordered(s[a])>=v;
        if(blocksum(float(c))>=2048) key=v;
    }
    // Stable rank instead of atomic arrival order: reduction order must be
    // identical when the verifier and the scalar path schedule different CTAs.
    __shared__ int warp_base[32];
    const int lane=j%32, warp=j/32;
    int total=0;
    for (int a=j; a<n; a+=blockDim.x) total += ordered(s[a])>key;
    int prefix=total;
    for (int offset=1; offset<32; offset*=2) {
        int prev=__shfl_up_sync(0xffffffff, prefix, offset);
        if (lane>=offset) prefix+=prev;
    }
    if (lane==31) warp_base[warp]=prefix;
    __syncthreads();
    if (!warp) {
        int before=warp_base[lane];
        int v=before;
        for (int offset=1; offset<32; offset*=2) {
            int prev=__shfl_up_sync(0xffffffff,v,offset);
            if (lane>=offset) v+=prev;
        }
        warp_base[lane]=v-before;
        if (lane==31) count=v;
    }
    __syncthreads();
    int at=warp_base[warp]+prefix-total;
    for (int a=j; a<n; a+=blockDim.x)
        if (ordered(s[a])>key) ids[at++]=a;
    // Resolve ties in ascending position order, including all-equal
    // scores. Every lane participates in the same barriers.
    __syncthreads();
    int filled=count;
    for(int tile=0;tile<n && filled<2048;tile+=1024) {
        int a=tile+j;
        unsigned mask=__ballot_sync(0xffffffff, a<n && ordered(s[a])==key);
        if(lane==31) warp_base[warp]=__popc(mask);
        __syncthreads();
        if(!warp) {
            int v=warp_base[lane];
#pragma unroll
            for(int d=1;d<32;d*=2) {
                int prev=__shfl_up_sync(0xffffffff,v,d);
                if(lane>=d) v+=prev;
            }
            warp_base[lane]=v;
        }
        __syncthreads();
        int dst=filled+(warp ? warp_base[warp-1]:0)+__popc(mask & ((1u<<lane)-1u));
        if((mask>>lane & 1) && dst<2048) ids[dst]=a;
        filled+=warp_base[31];
        __syncthreads();
    }
}
__global__ void attend(const half *kv, const float *q, float *out, const int *ids, int *step) {
    q += blockIdx.z * P; out += blockIdx.z * P; if(ids) ids += blockIdx.z * 2048; step += blockIdx.z;
    __shared__ float s[2048], m[8];
    int j = threadIdx.x, h = blockIdx.x, n = min(2048, *step + 1);
    float a = -INFINITY;
    for (int t = j / 32; t < n; t += 8) {
        int k = ids ? ids[t] : t;
        float v = 0;
        for (int i = j % 32; i < 256; i += 32)
            v += q[h * 256 + i] * float(kv[k * 640 + i]);
        v = sum(v) * .0625f;
        if (j % 32 == 0)
            s[t] = v;
        a = fmaxf(a, v);
    }
    if (j % 32 == 0)
        m[j / 32] = a;
    __syncthreads();
    a = mx(m[j % 8]);
    float den = 0;
    for (int i = j; i < n; i += 256) {
        float r = expf(s[i] - a);
        s[i] = r;
        den += r;
    }
    den = blocksum(den);
    // Stage independent memory reads while preserving the old FMA order.
    float v=0;
    int t=0;
    for(;t+16<=n;t+=16) {
        float vals[16];
#pragma unroll
        for(int r=0;r<16;r++)
            vals[r]=float(kv[(ids?ids[t+r]:t+r)*640+256+j]);
#pragma unroll
        for(int r=0;r<16;r++) v+=s[t+r]*vals[r];
    }
    for(;t<n;t++) v+=s[t]*float(kv[(ids?ids[t]:t)*640+256+j]);
    out[h * 256 + j] = v / den;
}
#include "draft_kernels.cuh"
struct Layer {
    float *hist = nullptr, *state = nullptr;
    half *kv = nullptr;
    Bank cache{};
    float *branch = nullptr;
};
// Read only misses for layers that would exceed the RAM pin budget.
// CUDA graph host nodes never call CUDA. The transfer stream serializes
// reuse of the pinned scratch buffer until fetch has consumed it.
#include "stage_io.cuh"
#include "cpu_expert.cuh"
struct Engine {
    CpuExperts cpu;
    cudaStream_t cpu_stream{};
    cudaEvent_t cpu_ready{}, cpu_done{};
    bool split=false;
    int workers=0;
    int cpu_split_override=0; // 0 = auto, 1..MAX_CPU_SPLIT = explicit
    int layout[40]{};
    int actual_slots=0;
    bool classic_mx=getenv("WIZZA_NEMO_CLASSIC_MX")!=nullptr;
    unordered_map<string,const byte_t*> host_expert;
    int cpu_cap_for(int cur_lanes) const {
        if (cpu_split_override > 0) return min(MAX_CPU_SPLIT, cpu_split_override);
        if (cur_lanes <= 1) return 1;
        return max(1, min(MAX_CPU_SPLIT, workers / 2));
    }
    int cpu_mode(int n) {
        if(n<0 || n>16 || pending) throw runtime_error("invalid CPU worker configuration");
        if(n && !CpuExperts::supported()) return 0;
        if(n && workers && workers!=n) throw runtime_error("CPU worker count fixed after start");
        if(n && !workers) {
            CU(cudaStreamCreateWithFlags(&cpu_stream,cudaStreamNonBlocking));
            CU(cudaEventCreateWithFlags(&cpu_ready,cudaEventDisableTiming));
            CU(cudaEventCreateWithFlags(&cpu_done,cudaEventDisableTiming));
            CU(cudaHostAlloc(&cpu.h,sizeof(Exchange)*MAX_CPU_SPLIT,cudaHostAllocMapped));
            host.push_back(cpu.h);
            memset(cpu.h,0,sizeof(Exchange)*MAX_CPU_SPLIT);
            for(int s=0;s<MAX_CPU_SPLIT;++s) cpu.h[s].at=-1;
            CU(cudaHostGetDevicePointer(&cpu.device,cpu.h,0));
            if(const char *ev=getenv("WIZZA_NEMO_CPU_SPLIT")) {
                if(strcmp(ev,"auto")!=0) {
                    int v=atoi(ev);
                    if(v>=1 && v<=MAX_CPU_SPLIT) cpu_split_override=v;
                }
            }
            cpu.init(n); workers=n;
        }
        if(split!=(n!=0)) {
            CU(cudaStreamSynchronize(stream));
            for(auto &row:graphs) if(row[1]) {
                CU(cudaGraphExecDestroy(row[1])); row[1]=nullptr;
            }
            for(auto &row:batches) for(int j=1;j<B;j++) if(row[j]) {
                CU(cudaGraphExecDestroy(row[j])); row[j]=nullptr;
            }
            split=n!=0;
        }
        return n;
    }
    ScatterIO io;
    ExpertStage stages[40][8]{};
    int *stage_ids=nullptr, *stage_miss=nullptr;
    byte_t *stage_host=nullptr, *stage_device=nullptr;
    size_t stage_stride=0;
    cudaStream_t stream{}, transfer{}, aux{};
    int *host_ids=nullptr;
    float *host_scores=nullptr;
    struct Proposals { int ids[MAX_DRAFT]; float prob[MAX_DRAFT]; } *host_draft=nullptr;
    struct SamplePack { int counts[B]; float sums[B]; int ids[B * SAMPLE_CAP]; float vals[B * SAMPLE_CAP]; } *host_sample=nullptr;
    int *sample_counts = nullptr, *sample_ids = nullptr;
    float *sample_sums = nullptr, *sample_vals = nullptr;
    template<class T> void pin(T *&p,size_t count) {
        CU(cudaMallocHost(reinterpret_cast<void**>(&p),sizeof(T)*count));
        host.push_back(p);
    }
    cudaEvent_t route_ready{}, experts_ready{}, completed{}, aux_fork{}, aux_join{};
    // Use a private blocking event for longer GPU work. No global changes
    // to CUDA scheduling. Keep short commits on the low-latency path.
    bool sleep_target=true;
    void wait_target() {
        if(!sleep_target) {
            CU(cudaStreamSynchronize(stream));
            return;
        }
        CU(cudaEventRecord(completed,stream));
        CU(cudaEventSynchronize(completed));
    }
    unordered_map<string, W> model;
    vector<void *> gpu, host;
    cudaGraphExec_t graphs[2][2]{};
    int ctx = 0, pos = 0, lanes = 1, width_max = 1, prefill_max = 1, verify_max = 0, pending = 0;
    int *stats, *epoch, clock = 0, slot_count = 0, routed = 0;
    cudaGraphExec_t batches[2][B]{}; // short/long x (prefill or proposal count)
    cudaGraphExec_t prefill_graphs[2][4]{}; // short/long x (4, 8, 16, 32)
    static constexpr int MAX_SNAPS = 2;
    struct PrefixSnap {
        bool valid = false;
        int pos = 0;
        vector<float> ssm;
        vector<half> dkv_swa;
        vector<int> dmap;
    };
    PrefixSnap snaps[MAX_SNAPS]{};
    dim3 grid(int x, int y=1) const { return dim3(x, y, lanes); }
    int *step, *in, *ids, *dest, *miss, *idx, *answer;
    float *tmp, *st, *scorebuf, *weights;
    Act *quantbuf;
    const byte_t **slots;
    ExpGroups *exp_groups = nullptr;
    Layer l[40]{};
    string prefix;
    W wt(string name) { return model.at(prefix + name); }
    const float *f(string k) {
        auto w = wt(k);
        if (w.type != 0)
            throw runtime_error(k);
        return (const float *)w.p;
    }
    template <class T> T *alloc(size_t n, int init = 0) {
        T *p;
        CU(cudaMalloc((void **)&p, n * sizeof(T)));
        gpu.push_back((void *)p);
        CU(cudaMemset(p, init, n * sizeof(T)));
        return p;
    }
    ~Engine() {
        if (stream) {
            cudaStreamCaptureStatus status{};
            if (cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
                status != cudaStreamCaptureStatusNone) {
                cudaGraph_t graph{};
                cudaStreamEndCapture(stream, &graph);
                if (graph)
                    cudaGraphDestroy(graph);
            }
            cudaStreamSynchronize(stream);
        }
        if (transfer)
            cudaStreamSynchronize(transfer);
        if (aux)
            cudaStreamSynchronize(aux);
        for (auto &aa : graphs)
            for (auto a : aa)
                if (a)
                    cudaGraphExecDestroy(a);
        for (auto &pair : batches)
            for (auto g : pair) if (g) cudaGraphExecDestroy(g);
        for (auto &pair : prefill_graphs)
            for (auto g : pair) if (g) cudaGraphExecDestroy(g);
        for (auto g : drafter) if(g) cudaGraphExecDestroy(g);
        for (auto g : commits) if(g) cudaGraphExecDestroy(g);
        if(cpu_stream) cudaStreamDestroy(cpu_stream);
        if(cpu_done) cudaEventDestroy(cpu_done);
        if(cpu_ready) cudaEventDestroy(cpu_ready);
        for (auto p : gpu)
            cudaFree(p);
        for (auto p : host)
            cudaFreeHost(p);
        if (stream)
            cudaStreamDestroy(stream);
        if (transfer)
            cudaStreamDestroy(transfer);
        if (aux)
            cudaStreamDestroy(aux);
        if (completed) cudaEventDestroy(completed);
        if (route_ready)
            cudaEventDestroy(route_ready);
        if (experts_ready)
            cudaEventDestroy(experts_ready);
        if (aux_fork)
            cudaEventDestroy(aux_fork);
        if (aux_join)
            cudaEventDestroy(aux_join);
    }
    size_t space = 0, cache_bytes = 0;
    void plan(int context, size_t minimum, bool use_draft) {
        if (context < 1 || context > 1048576)
            throw runtime_error("invalid context");
        draft = use_draft;
        size_t free, total;
        CU(cudaMemGetInfo(&free, &total));
        size_t need = minimum + (1024ull << 20);
        if (free <= need)
            throw runtime_error("not enough VRAM for the requested expert pair");
        space = free - need;
    }
    template <class T> T *kv_buffer(size_t n) {
        if (space >= n * sizeof(T)) {
            space -= n * sizeof(T);
            return alloc<T>(n);
        }
        void *h;
        T *p;
        CU(cudaHostAlloc(&h, n * sizeof(T), cudaHostAllocMapped));
        host.push_back(h);
        CU(cudaHostGetDevicePointer(&p, h, 0));
        return p;
    }
    void add(string key, int ty, int n, int m, const void *data, size_t size, bool expert, bool file_backed=false) {
        if (!size || n < 1 || m < 1 || size % (size_t(m) * (expert ? 512 : 1)))
            throw runtime_error("bad shape " + key);
        byte_t *p;
        bool want_k_stripe = !expert && (
                                 (ty == 12 && (n == 1536 || n == 3072 || n == 4096 || n == 12288)) ||
                                 ((ty == 13 || ty == 14) && (n == 1536 || n == 3072 || n == 4096))
                             ) && (m % 32 == 0) &&
                             key != "token_embd.weight" && key != "reference.weight" && key.rfind("d.", 0) != 0;
        if (file_backed) {
            if (!expert || !data || size%512 || (size/512)%16)
                throw runtime_error("invalid mapped expert tensor");
            p = (byte_t *)data; // host only, read by gather_experts
        } else if (expert || key == "token_embd.weight" || (size > space && size >= (1 << 20))) {
            void *h;
            CU(cudaHostAlloc(&h, size, cudaHostAllocMapped));
            host.push_back(h);
            memcpy(h, data, size);
            if(expert) host_expert[key]=static_cast<const byte_t*>(h);
            CU(cudaHostGetDevicePointer(&p, h, 0));
            want_k_stripe = false;
        } else {
            space -= min(size, space);
            p = alloc<byte_t>(size);
            if (!want_k_stripe)
                CU(cudaMemcpy(p, data, size, cudaMemcpyHostToDevice));
        }
        W w{p,ty,n,m,int(size/m/(expert?512:1))};
        w.file_backed=file_backed;
        if(!expert && ty==8 && n%1024==0 && w.bytes==n/32*34 &&
           key!="token_embd.weight" && key.rfind("d.",0)!=0) {
            cudaPointerAttributes attrib{};
            CU(cudaPointerGetAttributes(&attrib,p));
            if(attrib.type==cudaMemoryTypeDevice) {
                stripe_q8<<<unsigned(size/1088),256>>>(p);
                CU(cudaGetLastError());
                w.tiled=true;
            }
        }
        if (want_k_stripe) {
            int nb = n / 256;
            int bsz = (ty == 12) ? 144 : (ty == 13 ? 176 : 210);
            size_t tile_bytes = size_t(32) * nb * bsz;
            size_t total_tiles = size_t(m / 32);
            size_t chunk_tiles = max<size_t>(1, min<size_t>(total_tiles, (8ull << 20) / tile_bytes));
            byte_t *scratch = nullptr;
            CU(cudaMalloc(&scratch, chunk_tiles * tile_bytes));
            try {
                for (size_t t0 = 0; t0 < total_tiles; t0 += chunk_tiles) {
                    size_t nt = min(chunk_tiles, total_tiles - t0);
                    CU(cudaMemcpy(scratch, (const byte_t *)data + t0 * tile_bytes, nt * tile_bytes, cudaMemcpyHostToDevice));
                    dim3 g{unsigned(nt), unsigned(nb)};
                    byte_t *dst = p + t0 * tile_bytes;
                    if (ty == 12) {
                        auto *s32 = reinterpret_cast<const uint32_t *>(scratch);
                        auto *d32 = reinterpret_cast<uint32_t *>(dst);
                        if (nb == 6) transpose_k_u32<36, 6><<<g, 256>>>(s32, d32);
                        else if (nb == 12) transpose_k_u32<36, 12><<<g, 256>>>(s32, d32);
                        else if (nb == 16) transpose_k_u32<36, 16><<<g, 256>>>(s32, d32);
                        else transpose_k_u32<36, 48><<<g, 256>>>(s32, d32);
                    } else if (ty == 13) {
                        auto *s32 = reinterpret_cast<const uint32_t *>(scratch);
                        auto *d32 = reinterpret_cast<uint32_t *>(dst);
                        if (nb == 6) transpose_k_u32<44, 6><<<g, 256>>>(s32, d32);
                        else if (nb == 12) transpose_k_u32<44, 12><<<g, 256>>>(s32, d32);
                        else transpose_k_u32<44, 16><<<g, 256>>>(s32, d32);
                    } else {
                        auto *s16 = reinterpret_cast<const uint16_t *>(scratch);
                        if (nb == 6) transpose_k_q6<6><<<g, 256>>>(s16, dst);
                        else if (nb == 12) transpose_k_q6<12><<<g, 256>>>(s16, dst);
                        else transpose_k_q6<16><<<g, 256>>>(s16, dst);
                    }
                    CU(cudaGetLastError());
                }
                CU(cudaDeviceSynchronize());
            } catch (...) {
                cudaFree(scratch);
                throw;
            }
            CU(cudaFree(scratch));
            w.tiled = true;
        }
        if(file_backed) host_expert[key]=p;
        model[key]=w;
    }
    // Available for the next scalar step. Verification retires slots for
    // its entire proposed prefix before any expert writes are launched.
    vector<std::pair<int,size_t>> spare_sizes;
    void lend_kv() {
        // No new weight buffers. Borrow inactive tails from device-only,
        // non-wrapping KV storage. A permanent bank can serve the entire
        // batch by itself, including the final position of the full context.
        if(ctx<=4096 || slot_count>=512) return;
        struct Tail {byte_t *p; size_t row, end;};
        vector<Tail> tails;
        auto add_tail=[&](half *ptr,size_t row) {
            if(!ptr || find(gpu.begin(),gpu.end(),static_cast<void*>(ptr))==gpu.end()) return;
            tails.push_back({reinterpret_cast<byte_t*>(ptr),row,row*ctx});
        };
        for(auto &z:l) add_tail(z.kv,640*sizeof(half));
        if(draft) add_tail(dkv[4],2048*sizeof(half));
        if(tails.empty()) return;
        vector<Spare> extra[40];
        bool more=true;
        size_t bytes=0,slots=0;
        while(more) {
            more=false;
            int best_priority=-1;
            size_t room=0;
            for(const auto &t:tails) if(t.end>4096*t.row) room=max(room,t.end-4096*t.row);
            for(int i=0;i<40;i++) {
                auto &b=l[i].cache;
                if(!b.count || b.count+extra[i].size()>=512) continue;
                prefix="blk."+to_string(i)+".";
                size_t n=wt("ffn_up_exps.weight").bytes*F+wt("ffn_down_exps.weight").bytes*D;
                if(n && n%16==0 && n<=room)
                    best_priority=max(best_priority,layout[i]/int(extra[i].size()+1));
            }
            if(best_priority<0) break;
            for(int i=0;i<40;i++) {
                auto &b=l[i].cache;
                if(layout[i]/int(extra[i].size()+1)<best_priority) continue;
                if(!b.count || b.count+extra[i].size()>=512) continue;
                prefix="blk."+to_string(i)+".";
                size_t n=wt("ffn_up_exps.weight").bytes*F+wt("ffn_down_exps.weight").bytes*D;
                if(!n || n%16) continue;
                Tail *best=nullptr;
                for(auto &t:tails) {
                    if(t.end<4096*t.row+n) continue;
                    if(!best || (t.end-n)/t.row>(best->end-n)/best->row) best=&t;
                }
                if(!best) continue;
                best->end-=n;
                extra[i].push_back({best->p+best->end,int(best->end/best->row)});
                spare_sizes.emplace_back(int(best->end/best->row),n);
                bytes+=n;slots++;more=true;
            }
        }
        for(int i=0;i<40;i++) if(!extra[i].empty()) {
            auto &b=l[i].cache;
            auto p=alloc<Spare>(extra[i].size());
            CU(cudaMemcpy(p,extra[i].data(),extra[i].size()*sizeof(Spare),cudaMemcpyHostToDevice));
            b.spare=p;b.fixed=b.count;b.count+=int(extra[i].size());
        }
        fprintf(stderr,"[nemo-native] temporary expert slots %zu, up to %zu MiB from idle KV tails\n",slots,bytes>>20);
    }
    bool wt_head_k() const {
        auto head=model.find("output.weight");
        return head!=model.end() && head->second.type==13 && head->second.n==E;
    }
    void init(int maxctx) {
        ctx = maxctx;
        pin(host_ids,B*1025);
        pin(host_sample,1);
        if (draft) {
            pin(host_draft,1);
            pin(host_scores,B*V);
        }
        CU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CU(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
        CU(cudaStreamCreateWithFlags(&aux, cudaStreamNonBlocking));
        CU(cudaEventCreateWithFlags(&completed,cudaEventDisableTiming|cudaEventBlockingSync));
        CU(cudaEventCreateWithFlags(&route_ready, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&experts_ready, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&aux_fork, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&aux_join, cudaEventDisableTiming));
        int cur_dev = 0;
        cudaGetDevice(&cur_dev);
        size_t available = 0, total_vram = 0;
        wizza::hw::query_physical_free_vram(cur_dev, &available, &total_vram);
        if (total_vram == 0) CU(cudaMemGetInfo(&available, &total_vram));
        size_t per = 0;
        for (int i = 0; i < 40; i++) {
            prefix = "blk." + to_string(i) + ".";
            if (model.count(prefix + "hc_moe_read.weight")) {
                W u = wt("ffn_up_exps.weight"), d = wt("ffn_down_exps.weight");
                if (u.file_backed != d.file_backed) throw runtime_error("incomplete file-backed pair");
                size_t stride = u.bytes * F + d.bytes * D;
                per += stride;
                if (u.file_backed) stage_stride = max(stage_stride, stride);
            }
        }
        // Keep room for recurrent checkpoints and expert working sets across 6GB..128GB GPUs.
        // Enable 8-row prefill and 8-row single-pass DFlash2 verify when VRAM has headroom.
        size_t kv_est = size_t(8) * size_t(ctx) * 640 * sizeof(half);
        if (draft) kv_est += (size_t(4) * 4096 + size_t(ctx)) * 2048 * sizeof(half);
        size_t kv_on_gpu = min(space, kv_est);
        size_t est_after_kv = available > kv_on_gpu ? available - kv_on_gpu : 0;
        size_t branch8_cost = draft ? (32ull * 8ull * (STATE + HIST) * sizeof(float) + (96ull << 20)) : (48ull << 20);
        size_t branch4_cost = draft ? (32ull * 4ull * (STATE + HIST) * sizeof(float) + (64ull << 20)) : (32ull << 20);
        size_t res_est = total_vram >= (10ull << 30) ? (896ull << 20) : (512ull << 20);
        if (available >= (1536ull << 20) && per && est_after_kv >= res_est + branch8_cost + per * (8 * K)) {
            width_max = 8;
            verify_max = draft ? 8 : 0;
        } else if (available >= (1536ull << 20) && per && est_after_kv >= res_est + branch4_cost + per * (4 * K)) {
            width_max = 4;
            verify_max = draft ? 4 : 0;
        } else if (available >= (1536ull << 20) && !draft) {
            width_max = 8;
            verify_max = 0;
        } else {
            width_max = available >= (1536ull << 20) ? (draft ? 4 : 8) : 1;
            verify_max = draft ? min(4, width_max) : 0;
        }
        int m_alloc = width_max;
        prefill_max = width_max;
        if (width_max >= 8 && available >= (2048ull << 20)) {
            int want_pf = 32;
            if (const char *ev = getenv("WIZZA_NEMO_PREFILL_MAX")) {
                if (strcmp(ev, "auto") != 0) {
                    int v = atoi(ev);
                    want_pf = (v >= 32) ? 32 : ((v >= 16) ? 16 : 8);
                }
            }
            if (ctx > 524288) want_pf = min(want_pf, 8);
            else if (ctx > 262144) want_pf = min(want_pf, 16);
            size_t pf32_extra = (76ull << 20) + size_t(24) * size_t(ctx) * sizeof(float);
            size_t pf16_extra = (28ull << 20) + size_t(8) * size_t(ctx) * sizeof(float);
            if (want_pf >= 32 && est_after_kv >= res_est + branch8_cost + per * (8 * K) + pf32_extra)
                prefill_max = 32;
            else if (want_pf >= 16 && est_after_kv >= res_est + branch8_cost + per * (8 * K) + pf16_extra)
                prefill_max = 16;
            m_alloc = prefill_max;
        }
        int m = m_alloc;
        tmp = alloc<float>(max(draft ? 9*R : 24, 12*m) * P);
        stats = alloc<int>(83); // hits, lookups, CPU assignments, 40 lifetime miss/lookup pairs
        epoch = alloc<int>(1);
        st = alloc<float>(m * 3 * E);
        step = alloc<int>(m * 1);
        in = alloc<int>(m * 1);
        ids = alloc<int>(m * 10);
        dest = alloc<int>(m * 10);
        miss = alloc<int>(m * 10);
        idx = alloc<int>(m * 2048);
        answer = alloc<int>(m * 1025);
        scorebuf = alloc<float>(m * ctx);
        weights = alloc<float>(m * 10);
        slots = alloc<const byte_t *>(m * 20);
        exp_groups = alloc<ExpGroups>(1);
        sample_counts = alloc<int>(B);
        sample_sums = alloc<float>(B);
        sample_ids = alloc<int>(B * SAMPLE_CAP);
        sample_vals = alloc<float>(B * SAMPLE_CAP);
        quantbuf = alloc<Act>(max(m, draft ? R : 1) * 2048);
        if (draft) {
            taps = alloc<float>(m * 5 * E);
            candidates = alloc<int>(R + MAX_DRAFT + 64*MAX_DRAFT);
            draft_map=alloc<int>(B*EXTRA);
            for (int i = 0; i < 5; i++)
                dkv[i] = kv_buffer<half>(size_t(capacity(i)) * 2048);

        }
        for (int i = 0; i < 40; i++) {
            prefix = "blk." + to_string(i) + ".";
            if (model.count(prefix + "ssm_a.weight")) {
                l[i].hist = alloc<float>(3 * C);
                l[i].state = alloc<float>(STATE);
                if (draft && verify_max > 1) l[i].branch = alloc<float>(verify_max * (STATE + HIST));
            } else
                l[i].kv = kv_buffer<half>(size_t(ctx) * 640);
        }
        if (stage_stride) {
            int readers=std::max(1,std::min(6,int(std::thread::hardware_concurrency()/3)));
            if(auto opt=getenv("WIZZA_NEMO_READERS"))readers=max(1,min(8,atoi(opt)));
            io.start(readers);
            fprintf(stderr,"[nemo-native] parallel file readers %zu\n",io.workers.size()+1);
            int m_stage=width_max;
            pin(stage_ids,m_stage*K);
            pin(stage_miss,m_stage*K);
            CU(cudaHostAlloc(&stage_host,stage_stride*m_stage*K,cudaHostAllocMapped));
            host.push_back(stage_host);
            CU(cudaHostGetDevicePointer(&stage_device,stage_host,0));
        }
        size_t free = 0, total = 0;
        const bool have_nvml = wizza::hw::query_physical_free_vram(cur_dev, &free, &total);
        if (total == 0) CU(cudaMemGetInfo(&free, &total));
        // Adaptive headroom across 6/8 GB RTX, 12 GB WDDM, and 24..128 GB RTX/DGX GPUs.
        size_t reserve = have_nvml
            ? (total_vram >= (10ull << 30) ? (576ull << 20) : (384ull << 20))
            : (total_vram >= (10ull << 30) ? (768ull << 20) : (512ull << 20));
        if(wt_head_k() && total_vram>=(10ull<<30) && free>=(1320ull<<20)+per*40)
            reserve = 1320ull << 20;
        if(free < reserve + per * 10 && total_vram < (10ull << 30))
            reserve = 256ull << 20;
        if (!per || free < reserve + per * 10)
            throw runtime_error("insufficient free VRAM for exact expert cache");
        int count = int(min<size_t>(512, (free - reserve) / per));
        if (count < K * width_max) {
            width_max = count >= 4*K ? 4 : 1;
            if (prefill_max > 8 && width_max < 8) prefill_max = width_max;
        }
        if (draft && verify_max > width_max) verify_max = width_max;
        slot_count = count;
        fprintf(stderr, "[nemo-native] prefill %d (moe %d), verify %d\n", prefill_max, width_max, draft ? verify_max : 0);
        // Residual VRAM and spare KV are assigned by measured demand.
        // Each active layer retains enough permanent slots for the full
        // union, even when temporary KV has all been retired.
        vector<int> order;
        for(int i=0;i<40;i++) if(model.count("blk."+to_string(i)+".hc_moe_read.weight")) order.push_back(i);
        stable_sort(order.begin(),order.end(),[&](int a,int b){return layout[a]>layout[b];});
        size_t left=free-reserve-count*per;
        // Spend part of the pinned layers' cache budget on slow file
        // misses. Keep the full union floor even when all KV loans expire.
        int depth_by_layer[40]={};
        bool disk[40]={};
        size_t cost[40]={};
        for(int i:order) {
            prefix="blk."+to_string(i)+".";
            auto u=wt("ffn_up_exps.weight");
            cost[i]=u.bytes*F+wt("ffn_down_exps.weight").bytes*D;
            disk[i]=u.file_backed;
            depth_by_layer[i]=count;
        }
        if(stage_stride && count<112 && count>K*width_max && !getenv("WIZZA_NEMO_FLAT_CACHE")) {
            const int floor=max(K*width_max,count-count/4);
            size_t wanted=0;
            for(int i:order) if(disk[i]) wanted+=(min(112,2*count)-count)*cost[i];
            for(int j=count;j>floor && left<wanted;j--)
                for(auto it=order.rbegin();it!=order.rend() && left<wanted;it++)
                    if(!disk[*it]) {--depth_by_layer[*it];left+=cost[*it];}
            bool more=true;
            while(more) {
                more=false;
                for(int i:order) if(disk[i] && depth_by_layer[i]<min(112,2*count) && left>=cost[i]){
                    depth_by_layer[i]++;left-=cost[i];more=true;
                }
            }
        }
        cache_bytes=0;
        fprintf(stderr, "[nemo-native] base slots per MoE layer %d, cache budget %zu MiB, ctx %d\n", count,
                (count * per) >> 20, ctx);
        int preloaded = 0;
        for (int i:order) {
            prefix="blk."+to_string(i)+".";
            W u=wt("ffn_up_exps.weight"), d=wt("ffn_down_exps.weight");
            size_t a=u.bytes*F, c=d.bytes*D, n=a+c;
            int depth=depth_by_layer[i];
            if((stage_stride || layout[i]) && depth<512 && left>=n) { ++depth; left-=n; }
            ++routed;
            int capacity=512;
            l[i].cache={alloc<int>(capacity,255),alloc<int>(capacity),alloc<byte_t>(depth*n),depth};
            l[i].cache.usage=stats+3+i*2;
            if(depth<512) l[i].cache.reuse=alloc<int>(512);
            else if(!u.file_backed) {
                preload_experts<<<dim3(4,512),256,0,transfer>>>(l[i].cache,u.p,d.p,int(a),int(c));
                ++preloaded;
            }
            cache_bytes+=depth*n; actual_slots+=depth;
        }
        if(preloaded)
            fprintf(stderr,"[nemo-native] full-VRAM expert preload %d layers (100%% resident)\n",preloaded);
        if(stage_stride) {
            int staged_slots=0, mapped=0;
            for(int i:order) if(disk[i]) { staged_slots+=l[i].cache.count; ++mapped; }
            fprintf(stderr,"[nemo-native] file-backed layers %d, permanent slots %d\n",mapped,staged_slots);
        }
        fprintf(stderr,"[nemo-native] permanent expert layout %d slots, %zu MiB\n",actual_slots,cache_bytes>>20);
        lend_kv();
        CU(cudaDeviceSynchronize());
    }
    const float *last = nullptr;
    bool uses_act(const W &w) const {
        return (!w.tiled && is_dp4a_type(w.type)) || (w.tiled && (w.type == 8 || w.type == 12));
    }
    void prequant(float *x, int n) {
        if (x != last) {
            quant<<<grid((n + 255) / 256), 256, 0, stream>>>(x, quantbuf, n);
            last = x;
        }
    }
    template <int NB, int LOOPS = 1>
    void dispatch_striped_k_q4k_nb(W w, float *y, int out_rows, cudaStream_t s) {
        constexpr int TPB = NB * 32;
        dim3 g(out_rows / 32, 1, 1);
        if (lanes == 1) { striped_k_q4k_dp4a<NB, 1, LOOPS><<<g, TPB, 0, s>>>(w, quantbuf, y); return; }
        if (lanes == 2) { striped_k_q4k_dp4a<NB, 2, LOOPS><<<g, TPB, 0, s>>>(w, quantbuf, y); return; }
        if (lanes == 3) { striped_k_q4k_dp4a<NB, 3, LOOPS><<<g, TPB, 0, s>>>(w, quantbuf, y); return; }
        if (lanes == 4) { striped_k_q4k_dp4a<NB, 4, LOOPS><<<g, TPB, 0, s>>>(w, quantbuf, y); return; }
        if (lanes == 5) { striped_k_q4k_dp4a<NB, 5, LOOPS><<<g, TPB, 0, s>>>(w, quantbuf, y); return; }
        if (lanes == 7) { striped_k_q4k_dp4a<NB, 7, LOOPS><<<g, TPB, 0, s>>>(w, quantbuf, y); return; }
        if (lanes == 8) { striped_k_q4k_dp4a<NB, 8, LOOPS><<<g, TPB, 0, s>>>(w, quantbuf, y); return; }
        if (lanes == 6) { g.z = 2; striped_k_q4k_dp4a<NB, 3, LOOPS><<<g, TPB, 0, s>>>(w, quantbuf, y); return; }
        if (lanes == 9) { g.z = 3; striped_k_q4k_dp4a<NB, 3, LOOPS><<<g, TPB, 0, s>>>(w, quantbuf, y); return; }
        g.z = lanes;
        striped_k_q4k_dp4a<NB, 1, LOOPS><<<g, TPB, 0, s>>>(w, quantbuf, y);
    }
    void dispatch_striped_k_q4k(W w, float *y, int out_rows, cudaStream_t s) {
        if (w.n == 1536) dispatch_striped_k_q4k_nb<6, 1>(w, y, out_rows, s);
        else if (w.n == 3072) dispatch_striped_k_q4k_nb<12, 1>(w, y, out_rows, s);
        else if (w.n == 4096) dispatch_striped_k_q4k_nb<16, 1>(w, y, out_rows, s);
        else dispatch_striped_k_q4k_nb<12, 4>(w, y, out_rows, s);
    }
    template <int Q, int NB>
    void dispatch_striped_k_nb(W w, float *x, float *y, int out_rows, cudaStream_t s) {
        constexpr int TPB = NB * 32;
        dim3 g(out_rows / 32, 1, 1);
        if (lanes == 1) { striped_k<Q, NB, 1><<<g, TPB, 0, s>>>(w, x, y); return; }
        if (lanes == 2) { striped_k<Q, NB, 2><<<g, TPB, 0, s>>>(w, x, y); return; }
        if (lanes == 3) { striped_k<Q, NB, 3><<<g, TPB, 0, s>>>(w, x, y); return; }
        if (lanes == 4) { striped_k<Q, NB, 4><<<g, TPB, 0, s>>>(w, x, y); return; }
        if (lanes == 5) { striped_k<Q, NB, 5><<<g, TPB, 0, s>>>(w, x, y); return; }
        if (lanes == 7) { striped_k<Q, NB, 7><<<g, TPB, 0, s>>>(w, x, y); return; }
        if (lanes == 8) { striped_k<Q, NB, 8><<<g, TPB, 0, s>>>(w, x, y); return; }
        if (lanes == 6) { g.z = 2; striped_k<Q, NB, 3><<<g, TPB, 0, s>>>(w, x, y); return; }
        if (lanes == 9) { g.z = 3; striped_k<Q, NB, 3><<<g, TPB, 0, s>>>(w, x, y); return; }
        g.z = lanes;
        striped_k<Q, NB, 1><<<g, TPB, 0, s>>>(w, x, y);
    }
    template <int Q>
    void dispatch_striped_k(W w, float *x, float *y, int out_rows, cudaStream_t s) {
        if (w.n == 1536) dispatch_striped_k_nb<Q, 6>(w, x, y, out_rows, s);
        else if (w.n == 3072) dispatch_striped_k_nb<Q, 12>(w, x, y, out_rows, s);
        else dispatch_striped_k_nb<Q, 16>(w, x, y, out_rows, s);
    }
    template <int Q, bool Hot, bool Draft9 = false>
    void dispatch_dense_dp4a(W w, float *y, int lim, cudaStream_t s) {
        dim3 g((lim + 7) / 8, 1, 1);
        if (lanes == 1) { tile_dot32<Q, 1><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
        if (lanes == 2) { tile_dot32<Q, 2><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
        if (lanes == 4) { tile_dot32<Q, 4><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
        if constexpr (Hot) {
            if (lanes == 3) { tile_dot32<Q, 3><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
            if (lanes == 5) { tile_dot32<Q, 5><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
            if (lanes == 7) { tile_dot32<Q, 7><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
            if (lanes == 8) { tile_dot32<Q, 8><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
            if (lanes == 6) { g.z = 2; tile_dot32<Q, 3><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
        } else {
            if (lanes == 8) { g.z = 2; tile_dot32<Q, 4><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
            if (lanes == 6) { g.z = 3; tile_dot32<Q, 2><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
        }
        if constexpr (Draft9) {
            if (lanes == 9) { tile_dot32<Q, 9><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
        } else if constexpr (Hot) {
            if (lanes == 9) { g.z = 3; tile_dot32<Q, 3><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
        }
        g.z = lanes;
        tile_dot32<Q, 1><<<g, 256, 0, s>>>(w, quantbuf, y, lim);
    }
    template <int Q>
    void dispatch_dense_fp(W w, float *x, float *y, int lim, cudaStream_t s) {
        dim3 g((lim + 7) / 8, 1, 1);
        if (lanes == 1) { dense_fp_tile<Q, 1><<<g, 256, 0, s>>>(w, x, y, lim); return; }
        if (lanes == 2) { dense_fp_tile<Q, 2><<<g, 256, 0, s>>>(w, x, y, lim); return; }
        if (lanes == 4) { dense_fp_tile<Q, 4><<<g, 256, 0, s>>>(w, x, y, lim); return; }
        if (lanes == 8) { g.z = 2; dense_fp_tile<Q, 4><<<g, 256, 0, s>>>(w, x, y, lim); return; }
        g.z = lanes;
        dense_fp_tile<Q, 1><<<g, 256, 0, s>>>(w, x, y, lim);
    }
    template <int Q>
    void dispatch_mixed_dense(W w, float *x, float *y, int lim, cudaStream_t s) {
        dim3 g((lim + 7) / 8, 1, 1);
        if (lanes == 2) { mixed_linear_tile<Q, 2><<<g, 256, 0, s>>>(w, x, y, lim); return; }
        if (lanes == 4) { mixed_linear_tile<Q, 4><<<g, 256, 0, s>>>(w, x, y, lim); return; }
        if (lanes == 8) { g.z = 2; mixed_linear_tile<Q, 4><<<g, 256, 0, s>>>(w, x, y, lim); return; }
        g.z = lanes;
        mixed_linear<Q><<<g, 256, 0, s>>>(w, x, y, w.n, nullptr);
    }
    void mm(string name, float *x, float *y, int experts = 0, int rows = 0, cudaStream_t custom_s = nullptr) {
        cudaStream_t s = custom_s ? custom_s : stream;
        W w = wt(name + ".weight");
        if (rows) w.map=draft_map;
        int lim = rows ? rows : w.m;
        int stride = experts == 1 ? 0 : w.n;
        int a = experts ? K : 1, n = experts == 2 ? w.n * K : w.n;
        bool use_act = uses_act(w);
        // Quantize once for all rows before slicing >8 dense rows into <=8-row tiles.
        if (!experts && lanes > 8 && !rows) {
            if (use_act && x != last) {
                quant<<<grid((n + 255) / 256), 256, 0, s>>>(x, quantbuf, n);
                if (!custom_s) last = x;
            }
            int saved_lanes = lanes;
            Act *saved_q = quantbuf;
            const float *saved_last = last;
            int out_pitch = (w.m == V) ? V : P;
            for (int t0 = 0; t0 < saved_lanes; t0 += 8) {
                int cur = min(8, saved_lanes - t0);
                lanes = cur;
                quantbuf = saved_q + t0 * 2048;
                if (use_act) last = x + t0 * P;
                mm(name, x + t0 * P, y + t0 * out_pitch, 0, 0, s);
            }
            lanes = saved_lanes;
            quantbuf = saved_q;
            last = saved_last;
            return;
        }
        if (use_act) {
            if (x != last) {
                quant<<<grid((n + 255) / 256), 256, 0, s>>>(x, quantbuf, n);
                if (!custom_s) last = x;
            }
        } else if (!custom_s) {
            last = nullptr;
        }
        const byte_t **p = experts ? slots + (experts - 1) * K : nullptr;
        if(!experts && w.type==22 && lanes==4 && prefix.rfind("d.blk.",0)==0) {
            draft_iq2s4<4><<<(lim+7)/8,256,0,s>>>(w,quantbuf,y);
            return;
        }
        if(!experts && w.type==22 && lanes==9 && prefix.rfind("d.blk.",0)==0) {
            draft_iq2s4<9><<<(lim+7)/8,256,0,s>>>(w,quantbuf,y);
            return;
        }
        if (w.tiled && w.type == 12) {
            dispatch_striped_k_q4k(w, y, lim, s);
            return;
        }
        if (w.tiled && (w.type==13 || w.type==14)) {
            if (w.type==13) dispatch_striped_k<13>(w, x, y, lim, s);
            else dispatch_striped_k<14>(w, x, y, lim, s);
            return;
        }
        if (w.tiled) {
            int blocks=(lim+7)/8;
            if (lanes==1) striped_q8<1><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==2) striped_q8<2><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==3) striped_q8<3><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==4) striped_q8<4><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==5) striped_q8<5><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==6) striped_q8<6><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==7) striped_q8<7><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==9) striped_q8<9><<<blocks,256,0,s>>>(w,quantbuf,y);
            else striped_q8<8><<<blocks,256,0,s>>>(w,quantbuf,y);
            return;
        }
        if (!experts && w.type==8 && lanes>1) {
            int blocks=(lim+7)/8;
            if (lanes==2) q8_tile<2><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==3) q8_tile<3><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==4) q8_tile<4><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==5) q8_tile<5><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==6) q8_tile<6><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==7) q8_tile<7><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==9) q8_tile<9><<<blocks,256,0,s>>>(w,quantbuf,y);
            else q8_tile<8><<<blocks,256,0,s>>>(w,quantbuf,y);
            return;
        }
        // Dense multi-row tiled dispatch across ALL 30 GGUF formats (zero generic fallback).
        if (!experts) {
            switch (w.type) {
            case 0: dispatch_dense_fp<0>(w, x, y, lim, s); return;
            case 1: dispatch_dense_fp<1>(w, x, y, lim, s); return;
            case 30: dispatch_dense_fp<30>(w, x, y, lim, s); return;
            case 43: dispatch_dense_fp<43>(w, x, y, lim, s); return;
            case 13:
                if (lanes > 1) { dispatch_mixed_dense<13>(w, x, y, lim, s); return; }
                mixed_linear<13><<<dim3((lim+7)/8,1,1),256,0,s>>>(w,x,y,stride,nullptr); return;
            case 14:
                if (lanes > 1) { dispatch_mixed_dense<14>(w, x, y, lim, s); return; }
                mixed_linear<14><<<dim3((lim+7)/8,1,1),256,0,s>>>(w,x,y,stride,nullptr); return;
            case 39:
                if (!classic_mx && lanes > 1) { dispatch_mixed_dense<39>(w, x, y, lim, s); return; }
                if (classic_mx) mixed_linear<39,false><<<dim3((lim+7)/8,1,lanes),256,0,s>>>(w,x,y,stride,nullptr);
                else mixed_linear<39><<<dim3((lim+7)/8,1,lanes),256,0,s>>>(w,x,y,stride,nullptr);
                return;
            case 2: dispatch_dense_dp4a<2,true,true>(w, y, lim, s); return;
            case 22: dispatch_dense_dp4a<22,true,true>(w, y, lim, s); return;
            case 8: dispatch_dense_dp4a<8,true>(w, y, lim, s); return;
            case 10: dispatch_dense_dp4a<10,true>(w, y, lim, s); return;
            case 11: dispatch_dense_dp4a<11,true>(w, y, lim, s); return;
            case 12: dispatch_dense_dp4a<12,true>(w, y, lim, s); return;
            case 16: dispatch_dense_dp4a<16,true>(w, y, lim, s); return;
            case 17: dispatch_dense_dp4a<17,true>(w, y, lim, s); return;
            case 18:
                if (lanes > 1) { dispatch_mixed_dense<18>(w, x, y, lim, s); return; }
                mixed_linear<18><<<dim3((lim+7)/8,1,1),256,0,s>>>(w,x,y,stride,nullptr); return;
            case 21:
                if (lanes > 1) { dispatch_mixed_dense<21>(w, x, y, lim, s); return; }
                mixed_linear<21><<<dim3((lim+7)/8,1,1),256,0,s>>>(w,x,y,stride,nullptr); return;
            case 19: dispatch_dense_dp4a<19,true>(w, y, lim, s); return;
            case 23: dispatch_dense_dp4a<23,true>(w, y, lim, s); return;
            case 29:
                if (lanes > 1) { dispatch_mixed_dense<29>(w, x, y, lim, s); return; }
                mixed_linear<29><<<dim3((lim+7)/8,1,1),256,0,s>>>(w,x,y,stride,nullptr); return;
            case 3: dispatch_dense_dp4a<3,false>(w, y, lim, s); return;
            case 6: dispatch_dense_dp4a<6,false>(w, y, lim, s); return;
            case 7: dispatch_dense_dp4a<7,false>(w, y, lim, s); return;
            case 20: dispatch_dense_dp4a<20,false>(w, y, lim, s); return;
            case 34: dispatch_dense_dp4a<34,false>(w, y, lim, s); return;
            case 35: dispatch_dense_dp4a<35,false>(w, y, lim, s); return;
            case 40: dispatch_dense_dp4a<40,false>(w, y, lim, s); return;
            case 41: dispatch_dense_dp4a<41,false>(w, y, lim, s); return;
            case 42: dispatch_dense_dp4a<42,false>(w, y, lim, s); return;
            case 143: dispatch_dense_dp4a<143,false>(w, y, lim, s); return;
            default:
                generic<<<dim3((lim+7)/8,1,lanes),256,0,s>>>(w,x,y,stride,nullptr); return;
            }
        }
        // Coalesced MoE experts across batched rows (lanes > 1): read shared experts ONCE!
        if (lanes > 1) {
            int is_down = (experts == 2) ? 1 : 0;
            dim3 gg((lim + 7) / 8, lanes * K);
            if (w.type == 39 && !classic_mx) {
                linear_exps_grouped_mx<<<gg, 256, 0, s>>>(w, x, y, is_down, exp_groups);
                return;
            }
            if (w.type == 16 && (w.n == 768 || w.n == 4096)) {
                if (w.n == 768) linear_exps_grouped<16, 24><<<gg, 256, 0, s>>>(w, quantbuf, y, is_down, exp_groups);
                else linear_exps_grouped<16, 128><<<gg, 256, 0, s>>>(w, quantbuf, y, is_down, exp_groups);
                return;
            }
            if (w.type == 17 && (w.n == 768 || w.n == 4096)) {
                if (w.n == 768) linear_exps_grouped<17, 24><<<gg, 256, 0, s>>>(w, quantbuf, y, is_down, exp_groups);
                else linear_exps_grouped<17, 128><<<gg, 256, 0, s>>>(w, quantbuf, y, is_down, exp_groups);
                return;
            }
            if (w.type == 22 && (w.n == 768 || w.n == 4096)) {
                if (w.n == 768) linear_exps_grouped<22, 24><<<gg, 256, 0, s>>>(w, quantbuf, y, is_down, exp_groups);
                else linear_exps_grouped<22, 128><<<gg, 256, 0, s>>>(w, quantbuf, y, is_down, exp_groups);
                return;
            }
            if (w.type == 19 && w.n == 4096) {
                linear_exps_grouped<19, 128><<<gg, 256, 0, s>>>(w, quantbuf, y, is_down, exp_groups);
                return;
            }
#define RUN_G(Q) case Q: linear_exps_grouped<Q><<<gg, 256, 0, s>>>(w, quantbuf, y, is_down, exp_groups); return
            switch (w.type) {
                RUN_G(2); RUN_G(3); RUN_G(6); RUN_G(7); RUN_G(8);
                RUN_G(10); RUN_G(11); RUN_G(12);
                RUN_G(16); RUN_G(17); RUN_G(19); RUN_G(20); RUN_G(22); RUN_G(23);
                RUN_G(34); RUN_G(35); RUN_G(40); RUN_G(41); RUN_G(42); RUN_G(143);
            default: break;
            }
#undef RUN_G
        }
        dim3 grid((lim + 7) / 8, a, lanes);
        if (w.type == 16 && (w.n == 768 || w.n == 4096)) {
            if (w.n == 768) linear<16, 24><<<grid, 256, 0, s>>>(w, x, quantbuf, y, stride, p);
            else linear<16, 128><<<grid, 256, 0, s>>>(w, x, quantbuf, y, stride, p);
            return;
        }
        if (w.type == 17 && (w.n == 768 || w.n == 4096)) {
            if (w.n == 768) linear<17, 24><<<grid, 256, 0, s>>>(w, x, quantbuf, y, stride, p);
            else linear<17, 128><<<grid, 256, 0, s>>>(w, x, quantbuf, y, stride, p);
            return;
        }
        if (w.type == 22 && (w.n == 768 || w.n == 4096)) {
            if (w.n == 768) linear<22, 24><<<grid, 256, 0, s>>>(w, x, quantbuf, y, stride, p);
            else linear<22, 128><<<grid, 256, 0, s>>>(w, x, quantbuf, y, stride, p);
            return;
        }
        if (w.type == 19 && w.n == 4096) {
            linear<19, 128><<<grid, 256, 0, s>>>(w, x, quantbuf, y, stride, p);
            return;
        }
#define RUN(Q)                                                                                               \
    case Q:                                                                                                  \
        linear<Q><<<grid, 256, 0, s>>>(w, x, quantbuf, y, stride, p);                                        \
        break
        switch (w.type) {
        case 18: mixed_linear<18><<<grid,256,0,s>>>(w,x,y,stride,p); break;
        case 21: mixed_linear<21><<<grid,256,0,s>>>(w,x,y,stride,p); break;
        case 29: mixed_linear<29><<<grid,256,0,s>>>(w,x,y,stride,p); break;
        case 39:
            if(classic_mx) mixed_linear<39,false><<<grid,256,0,s>>>(w,x,y,stride,p);
            else mixed_linear<39><<<grid,256,0,s>>>(w,x,y,stride,p);
            break;
        case 14: mixed_linear<14><<<grid,256,0,s>>>(w,x,y,stride,p); break;
        case 13: mixed_linear<13><<<grid,256,0,s>>>(w,x,y,stride,p); break;
            RUN(0); RUN(1); RUN(30); RUN(43);
            RUN(2); RUN(3); RUN(6); RUN(7); RUN(8);
            RUN(10); RUN(11); RUN(12);
            RUN(16); RUN(17); RUN(19); RUN(20); RUN(22); RUN(23);
            RUN(34); RUN(35); RUN(40); RUN(41); RUN(42); RUN(143);
        default:
            generic<<<grid, 256, 0, s>>>(w, x, y, stride, p);
            break;
        }
#undef RUN
    }
    void read(string what, string key, float *out, int pitch=P, bool with_quant=false) {
        norm<<<grid(1), 256, 0, stream>>>(st, f(what + ".weight"), f(key + ".weight"), out, E, 1.e-5f,
                                          nullptr, pitch, with_quant ? quantbuf : nullptr);
        if (with_quant) last = out;
    }
    void write(string key, float *x, float *z = nullptr) {
        auto mix = wt(key + "_mix.weight");
        const float *w = f(key + "_write.weight");
        if (mix.type == 0)
            merge<<<grid(12), 256, 0, stream>>>(st, (const float *)mix.p, w, x, z);
        else if (mix.type == 1)
            merge<<<grid(12), 256, 0, stream>>>(st, (const half *)mix.p, w, x, z);
        else throw runtime_error("unsupported HC mixing precision");
    }
#include "draft_engine.cuh"
    void forward(bool longctx, bool head, bool verify=false) {
        last = nullptr;
        auto T = [&](int i) { return tmp + i * P * lanes; };
        prefix = "";
        auto tok = wt("token_embd.weight");
        if (tok.type == 8)
            embed<<<grid(12), 256, 0, stream>>>(tok, in, st);
        else
            embed_any<<<grid(12), 256, 0, stream>>>(tok, in, st, 3);
        for (int i = 0; i < 40; ++i) {
            prefix = "blk." + to_string(i) + ".";
            Layer &z = l[i];
            bool moe = z.cache.count;
            bool offload=false;
            if (moe) {
                bool need_q0 = uses_act(wt("ffn_gate_inp.weight")) || uses_act(wt("ffn_latent_down.weight"));
                read("hc_moe_read", "ffn_pre_exp_norm", T(0), P, need_q0);
                mm("ffn_gate_inp", T(0), T(1), 0, 0, stream);
                route<<<grid(1), 32, 0, stream>>>(T(1), f("exp_probs_b.bias"), ids, weights);
                W up=wt("ffn_up_exps.weight"),dn=wt("ffn_down_exps.weight");
                offload=split && head && CpuExperts::type_supported(up.type) && CpuExperts::type_supported(dn.type) && z.cache.count<512;
                int cpu_cap = offload ? cpu_cap_for(lanes) : 0;
                if(offload) mm("ffn_latent_down", T(0), T(2));
                if(lanes <= 8) {
                    CU(cudaEventRecord(route_ready, stream));
                    CU(cudaStreamWaitEvent(transfer, route_ready, 0));
                    // One epoch protects the union of this batch from eviction across any bank up to 512 slots.
                    if(z.cache.count<=128)
                        select_batch<128><<<1,128,0,transfer>>>(z.cache,ids,dest,miss,epoch,stats,lanes*K,step,offload,cpu_cap);
                    else
                        select_batch<512><<<1,512,0,transfer>>>(z.cache,ids,dest,miss,epoch,stats,lanes*K,step,offload,cpu_cap);
                    if(offload) {
                        // Publish up to cpu_cap cold unique pairs on a third stream.
                        split_many<<<1,256,0,transfer>>>(ids,dest,lanes*K,cpu_cap,T(2),cpu.device,stats+2);
                        CU(cudaEventRecord(cpu_ready,transfer));
                        CU(cudaStreamWaitEvent(cpu_stream,cpu_ready,0));
                        auto &jobs=cpu.jobs[i];
                        jobs[0]={&cpu,host_expert.at(prefix+"ffn_up_exps.weight"),D,F,up.type,cpu_cap};
                        jobs[1]={&cpu,host_expert.at(prefix+"ffn_down_exps.weight"),F,D,dn.type,cpu_cap};
                        CU(cudaLaunchHostFunc(cpu_stream,CpuExperts::call,&jobs[0]));
                        act_many<<<dim3(F/256,cpu_cap),256,0,cpu_stream>>>(cpu.device);
                        CU(cudaLaunchHostFunc(cpu_stream,CpuExperts::call,&jobs[1]));
                        CU(cudaEventRecord(cpu_done,cpu_stream));
                    }
                    const int a=up.bytes*F, c=dn.bytes*D;
                    if (up.file_backed) {
                        const int count=lanes*K;
                        auto &s=stages[i][lanes-1];
                        s={up.p,dn.p,size_t(a),size_t(c),stage_ids,stage_miss,count,stage_host,&io};
                        CU(cudaMemcpyAsync(stage_ids,ids,count*sizeof(int),cudaMemcpyDeviceToHost,transfer));
                        CU(cudaMemcpyAsync(stage_miss,miss,count*sizeof(int),cudaMemcpyDeviceToHost,transfer));
                        CU(cudaLaunchHostFunc(transfer,gather_experts,&s));
                        fetch<<<grid(8,K),256,0,transfer>>>(z.cache,stage_device,stage_device+count*a,
                                                           a,c,ids,dest,miss,slots,true);
                    } else {
                        fetch<<<grid(8,K),256,0,transfer>>>(z.cache,up.p,dn.p,a,c,ids,dest,miss,slots);
                    }
                    CU(cudaEventRecord(experts_ready, transfer));
                }
                if(!offload) mm("ffn_latent_down", T(0), T(2));
            }
            last = nullptr;
            if (z.state) {
                bool need_q = uses_act(wt("attn_q.weight")) || uses_act(wt("attn_k.weight")) ||
                              uses_act(wt("attn_v.weight")) || uses_act(wt("attn_gate.weight")) ||
                              uses_act(wt("ssm_alpha.weight")) || uses_act(wt("ssm_beta.weight"));
                read("hc_attn_read", "attn_norm", T(3), P, need_q);
                CU(cudaEventRecord(aux_fork, stream));
                CU(cudaStreamWaitEvent(aux, aux_fork, 0));
                mm("attn_q", T(3), T(4), 0, 0, stream);
                mm("attn_v", T(3), T(4) + 12288, 0, 0, stream);
                mm("ssm_alpha", T(3), T(6), 0, 0, aux);
                mm("ssm_beta", T(3), T(7), 0, 0, aux);
                mm("attn_k", T(3), T(4) + 3072, 0, 0, aux);
                mm("attn_gate", T(3), T(5), 0, 0, aux);
                CU(cudaEventRecord(aux_join, aux));
                CU(cudaStreamWaitEvent(stream, aux_join, 0));
                last = need_q ? T(3) : nullptr;
                // Fused conv + L2 + DeltaNet keeps hist, q/k norms, and state in registers.
                if (lanes == 1) {
                    conv_l2<<<132, 128, 0, stream>>>(T(4), z.hist, f("ssm_conv1d.weight"), verify ? z.branch : z.hist);
                    gdp<<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4), T(6), T(7),
                        f("ssm_a.weight"), f("ssm_dt.bias"), T(8), verify ? z.branch + HIST : z.state);
                } else {
                    if (lanes == 2) conv_l2_batch<2><<<132, 128, 0, stream>>>(T(4), z.hist, f("ssm_conv1d.weight"), z.branch, verify);
                    else if (lanes == 3) conv_l2_batch<3><<<132, 128, 0, stream>>>(T(4), z.hist, f("ssm_conv1d.weight"), z.branch, verify);
                    else if (lanes == 4) conv_l2_batch<4><<<132, 128, 0, stream>>>(T(4), z.hist, f("ssm_conv1d.weight"), z.branch, verify);
                    else if (lanes == 5) conv_l2_batch<5><<<132, 128, 0, stream>>>(T(4), z.hist, f("ssm_conv1d.weight"), z.branch, verify);
                    else if (lanes == 6) conv_l2_batch<6><<<132, 128, 0, stream>>>(T(4), z.hist, f("ssm_conv1d.weight"), z.branch, verify);
                    else if (lanes == 7) conv_l2_batch<7><<<132, 128, 0, stream>>>(T(4), z.hist, f("ssm_conv1d.weight"), z.branch, verify);
                    else if (lanes == 8) conv_l2_batch<8><<<132, 128, 0, stream>>>(T(4), z.hist, f("ssm_conv1d.weight"), z.branch, verify);
                    else {
                        for (int t0 = 0; t0 < lanes; t0 += 8) {
                            int cur = min(8, lanes - t0);
                            if (cur == 8) conv_l2_batch<8><<<132, 128, 0, stream>>>(T(4) + t0 * P, z.hist, f("ssm_conv1d.weight"), z.branch, false);
                            else if (cur == 4) conv_l2_batch<4><<<132, 128, 0, stream>>>(T(4) + t0 * P, z.hist, f("ssm_conv1d.weight"), z.branch, false);
                            else conv_l2_batch<1><<<132, 128, 0, stream>>>(T(4) + t0 * P, z.hist, f("ssm_conv1d.weight"), z.branch, false);
                        }
                    }
                    if (lanes == 2) gdp_batch<2><<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4), T(6), T(7), f("ssm_a.weight"), f("ssm_dt.bias"), T(8), z.branch, verify);
                    else if (lanes == 3) gdp_batch<3><<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4), T(6), T(7), f("ssm_a.weight"), f("ssm_dt.bias"), T(8), z.branch, verify);
                    else if (lanes == 4) gdp_batch<4><<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4), T(6), T(7), f("ssm_a.weight"), f("ssm_dt.bias"), T(8), z.branch, verify);
                    else if (lanes == 5) gdp_batch<5><<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4), T(6), T(7), f("ssm_a.weight"), f("ssm_dt.bias"), T(8), z.branch, verify);
                    else if (lanes == 6) gdp_batch<6><<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4), T(6), T(7), f("ssm_a.weight"), f("ssm_dt.bias"), T(8), z.branch, verify);
                    else if (lanes == 7) gdp_batch<7><<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4), T(6), T(7), f("ssm_a.weight"), f("ssm_dt.bias"), T(8), z.branch, verify);
                    else if (lanes == 8) gdp_batch<8><<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4), T(6), T(7), f("ssm_a.weight"), f("ssm_dt.bias"), T(8), z.branch, verify);
                    else {
                        for (int t0 = 0; t0 < lanes; t0 += 8) {
                            int cur = min(8, lanes - t0);
                            if (cur == 8) gdp_batch<8><<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4) + t0 * P, T(6) + t0 * P, T(7) + t0 * P, f("ssm_a.weight"), f("ssm_dt.bias"), T(8) + t0 * P, z.branch, false);
                            else if (cur == 4) gdp_batch<4><<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4) + t0 * P, T(6) + t0 * P, T(7) + t0 * P, f("ssm_a.weight"), f("ssm_dt.bias"), T(8) + t0 * P, z.branch, false);
                            else gdp_batch<1><<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4) + t0 * P, T(6) + t0 * P, T(7) + t0 * P, f("ssm_a.weight"), f("ssm_dt.bias"), T(8) + t0 * P, z.branch, false);
                        }
                    }
                }
                gated<<<grid(24), 64, 0, stream>>>(T(8), T(5), f("ssm_norm.weight"));
            } else {
                bool need_q = uses_act(wt("attn_q.weight")) || uses_act(wt("attn_k.weight")) ||
                              uses_act(wt("attn_v.weight")) || uses_act(wt("indexer.attn_k.weight"));
                read("hc_attn_read", "attn_norm", T(3), P, need_q);
                CU(cudaEventRecord(aux_fork, stream));
                CU(cudaStreamWaitEvent(aux, aux_fork, 0));
                mm("attn_q", T(3), T(4), 0, 0, stream);
                mm("attn_k", T(3), T(5), 0, 0, aux);
                mm("attn_v", T(3), T(6), 0, 0, aux);
                mm("indexer.attn_k", T(3), T(7), 0, 0, aux);
                CU(cudaEventRecord(aux_join, aux));
                CU(cudaStreamWaitEvent(stream, aux_join, 0));
                last = need_q ? T(3) : nullptr;
                norm<<<grid(1), 128, 0, stream>>>(T(7), nullptr, f("indexer.k_norm.weight"), T(9), 128, 1e-6f,
                                            f("indexer.k_norm.bias"));
                append<<<grid(1), 256, 0, stream>>>(z.kv, T(5), T(6), T(9), step);
                if (longctx) {
                    norm<<<grid(1), 256, 0, stream>>>(T(3), nullptr, f("indexer.q_norm.weight"), T(9), E, 1e-6f,
                                                f("indexer.q_norm.bias"));
                    mm("indexer.attn_q_b", T(9), T(10));
                    mm("indexer.proj", T(3), T(11));
                    score<<<grid(256), 256, 0, stream>>>(z.kv, T(10), T(11), scorebuf, step, ctx);
                    shortlist<<<grid(1), 1024, 0, stream>>>(scorebuf, idx, step, ctx);
                }
                attend<<<grid(16), 256, 0, stream>>>(z.kv, T(4), T(8), longctx ? idx : nullptr, step);
            }
            mm("attn_output", T(8), T(9));
            write("hc_attn", T(9));
            if (model.count(prefix + "ffn_norm.weight")) {
                string tag = moe ? "_shexp" : "";
                bool overlap_shexp = moe && !uses_act(wt("ffn_up_shexp.weight")) && !uses_act(wt("ffn_down_shexp.weight"));
                bool q_ffn_up = !overlap_shexp && uses_act(wt("ffn_up" + tag + ".weight"));
                read("hc_ffn_read", "ffn_norm", T(3), P, q_ffn_up);
                if (overlap_shexp) {
                    CU(cudaEventRecord(aux_fork, stream));
                    CU(cudaStreamWaitEvent(aux, aux_fork, 0));
                    mm("ffn_up_shexp", T(3), T(4), 0, 0, aux);
                    act<<<grid(wt("ffn_up_shexp.weight").m / 256), 256, 0, aux>>>(T(4));
                    mm("ffn_down_shexp", T(4), T(5), 0, 0, aux);
                    CU(cudaEventRecord(aux_join, aux));
                    last = nullptr;
                } else {
                    mm("ffn_up" + tag, T(3), T(4));
                    bool q_ffn_dn = uses_act(wt("ffn_down" + tag + ".weight"));
                    int nact = wt("ffn_up" + tag + ".weight").m / 256;
                    if (q_ffn_dn) {
                        act_quant<<<grid(nact), 256, 0, stream>>>(T(4), quantbuf);
                        last = T(4);
                    } else {
                        act<<<grid(nact), 256, 0, stream>>>(T(4));
                    }
                    mm("ffn_down" + tag, T(4), T(5));
                }
                if (moe) {
                    if (lanes <= 8) {
                        CU(cudaStreamWaitEvent(stream, experts_ready, 0));
                        if (lanes > 1)
                            build_exp_groups<<<1, 128, 0, stream>>>(slots, lanes, exp_groups);
                        mm("ffn_up_exps", T(2), T(6), 1);
                        if (uses_act(wt("ffn_down_exps.weight"))) {
                            act_quant<<<grid(160), 256, 0, stream>>>(T(6), quantbuf);
                            last = T(6);
                        } else {
                            act<<<grid(160), 256, 0, stream>>>(T(6));
                        }
                        mm("ffn_down_exps", T(6), T(7), 2);
                        if(offload) {
                            int cpu_cap = cpu_cap_for(lanes);
                            CU(cudaStreamWaitEvent(stream,cpu_done,0));
                            join_many<<<dim3(D/256,cpu_cap),256,0,stream>>>(cpu.device,T(7));
                        }
                    } else {
                        // Wide prefill (16/32 rows): sub-chunk MoE cache select/fetch/compute in width_max slices
                        // so dense/attention/SSM/shexp/latent weights stay fused at 16/32-row reuse!
                        W up=wt("ffn_up_exps.weight"), dn=wt("ffn_down_exps.weight");
                        const int a=up.bytes*F, c=dn.bytes*D;
                        const int moe_chunk = min(8, width_max);
                        int saved_lanes = lanes;
                        int *saved_ids=ids, *saved_dest=dest, *saved_miss=miss, *saved_step=step;
                        const byte_t **saved_slots=slots;
                        Act *saved_q=quantbuf;
                        bool dn_act = uses_act(dn);
                        for (int t0 = 0; t0 < saved_lanes; t0 += moe_chunk) {
                            int cur = min(moe_chunk, saved_lanes - t0);
                            lanes = cur;
                            ids = saved_ids + t0 * K;
                            dest = saved_dest + t0 * K;
                            miss = saved_miss + t0 * K;
                            step = saved_step + t0;
                            slots = saved_slots + t0 * 2 * K;
                            quantbuf = saved_q + t0 * 2048;
                            CU(cudaEventRecord(route_ready, stream));
                            CU(cudaStreamWaitEvent(transfer, route_ready, 0));
                            // Attention writes all rows before these MoE slices run. Retire
                            // KV loans for the entire graph, even in its first slice.
                            const int *last_slice = saved_step + saved_lanes - cur;
                            if(z.cache.count<=128)
                                select_batch<128><<<1,128,0,transfer>>>(z.cache,ids,dest,miss,epoch,stats,cur*K,last_slice,false,0);
                            else
                                select_batch<512><<<1,512,0,transfer>>>(z.cache,ids,dest,miss,epoch,stats,cur*K,last_slice,false,0);
                            if (up.file_backed) {
                                int count = cur * K;
                                auto &st_s = stages[i][cur - 1];
                                st_s = {up.p, dn.p, size_t(a), size_t(c), stage_ids, stage_miss, count, stage_host, &io};
                                CU(cudaMemcpyAsync(stage_ids, ids, count * sizeof(int), cudaMemcpyDeviceToHost, transfer));
                                CU(cudaMemcpyAsync(stage_miss, miss, count * sizeof(int), cudaMemcpyDeviceToHost, transfer));
                                CU(cudaLaunchHostFunc(transfer, gather_experts, &st_s));
                                fetch<<<dim3(8, K, cur), 256, 0, transfer>>>(z.cache, stage_device, stage_device + count * a,
                                                                             a, c, ids, dest, miss, slots, true);
                            } else {
                                fetch<<<dim3(8, K, cur), 256, 0, transfer>>>(z.cache, up.p, dn.p, a, c, ids, dest, miss, slots);
                            }
                            CU(cudaEventRecord(experts_ready, transfer));
                            CU(cudaStreamWaitEvent(stream, experts_ready, 0));
                            if (cur > 1)
                                build_exp_groups<<<1, 128, 0, stream>>>(slots, cur, exp_groups);
                            float *x_lat = tmp + 2 * P * saved_lanes + t0 * P;
                            float *y_up = tmp + 6 * P * saved_lanes + t0 * P;
                            float *y_dn = tmp + 7 * P * saved_lanes + t0 * P;
                            last = nullptr;
                            mm("ffn_up_exps", x_lat, y_up, 1);
                            if (dn_act) {
                                act_quant<<<dim3(160, 1, cur), 256, 0, stream>>>(y_up, quantbuf);
                                last = y_up;
                            } else {
                                act<<<dim3(160, 1, cur), 256, 0, stream>>>(y_up);
                            }
                            mm("ffn_down_exps", y_up, y_dn, 2);
                        }
                        lanes = saved_lanes;
                        ids=saved_ids; dest=saved_dest; miss=saved_miss; step=saved_step;
                        slots=saved_slots; quantbuf=saved_q;
                        last = nullptr;
                    }
                    bool q_lat_up = uses_act(wt("ffn_latent_up.weight"));
                    reduce_norm_quant<<<dim3(1, 1, lanes), 256, 0, stream>>>(
                        T(7), weights, f("ffn_routed_norm.weight"), T(9), q_lat_up ? quantbuf : nullptr);
                    last = q_lat_up ? T(9) : nullptr;
                    mm("ffn_latent_up", T(9), T(10));
                }
                if (overlap_shexp)
                    CU(cudaStreamWaitEvent(stream, aux_join, 0));
                write("hc_ffn", T(5), moe ? T(10) : nullptr);
            }
            if (draft && (i == 0 || i == 10 || i == 19 || i == 29 || i == 39)) {
                prefix = "";
                read("hc_head_read", "output_norm", taps + E * ((i + 1) / 10), 5*E);
            }
        }
        if (draft && !verify) inject_prefix(lanes);
        last = nullptr;
        if (head) {
            prefix = "";
            read("hc_head_read", "output_norm", T(0));
            mm("output", T(0), T(1));
            if(draft) shortlist_draft<<<grid(EXTRA/32),256,0,stream>>>(T(1),draft_map);
            top<<<grid(1024), 256, 0, stream>>>(T(1), answer, T(6), V);
            top<<<grid(1), 1024, 0, stream>>>(T(6), answer + 1024, nullptr, 1024);
        }
    }
#include "batch.cuh"
    int run(int id, int head) {
        if (pending) throw runtime_error("verification awaiting commit");
        if (pos >= ctx || id < 0 || id >= V)
            throw runtime_error("context exhausted or invalid token");
        bool lg = pos >= 2048;
        auto &g = graphs[lg][head != 0];
        if (!g) {
            CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            forward(lg, head);
            cudaGraph_t graph;
            CU(cudaStreamEndCapture(stream, &graph));
            auto result = cudaGraphInstantiate(&g, graph, 0);
            CU(cudaGraphDestroy(graph));
            CU(result);
        }
        ++clock;
        CU(cudaMemcpyAsync(epoch, &clock, sizeof(int), cudaMemcpyHostToDevice, stream));
        CU(cudaMemcpyAsync(in, &id, sizeof(int), cudaMemcpyHostToDevice, stream));
        CU(cudaMemcpyAsync(step, &pos, sizeof(int), cudaMemcpyHostToDevice, stream));
        CU(cudaGraphLaunch(g, stream));
        int *ret=host_ids;
        if (head)
            CU(cudaMemcpyAsync(ret, answer, 1025*sizeof(int), cudaMemcpyDeviceToHost, stream));
        wait_target();
        pos++;
        if (head && (ret[1024] < 0 || ret[1024] >= 1024 || ret[ret[1024]] < 0 || ret[ret[1024]] >= V))
            throw runtime_error("invalid LM head result");
        return head ? ret[ret[1024]] : 0;
    }
    void sample_filter(int rows, float temp, float min_p, int need_sum,
                       int *counts, float *sums, int *ids_out, float *vals_out) {
        if (rows < 1 || rows > B || !(temp > 0.f) || !(min_p > 0.f) || min_p > 1.f)
            throw runtime_error("invalid sample_filter request");
        CU(cudaMemsetAsync(sample_counts, 0, rows * sizeof(int), stream));
        if (need_sum)
            CU(cudaMemsetAsync(sample_sums, 0, rows * sizeof(float), stream));
        filter_minp<<<dim3(256, rows), 256, 0, stream>>>(
            tmp + size_t(rows) * P, answer, 1.f / temp, logf(min_p), need_sum,
            sample_counts, sample_sums, sample_ids, sample_vals);
        CU(cudaMemcpyAsync(host_sample->counts, sample_counts, rows * sizeof(int), cudaMemcpyDeviceToHost, stream));
        if (need_sum)
            CU(cudaMemcpyAsync(host_sample->sums, sample_sums, rows * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CU(cudaMemcpyAsync(host_sample->ids, sample_ids, rows * SAMPLE_CAP * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CU(cudaMemcpyAsync(host_sample->vals, sample_vals, rows * SAMPLE_CAP * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CU(cudaStreamSynchronize(stream));
        memcpy(counts, host_sample->counts, rows * sizeof(int));
        if (need_sum && sums) memcpy(sums, host_sample->sums, rows * sizeof(float));
        memcpy(ids_out, host_sample->ids, rows * SAMPLE_CAP * sizeof(int));
        memcpy(vals_out, host_sample->vals, rows * SAMPLE_CAP * sizeof(float));
    }
    int snapshot(int slot) {
        if (slot < 0 || slot >= MAX_SNAPS || pending || pos <= 0)
            throw runtime_error("invalid prefix snapshot request");
        CU(cudaStreamSynchronize(stream));
        PrefixSnap &s = snaps[slot];
        int ssm_layers = 0;
        for (const auto &z : l) if (z.state) ++ssm_layers;
        s.ssm.resize(size_t(ssm_layers) * (HIST + STATE));
        size_t off = 0;
        for (const auto &z : l) {
            if (!z.state) continue;
            CU(cudaMemcpy(s.ssm.data() + off, z.hist, HIST * sizeof(float), cudaMemcpyDeviceToHost));
            off += HIST;
            CU(cudaMemcpy(s.ssm.data() + off, z.state, STATE * sizeof(float), cudaMemcpyDeviceToHost));
            off += STATE;
        }
        if (draft) {
            size_t rows = size_t(min(pos, 4096));
            s.dkv_swa.resize(4 * rows * 2048);
            for (int i = 0; i < 4; ++i)
                CU(cudaMemcpy(s.dkv_swa.data() + size_t(i) * rows * 2048, dkv[i],
                              rows * 2048 * sizeof(half), cudaMemcpyDeviceToHost));
            s.dmap.resize(EXTRA);
            CU(cudaMemcpy(s.dmap.data(), draft_map, EXTRA * sizeof(int), cudaMemcpyDeviceToHost));
        }
        s.pos = pos;
        s.valid = true;
        return pos;
    }
    int restore(int slot) {
        if (slot < 0 || slot >= MAX_SNAPS || !snaps[slot].valid)
            throw runtime_error("prefix snapshot unavailable");
        CU(cudaStreamSynchronize(stream));
        CU(cudaStreamSynchronize(transfer));
        const PrefixSnap &s = snaps[slot];
        size_t off = 0;
        for (auto &z : l) {
            if (!z.state) continue;
            CU(cudaMemcpy(z.hist, s.ssm.data() + off, HIST * sizeof(float), cudaMemcpyHostToDevice));
            off += HIST;
            CU(cudaMemcpy(z.state, s.ssm.data() + off, STATE * sizeof(float), cudaMemcpyHostToDevice));
            off += STATE;
        }
        if (draft) {
            size_t rows = size_t(min(s.pos, 4096));
            for (int i = 0; i < 4; ++i)
                CU(cudaMemcpy(dkv[i], s.dkv_swa.data() + size_t(i) * rows * 2048,
                              rows * 2048 * sizeof(half), cudaMemcpyHostToDevice));
            if (s.dmap.size() == EXTRA)
                CU(cudaMemcpy(draft_map, s.dmap.data(), EXTRA * sizeof(int), cudaMemcpyHostToDevice));
        }
        pos = s.pos;
        pending = 0;
        int prev = max(0, pos - 1);
        CU(cudaMemcpy(step, &prev, sizeof(int), cudaMemcpyHostToDevice));
        CU(cudaMemset(stats, 0, 3 * sizeof(int)));
        // Invalidate any deeper snapshot whose append-only KV tail will be overwritten.
        for (int k = 0; k < MAX_SNAPS; ++k) {
            if (k != slot && snaps[k].valid && snaps[k].pos > pos)
                snaps[k].valid = false;
        }
        if (clock > (1 << 28)) {
            clock = 0;
            for (auto &z : l) {
                if (z.cache.reuse) CU(cudaMemset(z.cache.reuse, 0, 512 * sizeof(int)));
                if (z.cache.count) CU(cudaMemset(z.cache.age, 0, z.cache.count * sizeof(int)));
            }
        }
        CU(cudaDeviceSynchronize());
        return pos;
    }
    void reset() {
        pos = pending = clock = 0;
        for (auto &s : snaps) s.valid = false;
        CU(cudaMemset(stats, 0, 3*sizeof(int)));
        for (auto &z : l) {
            if (z.state) {
                CU(cudaMemset(z.state, 0, 24 * 64 * 128 * sizeof(float)));
                CU(cudaMemset(z.hist, 0, 3 * C * sizeof(float)));
            }
            if (z.cache.reuse) CU(cudaMemset(z.cache.reuse,0,512*sizeof(int)));
            if (z.cache.count)
                CU(cudaMemset(z.cache.age, 0, z.cache.count * sizeof(int)));
        }
        CU(cudaDeviceSynchronize());
    }
};
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
static thread_local string error;
#define TRY(...)                                                                                             \
    try {                                                                                                    \
        __VA_ARGS__;                                                                                         \
    } catch (const exception &e) {                                                                           \
        error = e.what();                                                                                    \
        return -1;                                                                                           \
    }
API const char *nc_error() { return error.c_str(); }
API Engine *nc_open() { return new Engine; }
API void nc_close(Engine *p) { delete p; }
API int nc_add(Engine *p, const char *k, int ty, int n, int m, const void *data, size_t size, int expert) {
    TRY(p->add(k, ty, n, m, data, size, expert); return 0)
}
// The caller owns the read-only file mapping until nc_close has returned.
API int nc_add_file_expert(Engine *p, const char *k, int ty, int n, int m, const void *data, size_t size) {
    TRY(p->add(k,ty,n,m,data,size,true,true); return 0)
}
API size_t nc_cache(Engine *p) { return p->cache_bytes; }
API int nc_logits(Engine *p, float *out) {
    TRY(CU(cudaMemcpy(out, p->tmp + 65536, V * sizeof(float), cudaMemcpyDeviceToHost)); return 0)
}
API int nc_logits_row(Engine *p, int rows, int row, float *out) {
    if (rows < 1 || rows > B || row < 0 || row >= rows) return -1;
    TRY(CU(cudaMemcpy(out, p->tmp + size_t(rows) * P + size_t(row) * V, V * sizeof(float), cudaMemcpyDeviceToHost)); return 0)
}
API int nc_sample_filter(Engine *p, int rows, float temp, float min_p, int need_sum,
                         int *counts, float *sums, int *ids_out, float *vals_out) {
    TRY(p->sample_filter(rows, temp, min_p, need_sum, counts, sums, ids_out, vals_out); return 0)
}
API int nc_nano_abi() {return 1;}
API int nc_max_draft() { return MAX_DRAFT; }
API int nc_width(Engine *p) { return p->width_max; }
API int nc_prefill_max(Engine *p) { return p->prefill_max; }
API int nc_verify_max(Engine *p) { return p->verify_max; }
API int nc_pos(Engine *p) { return p->pos; }
API int nc_snapshot(Engine *p, int slot) { TRY(return p->snapshot(slot)) }
API int nc_restore(Engine *p, int slot) { TRY(return p->restore(slot)) }
API int nc_spare(Engine *p,size_t *bytes) {
    int count=0;
    *bytes=0;
    for(const auto &slot:p->spare_sizes) if(p->pos<slot.first) {
        count++;
        *bytes+=slot.second;
    }
    return count;
}
API int nc_io_readers(Engine *p) {return p->stage_stride ? int(p->io.workers.size())+1 : 0;}
API int nc_slots(Engine *p) { return p->actual_slots; }
API int nc_cpu_mode(Engine *p,int n) { TRY(return p->cpu_mode(n)) }
API int nc_cpu_count(Engine *p) {
    int v=0;
    TRY(CU(cudaMemcpy(&v,p->stats+2,sizeof(v),cudaMemcpyDeviceToHost));return v)
}
API int nc_layout(Engine *p,const int *priority) {
    if(p->routed) return -1;
    for(int i=0;i<40;i++) p->layout[i]=max(0,min(10000,priority[i]));
    return 0;
}
API int nc_usage(Engine *p,int *out) {
    TRY(CU(cudaMemcpy(out,p->stats+3,80*sizeof(int),cudaMemcpyDeviceToHost));return 0)
}
API int nc_stats(Engine *p, int *out) {
    TRY(CU(cudaMemcpy(out, p->stats, 2*sizeof(int), cudaMemcpyDeviceToHost)); return 0)
}
API int nc_batch(Engine *p, int *input, int n, int verify, int *best, float *logits) {
    TRY(p->batch(input, n, verify, best, logits); return 0)
}
API int nc_commit(Engine *p, int n) { TRY(p->commit(n); return 0) }
API int nc_plan(Engine *p, int ctx, size_t size, int df) { TRY(p->plan(ctx, size, df); return 0) }
API int nc_predict(Engine *p,int anchor,int *out,int n) { TRY(return p->propose(anchor,out,n,true)) }
API int nc_propose(Engine *p, int anchor, int *out, int n) { TRY(p->propose(anchor, out, n); return n) }
API int nc_draft(Engine *p, int anchor, int *out) { TRY(p->propose(anchor, out, 3); return 3) }
API int nc_init(Engine *p, int n) { TRY(p->init(n); return 0) }
API int nc_run(Engine *p, int id, int head){TRY(return p -> run(id, head))}
#ifdef WIZZA_NEMO_TEST
__global__ void inspect_blocks(int ty,int bytes,const byte_t *src,float *out) {
    int j=blockIdx.x, i=threadIdx.x, n=width(ty);
    if(i<n) out[j*n+i]=coefficient(ty,src+bytes*j,i,n);
}
API int nc_decode_probe(int ty,int bytes,void *data,float *out) {
    TRY(Engine e;
        auto src=e.alloc<byte_t>(bytes*32);
        auto dest=e.alloc<float>(256*32,0);
        CU(cudaMemcpy(src,data,bytes*32,cudaMemcpyHostToDevice));
        inspect_blocks<<<32,256>>>(ty,bytes,src,dest);
        CU(cudaMemcpy(out,dest,256*32*sizeof(float),cudaMemcpyDeviceToHost));
        return 0)
}
API int nc_rank_probe(float *data,int *out) {
    TRY(Engine e;
        auto logits=e.alloc<float>(V*2);
        auto a=e.alloc<Key>(V/16);
        auto b=e.alloc<Key>(V/512);
        auto ids=e.alloc<int>(64);
        CU(cudaMemcpy(logits,data,V*2*sizeof(float),cudaMemcpyHostToDevice));
        draft_rank<true,V><<<dim3(V/1024,2),128>>>(logits,nullptr,a,nullptr);
        draft_rank<false,V/32><<<dim3(V/32768,2),128>>>(nullptr,a,b,nullptr);
        draft_rank<false,V/1024><<<dim3(1,2),128>>>(nullptr,b,nullptr,ids);
        CU(cudaMemcpy(out,ids,64*sizeof(int),cudaMemcpyDeviceToHost));
        return 0)
}
API int nc_reference_mm(int ty, int n, int m, void *w, int bytes, float *x, float *y) {
    TRY(Engine e; e.space=SIZE_MAX; CU(cudaStreamCreate(&e.stream));
        e.add("d.reference.weight",ty,n,m,w,bytes,false);
        auto a=e.alloc<float>(n); auto b=e.alloc<float>(m);
        CU(cudaMemcpy(a,x,n*4,cudaMemcpyHostToDevice));
        generic<<<(m+7)/8,256,0,e.stream>>>(e.wt("d.reference.weight"),a,b,n,nullptr);
        CU(cudaStreamSynchronize(e.stream));
        CU(cudaMemcpy(y,b,m*4,cudaMemcpyDeviceToHost)); return 0)
}
API int nc_reuse_probe(int policy,int count,int n,int rounds,const int *input,int *out) {
    if(n<1 || n>80 || count<n || count>128 || rounds<1 || rounds>256) return -1;
    for(int i=0;i<n*rounds;i++) if(input[i]<0 || input[i]>=512) return -1;
    TRY(Engine e;
        Bank b;
        b.keys=e.alloc<int>(count,255);
        b.age=e.alloc<int>(count);
        b.count=count;
        if(policy) b.reuse=e.alloc<int>(512);
        b.pool=nullptr;
        auto stats=e.alloc<int>(2);
        auto ids=e.alloc<int>(n*rounds);
        auto epoch=e.alloc<int>(1);
        int stride=2*n+count;
        auto result=e.alloc<int>(rounds*stride);
        CU(cudaMemcpy(ids,input,n*rounds*sizeof(int),cudaMemcpyHostToDevice));
        for(int t=0;t<rounds;t++) {
            int now=t+1;
            int *p=result+t*stride;
            CU(cudaMemcpy(epoch,&now,sizeof(int),cudaMemcpyHostToDevice));
            select_batch<128><<<1,128>>>(b,ids+t*n,p,p+n,epoch,stats,n,nullptr,policy==2);
            CU(cudaMemcpy(p+2*n,b.keys,count*sizeof(int),cudaMemcpyDeviceToDevice));
        }
        CU(cudaMemcpy(out,result,rounds*stride*sizeof(int),cudaMemcpyDeviceToHost));
        return 0)
}

API int nc_cache_probe(int count,int n,int rounds,const int *input,int *out) {
    return nc_reuse_probe(0,count,n,rounds,input,out);
}

// Exhaust all grid/sign pairs used by the IQ2_XXS dot product.
__global__ void check_signs(int *fail) {
    int i=blockIdx.x;
    unsigned long long mask=sign_lanes(threadIdx.x);
    unsigned long long grid=iq2xxs_grid[i];
    for(int j=0;j<2;j++) {
        unsigned m=unsigned(mask>>(32*j)),w=unsigned(grid>>(32*j))^m;
        if((w+(m&0x01010101u))!=__vsub4(w,m)) atomicExch(fail,1);
    }
}

// Force the fixed bank to fill, borrow all extra slots, then shrink and
// re-expose them as in an uncommitted speculative suffix and a reset.
// A guard checks that no fetch writes over an occupied KV row.
API int nc_spare_probe(int width) {
    if(width!=1 && width!=2 && width!=3 && width!=4 && width!=8) return -1;
    TRY(Engine e;
        auto fail=e.alloc<int>(1);
        check_signs<<<256,128>>>(fail);
        int bad=0;
        CU(cudaMemcpy(&bad,fail,sizeof(int),cudaMemcpyDeviceToHost));
        if(bad) return -7;
        int n=width*K;
        int extra=min(n,128-n);
        int count=n+extra;
        Bank b;
        b.keys=e.alloc<int>(count,255);
        b.age=e.alloc<int>(count);
        b.count=count;
        b.fixed=n;
        b.reuse=e.alloc<int>(512);
        b.pool=e.alloc<byte_t>(n*32);
        auto tail=e.alloc<byte_t>(extra*32);
        auto meta=e.alloc<Spare>(extra);
        b.spare=meta;
        vector<Spare> host(extra);
        for(int i=0;i<extra;i++) host[i]={tail+i*32,100+i};
        CU(cudaMemcpy(meta,host.data(),sizeof(Spare)*extra,cudaMemcpyHostToDevice));
        auto ids=e.alloc<int>(n);
        auto dest=e.alloc<int>(n);
        auto miss=e.alloc<int>(n);
        auto stats=e.alloc<int>(2);
        auto epoch=e.alloc<int>(1);
        auto step=e.alloc<int>(32);
        auto slots=e.alloc<const byte_t*>(n*2);
        auto up=e.alloc<byte_t>(512*16);
        auto dn=e.alloc<byte_t>(512*16);
        vector<byte_t> source(512*16);
        for(int i=0;i<512*16;i++) source[i]=byte_t(i/16);
        CU(cudaMemcpy(up,source.data(),source.size(),cudaMemcpyHostToDevice));
        for(auto &v:source) v^=255;
        CU(cudaMemcpy(dn,source.data(),source.size(),cudaMemcpyHostToDevice));
        int ends[]={95,100,101,100,100+extra/2,100+extra,100+extra+1,100,98};
        int changes[]={0,1,1,0,1,0,1,0,1};
        int used=0;
        for(int t=0;t<9;t++) {
            int now=t+1;
            int pos=ends[t]-width;
            int blocked=max(0,min(extra,ends[t]-100));
            CU(cudaMemset(tail,0xcd,blocked*32));
            vector<int> h(n);
            for(int i=0;i<n;i++) h[i]=i+n*changes[t];
            CU(cudaMemcpy(ids,h.data(),n*sizeof(int),cudaMemcpyHostToDevice));
            CU(cudaMemcpy(epoch,&now,sizeof(int),cudaMemcpyHostToDevice));
            // Simulate the first slice of a wide prefill whose later KV rows
            // are already live. Exercise ordinary verification on alternate calls.
            int rows = t%2 ? width : 32;
            int positions[32];
            for(int i=0;i<rows;++i) positions[i]=pos+width-rows+i;
            CU(cudaMemcpy(step,positions,rows*sizeof(int),cudaMemcpyHostToDevice));
            select_batch<128><<<1,128>>>(b,ids,dest,miss,epoch,stats,n,step+rows-width);
            fetch<<<dim3(8,K,width),256>>>(b,up,dn,16,16,ids,dest,miss,slots);
            vector<int> which(n);
            vector<byte_t> data(count*32);
            vector<const byte_t*> got(2*n);
            CU(cudaMemcpy(got.data(),slots,2*n*sizeof(byte_t*),cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(which.data(),dest,n*sizeof(int),cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(data.data(),b.pool,n*32,cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(data.data()+n*32,tail,extra*32,cudaMemcpyDeviceToHost));
            for(int i=0;i<blocked*32;i++) if(data[n*32+i]!=0xcd) return -2;
            for(int i=0;i<n;i++) {
                int j=which[i];
                if(j<0 || j>=count || (j>=n && j<n+blocked)) return -3;
                auto p=j>=n ? tail+(j-n)*32 : b.pool+j*32;
                int ix=(i/K)*2*K+i%K;
                if(got[ix]!=p || got[ix+K]!=p+16) return -4;
                if(t==1 && j>=n) used++;
                for(int k=0;k<32;k++) if(data[j*32+k]!=(h[i]^(k<16?0:255))) return -5;
            }
        }
        return used==extra ? 0 : -6)
}

// Compare all output bits for scalar and multi-row Q8_0 against the
// original block layout, including the vocabulary output stride.
API int nc_q8_probe(int n,int rows,int vocab) {
    if((rows!=1 && rows!=2 && rows!=3 && rows!=4 && rows!=8) ||
       n<1024 || n>16384 || n%1024) return -1;
    TRY(Engine e;
        int m=vocab ? V : 64;
        int pitch=vocab ? V : P;
        int bytes=n/32*34;
        vector<byte_t> raw(bytes*64);
        for(size_t i=0;i<raw.size();i++) raw[i]=i%34==1 ? 56+(i%5) : byte_t(i*37+i/2048);
        vector<Act> data(rows*2048);
        for(size_t i=0;i<data.size();i++) {
            data[i].scale=(i%27+1)*0.0009765625f;
            for(int j=0;j<8;j++) data[i].q[j]=int(i*197731u+j*336731);
        }
        auto a=e.alloc<Act>(data.size());
        CU(cudaMemcpy(a,data.data(),data.size()*sizeof(Act),cudaMemcpyHostToDevice));
        auto w=e.alloc<byte_t>(raw.size());
        CU(cudaMemcpy(w,raw.data(),raw.size(),cudaMemcpyHostToDevice));
        W matrix{}; matrix.p=w; matrix.type=8; matrix.n=n; matrix.m=m; matrix.bytes=bytes;
        auto ref=e.alloc<float>(rows*pitch);
        auto got=e.alloc<float>(rows*pitch);
        // Use linear's original dot32 order for each row.
        auto x=e.alloc<float>(rows*P);
        linear<8><<<dim3(8,1,rows),256>>>(matrix,x,a,ref,n,nullptr);
        stripe_q8<<<unsigned(raw.size()/1088),256>>>(w);
        if(rows==1) striped_q8<1><<<8,256>>>(matrix,a,got);
        if(rows==2) striped_q8<2><<<8,256>>>(matrix,a,got);
        if(rows==3) striped_q8<3><<<8,256>>>(matrix,a,got);
        if(rows==4) striped_q8<4><<<8,256>>>(matrix,a,got);
        if(rows==8) striped_q8<8><<<8,256>>>(matrix,a,got);
        vector<float> left(rows*pitch);
        vector<float> right(rows*pitch);
        CU(cudaMemcpy(left.data(),ref,left.size()*sizeof(float),cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(right.data(),got,right.size()*sizeof(float),cudaMemcpyDeviceToHost));
        return memcmp(left.data(),right.data(),left.size()*sizeof(float))==0 ? 0 : -2)
}
API int nc_shortlist(const float *scores,int *ids,int len) {
    if(len<2048 || len>1048576) return -1;
    TRY(Engine e;
        auto s=e.alloc<float>(len);
        auto dst=e.alloc<int>(2048);
        auto step=e.alloc<int>(1);
        int pos=len-1;
        CU(cudaMemcpy(s,scores,len*sizeof(float),cudaMemcpyHostToDevice));
        CU(cudaMemcpy(step,&pos,sizeof(int),cudaMemcpyHostToDevice));
        shortlist<<<1,1024>>>(s,dst,step,len);
        CU(cudaMemcpy(ids,dst,2048*sizeof(int),cudaMemcpyDeviceToHost));
        return 0)
}
API int nc_pair_tile(int ty, int m, void *w, int bytes, float *x, float *y) {
    int bsz = ty==12 ? 144 : (ty==13 ? 176 : 210);
    if((ty!=12 && ty!=13 && ty!=14) || m%32 || m>P || m<32 || bytes!=12*m*bsz) return -1;
    TRY(Engine e; e.space=SIZE_MAX; e.lanes=2; CU(cudaStreamCreate(&e.stream)); e.quantbuf=e.alloc<Act>(2*2048);
        e.add("tile.weight",ty,E,m,w,bytes,false);
        auto a=e.alloc<float>(2*P),b=e.alloc<float>(2*P);
        for(int i=0;i<2;i++)CU(cudaMemcpy(a+i*P,x+i*E,E*4,cudaMemcpyHostToDevice));
        e.mm("tile",a,b);
        CU(cudaStreamSynchronize(e.stream));
        for(int i=0;i<2;i++)CU(cudaMemcpy(y+i*m,b+i*P,m*4,cudaMemcpyDeviceToHost));
        return 0)
}
API int nc_probe(int ty, int n, int m, void *w, int bytes, float *x, float *y) {
    TRY(Engine e; e.space = SIZE_MAX; CU(cudaStreamCreate(&e.stream)); e.quantbuf = e.alloc<Act>(2048);
        e.add("p.weight", ty, n, m, w, bytes, false); float *a = e.alloc<float>(n), *b = e.alloc<float>(m);
        CU(cudaMemcpy(a, x, n * 4, cudaMemcpyHostToDevice)); e.mm("p", a, b);
        CU(cudaMemcpyAsync(y, b, m * 4, cudaMemcpyDeviceToHost, e.stream));
        CU(cudaStreamSynchronize(e.stream)); return 0)
}
API int nc_cpu_expert_probe(int ty, int n, int m, void *w, int bytes, float *x, float *y, int use_avx2) {
    if (!CpuExperts::type_supported(ty) || (n != D && n != F) || m < 1 || m > F) return -1;
    int expected = CpuExperts::row_stride(ty, n) * m;
    if (bytes != expected) return -2;
    TRY(CpuExperts pool;
        Exchange ex{};
        ex.at = 0; ex.id = 0;
        memcpy(n == D ? ex.input : ex.hidden, x, size_t(n) * sizeof(float));
        pool.h = &ex;
        pool.use_avx2 = (use_avx2 != 0) && CpuExperts::has_avx2();
        CpuExperts::Work work{&pool, static_cast<const byte_t *>(w), n, m, ty};
        pool.dispatch(work);
        memcpy(y, n == D ? ex.hidden : ex.result, size_t(m) * sizeof(float));
        return 0)
}
#endif
API int nc_wait_policy(Engine *p,int sleep) {
    p->sleep_target=sleep!=0;
    return 0;
}
API int nc_reset(Engine *p) { TRY(p->reset(); return 0) }
} // namespace nemo

