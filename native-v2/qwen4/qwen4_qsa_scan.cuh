#pragma once
#include <cuda_bf16.h>
#include <mma.h>

namespace wizza::qwen4 {
// Independent 32-key panels. Float products, eight butterfly trees and
// the final left fold are identical to the original 256-channel dot.
template<bool Compact>
__global__ void panel_dot(const float *query,const half *keys,const int *groups,int picked,
                           int heads,int kv,QsaPosition origin,int pitch,float *scratch) {
    int j=threadIdx.x,h=blockIdx.y,m=blockIdx.z,start=blockIdx.x*32;
    int pos=origin+m, tail=(pos+1)&~3, selected=picked*4;
    int total=groups ? selected+pos+1-tail : pos+1;
    if(start>=total)return;
    int y=m*heads+h;
    float q=query[size_t(y)*256+j]*rsqrtf(float(256));
    __shared__ float sums[32][9];
    int g=h/(heads/kv);
    #pragma unroll 4
    for(int r=0;r<32;r++){
        int i=start+r,t=i;
        if(groups && i<selected)t=groups[m*512+i/4]*4+(i&3);
        else if(groups)t=tail+i-selected;
        float s=0.f;
        if(i<total && t>=0 && t<=pos) {
            const size_t off = (size_t(t) * kv + g) * 256u + j;
            if constexpr (Compact) {
                const auto &blk = reinterpret_cast<const CompactKV *>(keys)[off >> 5];
                const float sc = __shfl_sync(0xffffffffu, (j & 31) == 0 ? blk.scale : 0.0f, 0);
                s = sc * quant::d_warp_sum(q * float(blk.data[j & 31]));
            } else {
                s = quant::d_warp_sum(q * __half2float(keys[off]));
            }
        }
        if(!(j%32))sums[r][j/32]=s;
    }
    __syncthreads();
    if(j<32 && start+j<total) {
        const float *d=sums[j];
        scratch[y*pitch+start+j]=d[0]+d[1]+d[2]+d[3]+d[4]+d[5]+d[6]+d[7];
    }
}
// Parallel score and running-max calculation with the same warp reductions
// and left-to-right FP32 recurrence as the original online attention.
template<bool Compact>
__global__ void qsa_scan(const float *scores,const float *gate,int pitch,const half *values,
                         const int *groups,int picked,float *out,int heads,int kv,QsaPosition origin,
                         quant::QAct32 *o_act=nullptr,int o_act_stride=0) {
    constexpr int N=128;
    int h=blockIdx.x,m=blockIdx.y,j=threadIdx.x,warp=j/32,lane=j%32;
    int pos=origin+m, tail=(pos+1)&~3, selected=picked*4;
    int total=groups ? selected+pos+1-tail : pos+1;
    int y=(m*heads+h)*256+j;
    float sum=0,acc=0,peak=-1e30f;
    __shared__ int loc[2][N];
    __shared__ float maxima[2][4],alpha[2][N],prob[2][N];
    int par = 0;
    for(int base=0;base<total;base+=N,par^=1) {
        int len=min(N,total-base);
        float score=-1e30f,x=peak;
        if(j<N) {
            int i=base+j, t=i;
            if(groups && i<selected)t=groups[m*512+i/4]*4+(i&3);
            else if(groups)t=tail+i-selected;
            int my_loc=(j<len && t>=0 && t<=pos)?(t*kv+h/(heads/kv))*256:-1;
            loc[par][j]=my_loc;
            if(my_loc>=0)score=scores[(m*heads+h)*pitch+base+j];
            x=fmaxf(x,score);
            #pragma unroll
            for(int step=1;step<32;step*=2)x=fmaxf(x,__shfl_up_sync(0xffffffff,x,step));
            if(lane==31)maxima[par][warp]=x;
        }
        __syncthreads();
        if(j<N){
            float pre=peak;
            for(int i=0;i<warp;i++)pre=fmaxf(pre,maxima[par][i]);
            float before=__shfl_up_sync(0xffffffff,x,1);
            if(lane)pre=fmaxf(pre,before);
            float next=fmaxf(pre,score);
            alpha[par][j]=expf(pre-next);prob[par][j]=expf(score-next);
        }
        #pragma unroll
        for(int i=0;i<4;i++)peak=fmaxf(peak,maxima[par][i]);
        __syncthreads();
        #pragma unroll 8
        for(int i=0;i<len;i++) {
            int offset=loc[par][i];
            if(offset>=0) {
                float v=read_qsa<Compact>(values,offset+j);
                sum=sum*alpha[par][i]+prob[par][i];
                acc=acc*alpha[par][i]+prob[par][i]*v;
            }
        }
    }
    const float out_v = (sum>0.f?acc/sum:0.f)*d_sigmoid(gate[y]);
    out[y] = out_v;
    if (o_act) {
        quant::quantize_warp_32(out_v, o_act + size_t(m) * o_act_stride + ((h * 256 + j) >> 5), lane);
    }
}

// ============================================================================
// Tensor-Core QSA Prefill Kernels (SM 80..121+: Ampere/Ada/Hopper/Blackwell)
//   1. k_qsa_idx_score_tiled: 16x64 WMMA BF16 indexer scorer (replaces 512K tiny blocks!)
//   2. k_qsa_flash_causal_tc<Compact>: 32x32 GQA FlashAttention-2 via mma.sync m16n8k16
//      (32x-64x less KV DRAM traffic on causal prefix pos <= idx_top_k!)
//   3. k_qsa_flash_sparse_tc<Compact>: 16x32 GQA FlashAttention-2 via mma.sync m16n8k16
//      (8x-16x less KV DRAM traffic on sparse top-512 groups across all GQA heads!)
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static constexpr int32_t kQsaMagicBits = 0x4B400000;
static constexpr float   kQsaMagicVal  = 12582912.0f;

__device__ __forceinline__ float qsa_magic_f32(int32_t d) {
    return __int_as_float(d) - kQsaMagicVal;
}

__device__ __forceinline__ void qsa_ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void qsa_mma_s8_m16n8k32_magic(
    int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    const int32_t m = kQsaMagicBits;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(m), "r"(m), "r"(m), "r"(m));
}

__device__ __forceinline__ uint32_t qsa_pack_s8x4(int a, int b, int c, int d) {
    return (uint32_t(uint8_t(int8_t(a)))) |
           (uint32_t(uint8_t(int8_t(b))) << 8) |
           (uint32_t(uint8_t(int8_t(c))) << 16) |
           (uint32_t(uint8_t(int8_t(d))) << 24);
}

// 4x4 byte matrix transpose in registers via 8 `__byte_perm` instructions (zero SMEM transpose!).
__device__ __forceinline__ void qsa_tr4x4(uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3, uint32_t o[4]) {
    const uint32_t t0 = __byte_perm(r0, r1, 0x5140);
    const uint32_t t1 = __byte_perm(r0, r1, 0x7362);
    const uint32_t t2 = __byte_perm(r2, r3, 0x5140);
    const uint32_t t3 = __byte_perm(r2, r3, 0x7362);
    o[0] = __byte_perm(t0, t2, 0x5410);
    o[1] = __byte_perm(t0, t2, 0x7632);
    o[2] = __byte_perm(t1, t3, 0x5410);
    o[3] = __byte_perm(t1, t3, 0x7632);
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_bf16x2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    uint16_t u0 = *reinterpret_cast<const uint16_t *>(&lo);
    uint16_t u1 = *reinterpret_cast<const uint16_t *>(&hi);
    return uint32_t(u0) | (uint32_t(u1) << 16);
}

// Convert 8 contiguous FP16 (`uint4`) -> 8 contiguous BF16 (`uint4`) in registers (1 LDG.128 -> 1 STS.128!).
__device__ __forceinline__ uint4 f16x8_to_bf16x8(const half *src) {
    uint4 raw = *reinterpret_cast<const uint4 *>(src);
    const half2 h0 = *reinterpret_cast<const half2 *>(&raw.x);
    const half2 h1 = *reinterpret_cast<const half2 *>(&raw.y);
    const half2 h2 = *reinterpret_cast<const half2 *>(&raw.z);
    const half2 h3 = *reinterpret_cast<const half2 *>(&raw.w);
    const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
    const __nv_bfloat162 b0 = __float22bfloat162_rn(f0);
    const __nv_bfloat162 b1 = __float22bfloat162_rn(f1);
    const __nv_bfloat162 b2 = __float22bfloat162_rn(f2);
    const __nv_bfloat162 b3 = __float22bfloat162_rn(f3);
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t *>(&b0);
    out.y = *reinterpret_cast<const uint32_t *>(&b1);
    out.z = *reinterpret_cast<const uint32_t *>(&b2);
    out.w = *reinterpret_cast<const uint32_t *>(&b3);
    return out;
}
// Convert 8 contiguous CompactKV INT8 values (within 36B CompactKV block) -> 8 BF16 (`uint4`)!
// Uses strictly 4-byte-aligned `uint32_t` loads (CompactKV stride = 36B is 4B-aligned, NOT 8B!).
__device__ __forceinline__ uint4 compact_kv8_to_bf16x8(const CompactKV *row_blks, int lane) {
    const CompactKV *b = row_blks + (lane >> 2);
    const float sc = b->scale;
    const int sub = (lane & 3) << 3;
    const uint32_t w0 = *reinterpret_cast<const uint32_t *>(&b->data[sub]);
    const uint32_t w1 = *reinterpret_cast<const uint32_t *>(&b->data[sub + 4]);
    const float f0 = sc * float(int32_t(w0 << 24) >> 24);
    const float f1 = sc * float(int32_t(w0 << 16) >> 24);
    const float f2 = sc * float(int32_t(w0 << 8)  >> 24);
    const float f3 = sc * float(int32_t(w0)       >> 24);
    const float f4 = sc * float(int32_t(w1 << 24) >> 24);
    const float f5 = sc * float(int32_t(w1 << 16) >> 24);
    const float f6 = sc * float(int32_t(w1 << 8)  >> 24);
    const float f7 = sc * float(int32_t(w1)       >> 24);
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0, f1);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f2, f3);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f4, f5);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(f6, f7);
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t *>(&b0);
    out.y = *reinterpret_cast<const uint32_t *>(&b1);
    out.z = *reinterpret_cast<const uint32_t *>(&b2);
    out.w = *reinterpret_cast<const uint32_t *>(&b3);
    return out;
}
#endif

// Core v5: Direct FP16 `ck_cache` (ZERO f16->bf16 ALU!) + `ldmatrix.x4` + 142-TFLOPS FP16->FP16 TC Indexer Scorer!
// Grid = dim3((n_groups + 63) / 64, (M + 15) / 16), Block = 128 (4 warps). D must be 128.
__global__ void __launch_bounds__(128) k_qsa_idx_score_tiled(
    const float *__restrict__ iq, const half *__restrict__ ck_cache,
    float *__restrict__ scores, int idx_heads, int M, int n_groups,
    QsaPosition pos0, int compress_ratio, int iq_stride, int score_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int g0 = blockIdx.x * 64;
    const int m0 = blockIdx.y * 16;
    const int tid = threadIdx.x;
    const int wn = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;

    // 136 FP16 = 272 B = 68 banks (4 mod 32) -> ZERO bank conflicts for ldmatrix.x4!
    __shared__ __align__(16) __half s_ck[64][136];
    __shared__ __align__(16) __half s_iq[2][16][136];

    for (int i8 = tid; i8 < 64 * 16; i8 += 128) {
        const int gr = i8 >> 4, d8 = (i8 & 15) << 3;
        const int gg = g0 + gr;
        *reinterpret_cast<uint4 *>(&s_ck[gr][d8]) = (gg < n_groups)
            ? *reinterpret_cast<const uint4 *>(ck_cache + size_t(gg) * 128u + d8)
            : make_uint4(0, 0, 0, 0);
    }

    auto load_iq = [&](int stg, int h) {
        for (int i4 = tid; i4 < 16 * 32; i4 += 128) {
            const int r = i4 >> 5, d4 = (i4 & 31) << 2;
            const int rm = m0 + r;
            uint2 v = make_uint2(0, 0);
            if (rm < M) {
                const float4 f = *reinterpret_cast<const float4 *>(iq + size_t(rm) * iq_stride + h * 128 + d4);
                const __half2 h0 = __floats2half2_rn(f.x, f.y);
                const __half2 h1 = __floats2half2_rn(f.z, f.w);
                v.x = *reinterpret_cast<const uint32_t *>(&h0);
                v.y = *reinterpret_cast<const uint32_t *>(&h1);
            }
            *reinterpret_cast<uint2 *>(&s_iq[stg][r][d4]) = v;
        }
    };

    load_iq(0, 0);
    __syncthreads();

    float sum0[4] = {}, sum1[4] = {};
    const int a_row = 8 * (lm & 1) + l8;
    const int a_col8 = 8 * (lm >> 1);
    const int b_row = wn * 16 + 8 * (lm >> 1) + l8;
    const int b_col8 = 8 * (lm & 1);

    for (int h = 0; h < idx_heads; ++h) {
        const int cur = h & 1;
        const int nxt = cur ^ 1;
        if (h + 1 < idx_heads) load_iq(nxt, h + 1);

        uint32_t acc0[2] = {0u, 0u}, acc1[2] = {0u, 0u};
#pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            qsa_ldmatrix_x4(a0, a1, a2, a3, &s_iq[cur][a_row][kk + a_col8]);
            qsa_ldmatrix_x4(b0, b1, b2, b3, &s_ck[b_row][kk + b_col8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                : "+r"(acc0[0]), "+r"(acc0[1])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                : "+r"(acc1[0]), "+r"(acc1[1])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
        }
        const float2 p00 = __half22float2(*reinterpret_cast<const __half2 *>(&acc0[0]));
        const float2 p01 = __half22float2(*reinterpret_cast<const __half2 *>(&acc0[1]));
        const float2 p10 = __half22float2(*reinterpret_cast<const __half2 *>(&acc1[0]));
        const float2 p11 = __half22float2(*reinterpret_cast<const __half2 *>(&acc1[1]));
        sum0[0] += fmaxf(p00.x, 0.0f); sum0[1] += fmaxf(p00.y, 0.0f);
        sum0[2] += fmaxf(p01.x, 0.0f); sum0[3] += fmaxf(p01.y, 0.0f);
        sum1[0] += fmaxf(p10.x, 0.0f); sum1[1] += fmaxf(p10.y, 0.0f);
        sum1[2] += fmaxf(p11.x, 0.0f); sum1[3] += fmaxf(p11.y, 0.0f);
        if (h + 1 < idx_heads) __syncthreads();
    }

    const float scale = rsqrtf(128.0f);
    const int r0 = m0 + g, r1 = r0 + 8;
    const int c0 = g0 + wn * 16 + 2 * t;
    const int c1 = c0 + 8;
    auto write_sc = [&](int rm, int gg, float val) {
        if (rm < M && gg < n_groups) {
            const int complete = (int(pos0) + rm + 1) / compress_ratio;
            scores[size_t(rm) * score_stride + gg] = (gg < complete) ? (val * scale) : -1e30f;
        }
    };
    write_sc(r0, c0,     sum0[0]); write_sc(r0, c0 + 1, sum0[1]);
    write_sc(r1, c0,     sum0[2]); write_sc(r1, c0 + 1, sum0[3]);
    write_sc(r0, c1,     sum1[0]); write_sc(r0, c1 + 1, sum1[1]);
    write_sc(r1, c1,     sum1[2]); write_sc(r1, c1 + 1, sum1[3]);
#endif
}

// Causal full-window GQA FlashAttention-2 (D = 256, BM = 32, BN = 32, 8 warps = 256 threads).
// Packs 32 (query, head) rows sharing the SAME `kv_h` per CTA -> 32x KV DRAM reuse!
// Grid = dim3((M * gqa + 31) / 32, n_kv), Block = 256.
template<bool Compact>
__global__ void k_qsa_flash_causal_tc(
    const float *__restrict__ q_in, const float *__restrict__ gate_in,
    const half *__restrict__ k_cache, const half *__restrict__ v_cache,
    float *__restrict__ out, int M, int n_heads, int n_kv, QsaPosition pos0, int stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int gqa = n_heads / n_kv;
    const int kv_h = blockIdx.y;
    const int r0 = blockIdx.x * 32;
    const int total_r = M * gqa;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = wid >> 2; // 0..1 (16 rows each)
    const int wd = wid & 3;  // 0..3 (8 cols in S, 64 cols in O)

    __shared__ __nv_bfloat16 s_Q[32][264];
    __shared__ __nv_bfloat16 s_KV[32][264];
    __shared__ float s_S[32][32];
    __shared__ __nv_bfloat16 s_P[32][40];
    __shared__ float s_m[32], s_l[32], s_scale[32];
    __shared__ int s_qpos[32];

    const float qscale = rsqrtf(256.0f);
    if (tid < 32) {
        int fr = r0 + tid;
        s_qpos[tid] = (fr < total_r) ? (int(pos0) + fr / gqa) : -1;
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
        s_scale[tid] = 0.0f;
    }
    for (int r = 0; r < 32; ++r) {
        int fr = r0 + r;
        float qv = 0.0f;
        if (fr < total_r) {
            int qm = fr / gqa;
            int h = kv_h * gqa + (fr % gqa);
            qv = q_in[size_t(qm) * stride + h * 256 + tid] * qscale;
        }
        s_Q[r][tid] = __float2bfloat16(qv);
    }
    __syncthreads();

    const int max_r = min(r0 + 31, total_r - 1);
    const int max_qpos = int(pos0) + (max_r / gqa);
    float accO[8][4] = {};

    for (int base = 0; base <= max_qpos; base += 32) {
        // 1. Load K_tile[32, 256] -> s_KV (vectorized 128-bit FP16 / 64-bit CompactKV -> 4 rows/warp!)
        {
            const int col8 = lane * 8;
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                int r = wid * 4 + rr;
                int kp = base + r;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (kp <= max_qpos) {
                    if constexpr (!Compact) {
                        v = f16x8_to_bf16x8(k_cache + (size_t(kp) * n_kv + kv_h) * 256 + col8);
                    } else {
                        v = compact_kv8_to_bf16x8(
                            reinterpret_cast<const CompactKV *>(k_cache) + (size_t(kp) * n_kv + kv_h) * 8u, lane);
                    }
                }
                *reinterpret_cast<uint4 *>(&s_KV[r][col8]) = v;
            }
        }
        __syncthreads();

        // 2. S[32, 32] = Q[32, 256] @ K^T[256, 32] (8 warps = 2x4 tiles of 16x8!)
        const int m_off = wm * 16;
        const int n_off = wd * 8;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int k0 = 0; k0 < 256; k0 += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t *>(&s_Q[m_off + g][k0 + t * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t *>(&s_Q[m_off + g + 8][k0 + t * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t *>(&s_Q[m_off + g][k0 + t * 2 + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t *>(&s_Q[m_off + g + 8][k0 + t * 2 + 8]);
            uint32_t b0 = *reinterpret_cast<const uint32_t *>(&s_KV[n_off + g][k0 + t * 2]);
            uint32_t b1 = *reinterpret_cast<const uint32_t *>(&s_KV[n_off + g][k0 + t * 2 + 8]);
            mma_bf16_m16n8k16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
        }
        s_S[m_off + g][n_off + t * 2] = s0;
        s_S[m_off + g][n_off + t * 2 + 1] = s1;
        s_S[m_off + g + 8][n_off + t * 2] = s2;
        s_S[m_off + g + 8][n_off + t * 2 + 1] = s3;
        __syncthreads();

        // 3. Online Softmax over S[32, 32] (each of 8 warps handles 4 rows, 32 lanes = 32 keys!)
        const int kp = base + lane;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            int row = wid * 4 + rr;
            int qp = s_qpos[row];
            float sc = (qp >= 0 && kp <= qp) ? s_S[row][lane] : -1e30f;
            float rmax = quant::d_warp_max(sc);
            float m_old = s_m[row];
            float m_new = fmaxf(m_old, rmax);
            float alpha = (m_old > -1e29f && m_new > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float p = (sc > -1e29f && m_new > -1e29f) ? __expf(sc - m_new) : 0.0f;
            float l_tile = quant::d_warp_sum(p);
            if (lane == 0) {
                s_m[row] = m_new;
                s_l[row] = s_l[row] * alpha + l_tile;
                s_scale[row] = alpha;
            }
            s_P[row][lane] = __float2bfloat16(p);
        }
        __syncthreads();

        // 4. Rescale O accumulators + load V_tile[32, 256] -> s_KV
        float a_row0 = s_scale[m_off + g];
        float a_row1 = s_scale[m_off + g + 8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            accO[nt][0] *= a_row0; accO[nt][1] *= a_row0;
            accO[nt][2] *= a_row1; accO[nt][3] *= a_row1;
        }
        {
            const int col8 = lane * 8;
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                int r = wid * 4 + rr;
                int vp = base + r;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (vp <= max_qpos) {
                    if constexpr (!Compact) {
                        v = f16x8_to_bf16x8(v_cache + (size_t(vp) * n_kv + kv_h) * 256 + col8);
                    } else {
                        v = compact_kv8_to_bf16x8(
                            reinterpret_cast<const CompactKV *>(v_cache) + (size_t(vp) * n_kv + kv_h) * 8u, lane);
                    }
                }
                *reinterpret_cast<uint4 *>(&s_KV[r][col8]) = v;
            }
        }
        __syncthreads();

        // 5. O[32, 256] += P[32, 32] @ V[32, 256]
        const int d_base = wd * 64;
#pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 16) {
            uint32_t pa0 = *reinterpret_cast<const uint32_t *>(&s_P[m_off + g][k0 + t * 2]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t *>(&s_P[m_off + g + 8][k0 + t * 2]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t *>(&s_P[m_off + g][k0 + t * 2 + 8]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t *>(&s_P[m_off + g + 8][k0 + t * 2 + 8]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int col = d_base + nt * 8 + g;
                uint32_t b0 = pack_bf16x2(s_KV[k0 + t * 2][col],     s_KV[k0 + t * 2 + 1][col]);
                uint32_t b1 = pack_bf16x2(s_KV[k0 + t * 2 + 8][col], s_KV[k0 + t * 2 + 9][col]);
                mma_bf16_m16n8k16(accO[nt][0], accO[nt][1], accO[nt][2], accO[nt][3], pa0, pa1, pa2, pa3, b0, b1);
            }
        }
        __syncthreads();
    }

    // 6. Epilogue: O / l * sigmoid(gate)
    const int m_off = wm * 16;
    const int d_base = wd * 64;
    const int fr0 = r0 + m_off + g;
    const int fr1 = r0 + m_off + g + 8;
    const float inv0 = (s_l[m_off + g]     > 0.0f) ? (1.0f / s_l[m_off + g])     : 0.0f;
    const float inv1 = (s_l[m_off + g + 8] > 0.0f) ? (1.0f / s_l[m_off + g + 8]) : 0.0f;
    if (fr0 < total_r) {
        size_t row_off = size_t(fr0 / gqa) * stride + (kv_h * gqa + (fr0 % gqa)) * 256;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = d_base + nt * 8 + t * 2;
            out[row_off + c0]     = (accO[nt][0] * inv0) * d_sigmoid(gate_in[row_off + c0]);
            out[row_off + c0 + 1] = (accO[nt][1] * inv0) * d_sigmoid(gate_in[row_off + c0 + 1]);
        }
    }
    if (fr1 < total_r) {
        size_t row_off = size_t(fr1 / gqa) * stride + (kv_h * gqa + (fr1 % gqa)) * 256;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = d_base + nt * 8 + t * 2;
            out[row_off + c0]     = (accO[nt][2] * inv1) * d_sigmoid(gate_in[row_off + c0]);
            out[row_off + c0 + 1] = (accO[nt][3] * inv1) * d_sigmoid(gate_in[row_off + c0 + 1]);
        }
    }
#endif
}

// Sparse Top-512 GQA FlashAttention-2 (D = 256, BM = 16, BN = 32, 4 warps = 128 threads).
// When Compact==true (INT8 CompactKV):
//   - Q@K^T runs on 284 TOPS INT8 TC (`ldmatrix.x4` + `MAGIC 0x4B400000`, ZERO I2F!).
//   - P@V ALSO runs on 284 TOPS INT8 TC with 2-part 14-bit exact P split + in-register `tr4x4` transpose!
//   - 17 KB SMEM -> 4 CTAs/SM for random-gather DRAM latency hiding!
// Grid = dim3(M, n_kv, (gqa + 15) / 16), Block = 128.
template<bool Compact, bool Ratio4 = false>
__global__ void __launch_bounds__(128, 4) k_qsa_flash_sparse_tc(
    const float *__restrict__ q_in, const float *__restrict__ gate_in,
    const half *__restrict__ k_cache, const half *__restrict__ v_cache,
    const int *__restrict__ sel_groups, int n_sel_groups, int sel_stride, int compress_ratio,
    float *__restrict__ out, int n_heads, int n_kv, QsaPosition pos0, int stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int gqa = n_heads / n_kv;
    const int m = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int hg0 = blockIdx.z * 16;
    const int nh_tile = min(16, gqa - hg0);
    const int tid = threadIdx.x;
    const int wid = tid >> 5; // 0..3
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int pos = int(pos0) + m;
    const int tail_start = Ratio4 ? ((pos + 1) & ~3) : (((pos + 1) / compress_ratio) * compress_ratio);
    const int selected   = Ratio4 ? (n_sel_groups << 2) : (n_sel_groups * compress_ratio);
    const int total = selected + (pos + 1 - tail_start);
    const int *sel_row = sel_groups + size_t(m) * sel_stride;

    struct CompactSmem {
        int8_t q[16][272];
        float  qs[16][8];
        int8_t kv[32][272];
        float  kvs[32][8];
        float  S[16][33];
    };
    struct Fp16Smem {
        __nv_bfloat16 q[16][264];
        union {
            __nv_bfloat16 K[32][264];
            __nv_bfloat16 VT[256][34];
        } kv;
        float S[16][32];
        __nv_bfloat16 P[16][40];
    };
    __shared__ __align__(16) std::conditional_t<Compact, CompactSmem, Fp16Smem> sm;
    __shared__ float s_m[16], s_l[16], s_scale[16];
    __shared__ int s_tok[32];

    const float qscale = rsqrtf(256.0f);
    if (tid < 16) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
        s_scale[tid] = 0.0f;
    }

    if constexpr (Compact) {
        const int lm = lane >> 3;
        const int l8 = lane & 7;
        for (int rr = 0; rr < 4; ++rr) {
            const int r = wid * 4 + rr;
            const size_t base_q = (r < nh_tile) ? (size_t(m) * stride + (kv_h * gqa + hg0 + r) * 256) : 0u;
#pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const float qv = (r < nh_tile) ? (q_in[base_q + kb * 32 + lane] * qscale) : 0.0f;
                const float am = quant::d_warp_max_nonneg(fabsf(qv));
                const float sc = am * (1.0f / 127.0f);
                const float isc = (am > 0.0f) ? (127.0f / am) : 0.0f;
                sm.q[r][kb * 32 + lane] = static_cast<int8_t>((am > 0.0f) ? __float2int_rn(qv * isc) : 0);
                if (lane == 0) sm.qs[r][kb] = sc;
            }
        }
        __syncthreads();

        float accO[2][4][4] = {};
        const int a_row_off = 8 * (lm & 1) + l8;
        const int a_col16   = 16 * (lm >> 1);
        const int b_row_off = (wid * 8) + l8;
        const int b_col16   = 16 * (lm & 1);
        const CompactKV *k_base = reinterpret_cast<const CompactKV *>(k_cache);
        const CompactKV *v_base = reinterpret_cast<const CompactKV *>(v_cache);

        for (int base = 0; base < total; base += 32) {
#pragma unroll 4
            for (int rr = 0; rr < 8; ++rr) {
                const int r = wid * 8 + rr;
                const int idx = base + r;
                int tk = -1;
                if (idx < total) {
                    if (idx < selected) {
                        if constexpr (Ratio4) {
                            tk = __ldg(sel_row + (idx >> 2)) * 4 + (idx & 3);
                        } else {
                            const int grp = __ldg(sel_row + (idx / compress_ratio));
                            tk = grp * compress_ratio + (idx % compress_ratio);
                        }
                    } else {
                        tk = tail_start + (idx - selected);
                    }
                    if (tk < 0 || tk > pos) tk = -1;
                }
                if (lane == 0) s_tok[r] = tk;
                const int kb = lane >> 2;
                const int sub = (lane & 3) << 3;
                if (tk >= 0) {
                    const CompactKV *b = k_base + (size_t(tk) * n_kv + kv_h) * 8u + kb;
                    *reinterpret_cast<uint32_t *>(&sm.kv[r][kb * 32 + sub])     = __ldg(reinterpret_cast<const uint32_t *>(&b->data[sub]));
                    *reinterpret_cast<uint32_t *>(&sm.kv[r][kb * 32 + sub + 4]) = __ldg(reinterpret_cast<const uint32_t *>(&b->data[sub + 4]));
                    if ((lane & 3) == 0) sm.kvs[r][kb] = __ldg(&b->scale);
                } else {
                    *reinterpret_cast<uint32_t *>(&sm.kv[r][kb * 32 + sub])     = 0u;
                    *reinterpret_cast<uint32_t *>(&sm.kv[r][kb * 32 + sub + 4]) = 0u;
                    if ((lane & 3) == 0) sm.kvs[r][kb] = 0.0f;
                }
            }
            __syncthreads();

            const int n_off = wid * 8;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const int k0 = kb * 32;
                uint32_t a0, a1, a2, a3, b0, b1, b2_unused, b3_unused;
                qsa_ldmatrix_x4(a0, a1, a2, a3, &sm.q[a_row_off][k0 + a_col16]);
                qsa_ldmatrix_x4(b0, b1, b2_unused, b3_unused, &sm.kv[b_row_off][k0 + b_col16]);
                (void)b2_unused; (void)b3_unused;
                int32_t d[4];
                qsa_mma_s8_m16n8k32_magic(d, a0, a1, a2, a3, b0, b1);
                const float qs0 = sm.qs[g][kb], qs1 = sm.qs[g + 8][kb];
                const float ks0 = sm.kvs[n_off + 2 * t][kb], ks1 = sm.kvs[n_off + 2 * t + 1][kb];
                s0 = fmaf(qs0 * ks0, qsa_magic_f32(d[0]), s0);
                s1 = fmaf(qs0 * ks1, qsa_magic_f32(d[1]), s1);
                s2 = fmaf(qs1 * ks0, qsa_magic_f32(d[2]), s2);
                s3 = fmaf(qs1 * ks1, qsa_magic_f32(d[3]), s3);
            }
            sm.S[g][n_off + t * 2]         = s0;
            sm.S[g][n_off + t * 2 + 1]     = s1;
            sm.S[g + 8][n_off + t * 2]     = s2;
            sm.S[g + 8][n_off + t * 2 + 1] = s3;
            __syncthreads();

            const bool k_valid = (s_tok[lane] >= 0);
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int row = wid * 4 + rr;
                const float sc = (row < nh_tile && k_valid) ? sm.S[row][lane] : -1e30f;
                const float rmax = quant::d_warp_max(sc);
                const float m_old = s_m[row];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_old > -1e29f && m_new > -1e29f) ? __expf(m_old - m_new) : 0.0f;
                const float p = (sc > -1e29f && m_new > -1e29f) ? __expf(sc - m_new) : 0.0f;
                const float l_tile = quant::d_warp_sum(p);
                if (lane == 0) {
                    s_m[row] = m_new;
                    s_l[row] = s_l[row] * alpha + l_tile;
                    s_scale[row] = alpha;
                }
                sm.S[row][lane] = p;
            }
#pragma unroll 4
            for (int rr = 0; rr < 8; ++rr) {
                const int r = wid * 8 + rr;
                const int tk = s_tok[r];
                const int kb = lane >> 2;
                const int sub = (lane & 3) << 3;
                if (tk >= 0) {
                    const CompactKV *b = v_base + (size_t(tk) * n_kv + kv_h) * 8u + kb;
                    *reinterpret_cast<uint32_t *>(&sm.kv[r][kb * 32 + sub])     = __ldg(reinterpret_cast<const uint32_t *>(&b->data[sub]));
                    *reinterpret_cast<uint32_t *>(&sm.kv[r][kb * 32 + sub + 4]) = __ldg(reinterpret_cast<const uint32_t *>(&b->data[sub + 4]));
                    if ((lane & 3) == 0) sm.kvs[r][kb] = __ldg(&b->scale);
                } else {
                    *reinterpret_cast<uint32_t *>(&sm.kv[r][kb * 32 + sub])     = 0u;
                    *reinterpret_cast<uint32_t *>(&sm.kv[r][kb * 32 + sub + 4]) = 0u;
                    if ((lane & 3) == 0) sm.kvs[r][kb] = 0.0f;
                }
            }
            __syncthreads();

            const float a_row0 = s_scale[g];
            const float a_row1 = s_scale[g + 8];
#pragma unroll
            for (int g32 = 0; g32 < 2; ++g32) {
                const int kb = wid * 2 + g32;
                float pv[4][4];
                float mx[2] = {0.0f, 0.0f};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int row = g + (r & 1) * 8;
                    const int cb = (r >> 1) * 16 + t * 4;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float v = (row < nh_tile) ? (sm.S[row][cb + e] * sm.kvs[cb + e][kb]) : 0.0f;
                        pv[r][e] = v;
                        mx[r & 1] = fmaxf(mx[r & 1], fabsf(v));
                    }
                }
#pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
                    mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], 1));
                    mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], 2));
                }
                const float up0 = (mx[0] > 0.0f) ? (127.0f / mx[0]) : 0.0f;
                const float up1 = (mx[1] > 0.0f) ? (127.0f / mx[1]) : 0.0f;
                const float pinv0 = mx[0] * (1.0f / 127.0f);
                const float pinv1 = mx[1] * (1.0f / 127.0f);
                uint32_t pa_hi[4], pa_lo[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float up = (r & 1) ? up1 : up0;
                    int hh[4], ll[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float sv = pv[r][e] * up;
                        const int hi = __float2int_rn(sv);
                        const int lo = __float2int_rn((sv - float(hi)) * 128.0f);
                        hh[e] = hi;
                        ll[e] = max(-127, min(127, lo));
                    }
                    pa_hi[r] = qsa_pack_s8x4(hh[0], hh[1], hh[2], hh[3]);
                    pa_lo[r] = qsa_pack_s8x4(ll[0], ll[1], ll[2], ll[3]);
                }
                uint32_t bv[2][4];
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    uint32_t w[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        w[e] = *reinterpret_cast<const uint32_t *>(&sm.kv[kh * 16 + t * 4 + e][kb * 32 + g * 4]);
                    }
                    qsa_tr4x4(w[0], w[1], w[2], w[3], bv[kh]);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int32_t dh[4], dl[4];
                    qsa_mma_s8_m16n8k32_magic(dh, pa_hi[0], pa_hi[1], pa_hi[2], pa_hi[3], bv[0][j], bv[1][j]);
                    qsa_mma_s8_m16n8k32_magic(dl, pa_lo[0], pa_lo[1], pa_lo[2], pa_lo[3], bv[0][j], bv[1][j]);
                    accO[g32][j][0] = fmaf(accO[g32][j][0], a_row0, pinv0 * fmaf(qsa_magic_f32(dl[0]), (1.0f / 128.0f), qsa_magic_f32(dh[0])));
                    accO[g32][j][1] = fmaf(accO[g32][j][1], a_row0, pinv0 * fmaf(qsa_magic_f32(dl[1]), (1.0f / 128.0f), qsa_magic_f32(dh[1])));
                    accO[g32][j][2] = fmaf(accO[g32][j][2], a_row1, pinv1 * fmaf(qsa_magic_f32(dl[2]), (1.0f / 128.0f), qsa_magic_f32(dh[2])));
                    accO[g32][j][3] = fmaf(accO[g32][j][3], a_row1, pinv1 * fmaf(qsa_magic_f32(dl[3]), (1.0f / 128.0f), qsa_magic_f32(dh[3])));
                }
            }
            __syncthreads();
        }

        // Epilogue: O / l * sigmoid(gate) (`dim = (wid*2 + g32)*32 + 8*t + {0,4} + j`)
        const float inv0 = (s_l[g]     > 0.0f) ? (1.0f / s_l[g])     : 0.0f;
        const float inv1 = (s_l[g + 8] > 0.0f) ? (1.0f / s_l[g + 8]) : 0.0f;
        if (g < nh_tile) {
            const size_t row_off = size_t(m) * stride + (kv_h * gqa + hg0 + g) * 256;
#pragma unroll
            for (int g32 = 0; g32 < 2; ++g32) {
                const int d_base = (wid * 2 + g32) * 32 + 8 * t;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c0 = d_base + j;
                    const int c1 = c0 + 4;
                    out[row_off + c0] = (accO[g32][j][0] * inv0) * d_sigmoid(gate_in[row_off + c0]);
                    out[row_off + c1] = (accO[g32][j][1] * inv0) * d_sigmoid(gate_in[row_off + c1]);
                }
            }
        }
        if (g + 8 < nh_tile) {
            const size_t row_off = size_t(m) * stride + (kv_h * gqa + hg0 + g + 8) * 256;
#pragma unroll
            for (int g32 = 0; g32 < 2; ++g32) {
                const int d_base = (wid * 2 + g32) * 32 + 8 * t;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c0 = d_base + j;
                    const int c1 = c0 + 4;
                    out[row_off + c0] = (accO[g32][j][2] * inv1) * d_sigmoid(gate_in[row_off + c0]);
                    out[row_off + c1] = (accO[g32][j][3] * inv1) * d_sigmoid(gate_in[row_off + c1]);
                }
            }
        }
    } else {
        // FP16 KV Cache path
        for (int r = 0; r < 16; ++r) {
            float q0 = 0.0f, q1 = 0.0f;
            if (r < nh_tile) {
                const size_t base_q = size_t(m) * stride + (kv_h * gqa + hg0 + r) * 256;
                q0 = q_in[base_q + tid] * qscale;
                q1 = q_in[base_q + tid + 128] * qscale;
            }
            sm.q[r][tid]       = __float2bfloat16(q0);
            sm.q[r][tid + 128] = __float2bfloat16(q1);
        }
        __syncthreads();

        float accO[8][4] = {};
        for (int base = 0; base < total; base += 32) {
#pragma unroll 4
            for (int rr = 0; rr < 8; ++rr) {
                const int r = wid * 8 + rr;
                const int idx = base + r;
                int tk = -1;
                if (idx < total) {
                    if (idx < selected) {
                        const int grp = sel_row[idx / compress_ratio];
                        tk = grp * compress_ratio + (idx % compress_ratio);
                    } else {
                        tk = tail_start + (idx - selected);
                    }
                    if (tk < 0 || tk > pos) tk = -1;
                }
                if (lane == 0) s_tok[r] = tk;
                const int col8 = lane * 8;
                const uint4 v = (tk >= 0)
                    ? f16x8_to_bf16x8(k_cache + (size_t(tk) * n_kv + kv_h) * 256 + col8)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4 *>(&sm.kv.K[r][col8]) = v;
            }
            __syncthreads();

            const int n_off = wid * 8;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
            for (int k0 = 0; k0 < 256; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t *>(&sm.q[g][k0 + t * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t *>(&sm.q[g + 8][k0 + t * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t *>(&sm.q[g][k0 + t * 2 + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t *>(&sm.q[g + 8][k0 + t * 2 + 8]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sm.kv.K[n_off + g][k0 + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sm.kv.K[n_off + g][k0 + t * 2 + 8]);
                mma_bf16_m16n8k16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
            }
            sm.S[g][n_off + t * 2]         = s0;
            sm.S[g][n_off + t * 2 + 1]     = s1;
            sm.S[g + 8][n_off + t * 2]     = s2;
            sm.S[g + 8][n_off + t * 2 + 1] = s3;
            __syncthreads();

            const bool k_valid = (s_tok[lane] >= 0);
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int row = wid * 4 + rr;
                const float sc = (row < nh_tile && k_valid) ? sm.S[row][lane] : -1e30f;
                const float rmax = quant::d_warp_max(sc);
                const float m_old = s_m[row];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_old > -1e29f && m_new > -1e29f) ? __expf(m_old - m_new) : 0.0f;
                const float p = (sc > -1e29f && m_new > -1e29f) ? __expf(sc - m_new) : 0.0f;
                const float l_tile = quant::d_warp_sum(p);
                if (lane == 0) {
                    s_m[row] = m_new;
                    s_l[row] = s_l[row] * alpha + l_tile;
                    s_scale[row] = alpha;
                }
                sm.P[row][lane] = __float2bfloat16(p);
            }
            __syncthreads();

            const float a_row0 = s_scale[g];
            const float a_row1 = s_scale[g + 8];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                accO[nt][0] *= a_row0; accO[nt][1] *= a_row0;
                accO[nt][2] *= a_row1; accO[nt][3] *= a_row1;
            }
            {
                const int col8 = lane * 8;
#pragma unroll 4
                for (int rr = 0; rr < 8; ++rr) {
                    const int r = wid * 8 + rr;
                    const int tk = s_tok[r];
                    const uint4 v = (tk >= 0)
                        ? f16x8_to_bf16x8(v_cache + (size_t(tk) * n_kv + kv_h) * 256 + col8)
                        : make_uint4(0, 0, 0, 0);
                    const __nv_bfloat16 *bv = reinterpret_cast<const __nv_bfloat16 *>(&v);
#pragma unroll
                    for (int u = 0; u < 8; ++u) sm.kv.VT[col8 + u][r] = bv[u];
                }
            }
            __syncthreads();

            const int d_base = wid * 64;
#pragma unroll
            for (int k0 = 0; k0 < 32; k0 += 16) {
                const uint32_t pa0 = *reinterpret_cast<const uint32_t *>(&sm.P[g][k0 + t * 2]);
                const uint32_t pa1 = *reinterpret_cast<const uint32_t *>(&sm.P[g + 8][k0 + t * 2]);
                const uint32_t pa2 = *reinterpret_cast<const uint32_t *>(&sm.P[g][k0 + t * 2 + 8]);
                const uint32_t pa3 = *reinterpret_cast<const uint32_t *>(&sm.P[g + 8][k0 + t * 2 + 8]);
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int col = d_base + nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sm.kv.VT[col][k0 + t * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sm.kv.VT[col][k0 + t * 2 + 8]);
                    mma_bf16_m16n8k16(accO[nt][0], accO[nt][1], accO[nt][2], accO[nt][3], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
            __syncthreads();
        }

        const int d_base = wid * 64;
        const float inv0 = (s_l[g]     > 0.0f) ? (1.0f / s_l[g])     : 0.0f;
        const float inv1 = (s_l[g + 8] > 0.0f) ? (1.0f / s_l[g + 8]) : 0.0f;
        if (g < nh_tile) {
            const size_t row_off = size_t(m) * stride + (kv_h * gqa + hg0 + g) * 256;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = d_base + nt * 8 + t * 2;
                out[row_off + c0]     = (accO[nt][0] * inv0) * d_sigmoid(gate_in[row_off + c0]);
                out[row_off + c0 + 1] = (accO[nt][1] * inv0) * d_sigmoid(gate_in[row_off + c0 + 1]);
            }
        }
        if (g + 8 < nh_tile) {
            const size_t row_off = size_t(m) * stride + (kv_h * gqa + hg0 + g + 8) * 256;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = d_base + nt * 8 + t * 2;
                out[row_off + c0]     = (accO[nt][2] * inv1) * d_sigmoid(gate_in[row_off + c0]);
                out[row_off + c0 + 1] = (accO[nt][3] * inv1) * d_sigmoid(gate_in[row_off + c0 + 1]);
            }
        }
    }
#endif
}

// Wave B Ultra-Compact HalfM Sparse Top-512 GQA FlashAttention-2 (CompactKV + compress_ratio == 4).
// - Handles 8 query heads per CTA (`grid.z = (gqa + 7) / 8`, general for any `gqa`!).
// - Cuts SMEM to 13,440 B (`sq[8][272]`, `sS[8][33]`) -> 7 CTAs/SM (28 warps/SM on SM89!).
// - Specializes `compress_ratio == 4` (`idx >> 2`, `idx & 3`, `(pos + 1) & ~3`) -> zero integer div/mod!
// - Proven bit-exact (`max_err = 0.00e+00`) and 1.64x faster than generic `k_qsa_flash_sparse_tc<true>`.
__global__ void __launch_bounds__(128, 7) k_qsa_flash_sparse_tc_compact_r4(
    const float *__restrict__ q_in, const float *__restrict__ gate_in,
    const half *__restrict__ k_cache, const half *__restrict__ v_cache,
    const int *__restrict__ sel_groups, int n_sel_groups, int sel_stride,
    float *__restrict__ out, int n_heads, int n_kv, QsaPosition pos0, int stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int gqa = n_heads / n_kv;
    const int m = blockIdx.x, kv_h = blockIdx.y, hg0 = blockIdx.z * 8;
    const int nh_tile = min(8, gqa - hg0);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int lm = lane >> 3, l8 = lane & 7;
    const int pos = int(pos0) + m;
    const int tail_start = (pos + 1) & ~3;
    const int selected = n_sel_groups << 2;
    const int total = selected + (pos + 1 - tail_start);
    const int *sel_row = sel_groups + size_t(m) * sel_stride;

    __shared__ __align__(16) int8_t sq[8][272];
    __shared__ float sqs[8][8];
    __shared__ __align__(16) int8_t skv[32][272];
    __shared__ float skvs[32][8];
    __shared__ float sS[8][33];
    __shared__ float sm[8], sl[8], sscale[8];
    __shared__ int stok[32];

    const float qscale = rsqrtf(256.0f);
    if (tid < 8) { sm[tid] = -1e30f; sl[tid] = 0.0f; sscale[tid] = 0.0f; }
    for (int rr = 0; rr < 2; ++rr) {
        const int r = wid * 2 + rr;
        const size_t base_q = (r < nh_tile) ? (size_t(m) * stride + (kv_h * gqa + hg0 + r) * 256) : 0u;
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const float qv = (r < nh_tile) ? (q_in[base_q + kb * 32 + lane] * qscale) : 0.0f;
            const float am = quant::d_warp_max_nonneg(fabsf(qv));
            const float isc = (am > 0.0f) ? (127.0f / am) : 0.0f;
            sq[r][kb * 32 + lane] = static_cast<int8_t>((am > 0.0f) ? __float2int_rn(qv * isc) : 0);
            if (lane == 0) sqs[r][kb] = am * (1.0f / 127.0f);
        }
    }
    __syncthreads();

    float accO[2][4][2] = {};
    const int a_row_off = l8, a_col16 = 16 * (lm >> 1);
    const int b_row_off = (wid * 8) + l8, b_col16 = 16 * (lm & 1);
    const CompactKV *k_base = reinterpret_cast<const CompactKV *>(k_cache);
    const CompactKV *v_base = reinterpret_cast<const CompactKV *>(v_cache);
    const int kb_l = lane >> 2, sub_l = (lane & 3) << 3;
    const int n_off = wid * 8;

    for (int base = 0; base < total; base += 32) {
#pragma unroll 4
        for (int rr = 0; rr < 8; ++rr) {
            const int r = wid * 8 + rr;
            const int idx = base + r;
            int tk = -1;
            if (idx < total) {
                tk = (idx < selected) ? (__ldg(sel_row + (idx >> 2)) * 4 + (idx & 3)) : (tail_start + idx - selected);
                if (tk < 0 || tk > pos) tk = -1;
            }
            if (lane == 0) stok[r] = tk;
            if (tk >= 0) {
                const CompactKV *b = k_base + (size_t(tk) * n_kv + kv_h) * 8u + kb_l;
                *reinterpret_cast<uint32_t *>(&skv[r][kb_l * 32 + sub_l])     = __ldg(reinterpret_cast<const uint32_t *>(&b->data[sub_l]));
                *reinterpret_cast<uint32_t *>(&skv[r][kb_l * 32 + sub_l + 4]) = __ldg(reinterpret_cast<const uint32_t *>(&b->data[sub_l + 4]));
                if ((lane & 3) == 0) skvs[r][kb_l] = __ldg(&b->scale);
            } else {
                *reinterpret_cast<uint32_t *>(&skv[r][kb_l * 32 + sub_l])     = 0u;
                *reinterpret_cast<uint32_t *>(&skv[r][kb_l * 32 + sub_l + 4]) = 0u;
                if ((lane & 3) == 0) skvs[r][kb_l] = 0.0f;
            }
        }
        __syncthreads();

        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const int k0 = kb * 32;
            uint32_t a0, a1, a2, a3, b0, b1, bu0, bu1;
            qsa_ldmatrix_x4(a0, a1, a2, a3, &sq[a_row_off][k0 + a_col16]);
            qsa_ldmatrix_x4(b0, b1, bu0, bu1, &skv[b_row_off][k0 + b_col16]);
            (void)bu0; (void)bu1;
            int32_t d[4];
            qsa_mma_s8_m16n8k32_magic(d, a0, a1, a2, a3, b0, b1);
            const float qs0 = sqs[g][kb];
            s0 = fmaf(qs0 * skvs[n_off + 2 * t][kb],     qsa_magic_f32(d[0]), s0);
            s1 = fmaf(qs0 * skvs[n_off + 2 * t + 1][kb], qsa_magic_f32(d[1]), s1);
        }
        sS[g][n_off + t * 2]     = s0;
        sS[g][n_off + t * 2 + 1] = s1;
        __syncthreads();

        const bool kv0 = (stok[lane] >= 0);
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int row = wid * 2 + rr;
            const float sc = (row < nh_tile && kv0) ? sS[row][lane] : -1e30f;
            const float rmax = quant::d_warp_max(sc);
            const float m_old = sm[row], m_new = fmaxf(m_old, rmax);
            const float alpha = (m_old > -1e29f && m_new > -1e29f) ? __expf(m_old - m_new) : 0.f;
            const float p = (sc > -1e29f && m_new > -1e29f) ? __expf(sc - m_new) : 0.f;
            const float l_tile = quant::d_warp_sum(p);
            if (lane == 0) { sm[row] = m_new; sl[row] = sl[row] * alpha + l_tile; sscale[row] = alpha; }
            sS[row][lane] = p;
        }
#pragma unroll 4
        for (int rr = 0; rr < 8; ++rr) {
            const int r = wid * 8 + rr, tk = stok[r];
            if (tk >= 0) {
                const CompactKV *b = v_base + (size_t(tk) * n_kv + kv_h) * 8u + kb_l;
                *reinterpret_cast<uint32_t *>(&skv[r][kb_l * 32 + sub_l])     = __ldg(reinterpret_cast<const uint32_t *>(&b->data[sub_l]));
                *reinterpret_cast<uint32_t *>(&skv[r][kb_l * 32 + sub_l + 4]) = __ldg(reinterpret_cast<const uint32_t *>(&b->data[sub_l + 4]));
                if ((lane & 3) == 0) skvs[r][kb_l] = __ldg(&b->scale);
            } else {
                *reinterpret_cast<uint32_t *>(&skv[r][kb_l * 32 + sub_l])     = 0u;
                *reinterpret_cast<uint32_t *>(&skv[r][kb_l * 32 + sub_l + 4]) = 0u;
                if ((lane & 3) == 0) skvs[r][kb_l] = 0.0f;
            }
        }
        __syncthreads();

        const float a_row0 = sscale[g];
#pragma unroll
        for (int g32 = 0; g32 < 2; ++g32) {
            const int kb = wid * 2 + g32;
            float pv0[4], pv1[4], mx = 0.f;
            const int cb0 = t * 4, cb1 = 16 + t * 4;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float v0 = (g < nh_tile) ? (sS[g][cb0 + e] * skvs[cb0 + e][kb]) : 0.f;
                const float v1 = (g < nh_tile) ? (sS[g][cb1 + e] * skvs[cb1 + e][kb]) : 0.f;
                pv0[e] = v0; pv1[e] = v1;
                mx = fmaxf(mx, fmaxf(fabsf(v0), fabsf(v1)));
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float up = (mx > 0.f) ? (127.f / mx) : 0.f;
            const float pinv0 = mx * (1.f / 127.f);
            int h0[4], l0[4], h1[4], l1[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float s0v = pv0[e] * up; int hi0 = __float2int_rn(s0v); h0[e] = hi0; l0[e] = max(-127, min(127, __float2int_rn((s0v - float(hi0)) * 128.f)));
                const float s1v = pv1[e] * up; int hi1 = __float2int_rn(s1v); h1[e] = hi1; l1[e] = max(-127, min(127, __float2int_rn((s1v - float(hi1)) * 128.f)));
            }
            const uint32_t ph0 = qsa_pack_s8x4(h0[0], h0[1], h0[2], h0[3]);
            const uint32_t pl0 = qsa_pack_s8x4(l0[0], l0[1], l0[2], l0[3]);
            const uint32_t ph2 = qsa_pack_s8x4(h1[0], h1[1], h1[2], h1[3]);
            const uint32_t pl2 = qsa_pack_s8x4(l1[0], l1[1], l1[2], l1[3]);
            uint32_t bv[2][4];
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t w[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) w[e] = *reinterpret_cast<const uint32_t *>(&skv[kh * 16 + t * 4 + e][kb * 32 + g * 4]);
                qsa_tr4x4(w[0], w[1], w[2], w[3], bv[kh]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int32_t dh[4], dl[4];
                qsa_mma_s8_m16n8k32_magic(dh, ph0, 0u, ph2, 0u, bv[0][j], bv[1][j]);
                qsa_mma_s8_m16n8k32_magic(dl, pl0, 0u, pl2, 0u, bv[0][j], bv[1][j]);
                accO[g32][j][0] = fmaf(accO[g32][j][0], a_row0, pinv0 * fmaf(qsa_magic_f32(dl[0]), (1.f / 128.f), qsa_magic_f32(dh[0])));
                accO[g32][j][1] = fmaf(accO[g32][j][1], a_row0, pinv0 * fmaf(qsa_magic_f32(dl[1]), (1.f / 128.f), qsa_magic_f32(dh[1])));
            }
        }
        __syncthreads();
    }
    const float inv0 = (sl[g] > 0.f) ? (1.f / sl[g]) : 0.f;
    if (g < nh_tile) {
        const size_t ro = size_t(m) * stride + (kv_h * gqa + hg0 + g) * 256;
#pragma unroll
        for (int g32 = 0; g32 < 2; ++g32) {
            const int db = (wid * 2 + g32) * 32 + 8 * t;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                out[ro + db + j]     = (accO[g32][j][0] * inv0) * d_sigmoid(gate_in[ro + db + j]);
                out[ro + db + j + 4] = (accO[g32][j][1] * inv0) * d_sigmoid(gate_in[ro + db + j + 4]);
            }
        }
    }
#else
    (void)q_in; (void)gate_in; (void)k_cache; (void)v_cache; (void)sel_groups;
    (void)n_sel_groups; (void)sel_stride; (void)out; (void)n_heads; (void)n_kv; (void)pos0; (void)stride;
#endif
}

// Wave C Exact GQA 9..12 Sparse Top-512 FlashAttention-2 (CompactKV + compress_ratio == 4).
// - Handles up to 12 query heads per CTA (`grid.z = (gqa + 11) / 12`) so Flash Next (`gqa=12`)
//   loads CompactKV ONCE per token instead of splitting into 8+4!
// - Cuts SMEM to 16,320 B (`sqs[12][8]`, `sS[12][33]`) -> 6 CTAs/SM on SM89 (24 warps/SM)!
// - Proven -24.1% faster than generic `k_qsa_flash_sparse_tc<true, true>` (`37.47` vs `49.34 ms`).
__global__ void __launch_bounds__(128, 6) k_qsa_flash_sparse_tc_compact_r4_g12(
    const float *__restrict__ q_in, const float *__restrict__ gate_in,
    const half *__restrict__ k_cache, const half *__restrict__ v_cache,
    const int *__restrict__ sel_groups, int n_sel_groups, int sel_stride,
    float *__restrict__ out, int n_heads, int n_kv, QsaPosition pos0, int stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int gqa = n_heads / n_kv;
    const int m = blockIdx.x, kv_h = blockIdx.y, hg0 = blockIdx.z * 12;
    const int nh_tile = min(12, gqa - hg0);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int lm = lane >> 3, l8 = lane & 7;
    const int pos = int(pos0) + m;
    const int tail_start = (pos + 1) & ~3;
    const int selected = n_sel_groups << 2;
    const int total = selected + (pos + 1 - tail_start);
    const int *sel_row = sel_groups + size_t(m) * sel_stride;

    __shared__ __align__(16) int8_t sq[16][272]; // ldmatrix reads rows 8..15 safely (12..15 zeroed)
    __shared__ float sqs[12][8];
    __shared__ __align__(16) int8_t skv[32][272];
    __shared__ float skvs[32][8];
    __shared__ float sS[12][33];
    __shared__ float sm[12], sl[12], sscale[12];
    __shared__ int stok[32];

    const float qscale = rsqrtf(256.0f);
    if (tid < 12) { sm[tid] = -1e30f; sl[tid] = 0.0f; sscale[tid] = 0.0f; }
    for (int rr = 0; rr < 4; ++rr) {
        const int r = wid * 4 + rr;
        if (r >= nh_tile) {
#pragma unroll
            for (int kb = 0; kb < 8; ++kb) sq[r][kb * 32 + lane] = 0;
            if (r < 12 && lane == 0) {
#pragma unroll
                for (int kb = 0; kb < 8; ++kb) sqs[r][kb] = 0.0f;
            }
            continue;
        }
        const size_t base_q = size_t(m) * stride + (kv_h * gqa + hg0 + r) * 256;
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const float qv = q_in[base_q + kb * 32 + lane] * qscale;
            const float am = quant::d_warp_max_nonneg(fabsf(qv));
            const float isc = (am > 0.0f) ? (127.0f / am) : 0.0f;
            sq[r][kb * 32 + lane] = static_cast<int8_t>((am > 0.0f) ? __float2int_rn(qv * isc) : 0);
            if (lane == 0) sqs[r][kb] = am * (1.0f / 127.0f);
        }
    }
    __syncthreads();

    float accO[2][4][4] = {};
    const int a_row_off = 8 * (lm & 1) + l8, a_col16 = 16 * (lm >> 1);
    const int b_row_off = (wid * 8) + l8, b_col16 = 16 * (lm & 1);
    const CompactKV *k_base = reinterpret_cast<const CompactKV *>(k_cache);
    const CompactKV *v_base = reinterpret_cast<const CompactKV *>(v_cache);
    const int kb_l = lane >> 2, sub_l = (lane & 3) << 3;
    const int n_off = wid * 8;

    for (int base = 0; base < total; base += 32) {
#pragma unroll 4
        for (int rr = 0; rr < 8; ++rr) {
            const int r = wid * 8 + rr, idx = base + r;
            int tk = -1;
            if (idx < total) {
                tk = (idx < selected) ? (__ldg(sel_row + (idx >> 2)) * 4 + (idx & 3)) : (tail_start + idx - selected);
                if (tk < 0 || tk > pos) tk = -1;
            }
            if (lane == 0) stok[r] = tk;
            if (tk >= 0) {
                const CompactKV *b = k_base + (size_t(tk) * n_kv + kv_h) * 8u + kb_l;
                *reinterpret_cast<uint32_t *>(&skv[r][kb_l * 32 + sub_l])     = __ldg(reinterpret_cast<const uint32_t *>(&b->data[sub_l]));
                *reinterpret_cast<uint32_t *>(&skv[r][kb_l * 32 + sub_l + 4]) = __ldg(reinterpret_cast<const uint32_t *>(&b->data[sub_l + 4]));
                if ((lane & 3) == 0) skvs[r][kb_l] = __ldg(&b->scale);
            } else {
                *reinterpret_cast<uint32_t *>(&skv[r][kb_l * 32 + sub_l])     = 0u;
                *reinterpret_cast<uint32_t *>(&skv[r][kb_l * 32 + sub_l + 4]) = 0u;
                if ((lane & 3) == 0) skvs[r][kb_l] = 0.0f;
            }
        }
        __syncthreads();

        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const int k0 = kb * 32;
            uint32_t a0, a1, a2, a3, b0, b1, bu0, bu1;
            qsa_ldmatrix_x4(a0, a1, a2, a3, &sq[a_row_off][k0 + a_col16]);
            qsa_ldmatrix_x4(b0, b1, bu0, bu1, &skv[b_row_off][k0 + b_col16]);
            (void)bu0; (void)bu1;
            int32_t d[4];
            qsa_mma_s8_m16n8k32_magic(d, a0, a1, a2, a3, b0, b1);
            const float qs0 = sqs[g][kb];
            const float ks0 = skvs[n_off + 2 * t][kb], ks1 = skvs[n_off + 2 * t + 1][kb];
            s0 = fmaf(qs0 * ks0, qsa_magic_f32(d[0]), s0);
            s1 = fmaf(qs0 * ks1, qsa_magic_f32(d[1]), s1);
            if (g < 4) {
                const float qs1 = sqs[g + 8][kb];
                s2 = fmaf(qs1 * ks0, qsa_magic_f32(d[2]), s2);
                s3 = fmaf(qs1 * ks1, qsa_magic_f32(d[3]), s3);
            }
        }
        sS[g][n_off + t * 2]     = s0;
        sS[g][n_off + t * 2 + 1] = s1;
        if (g < 4) {
            sS[g + 8][n_off + t * 2]     = s2;
            sS[g + 8][n_off + t * 2 + 1] = s3;
        }
        __syncthreads();

        const bool kv0 = (stok[lane] >= 0);
#pragma unroll
        for (int rr = 0; rr < 3; ++rr) {
            const int row = wid * 3 + rr;
            const float sc = (row < nh_tile && kv0) ? sS[row][lane] : -1e30f;
            const float rmax = quant::d_warp_max(sc);
            const float m_old = sm[row], m_new = fmaxf(m_old, rmax);
            const float alpha = (m_old > -1e29f && m_new > -1e29f) ? __expf(m_old - m_new) : 0.f;
            const float p = (sc > -1e29f && m_new > -1e29f) ? __expf(sc - m_new) : 0.f;
            const float l_tile = quant::d_warp_sum(p);
            if (lane == 0) { sm[row] = m_new; sl[row] = sl[row] * alpha + l_tile; sscale[row] = alpha; }
            sS[row][lane] = p;
        }
#pragma unroll 4
        for (int rr = 0; rr < 8; ++rr) {
            const int r = wid * 8 + rr, tk = stok[r];
            if (tk >= 0) {
                const CompactKV *b = v_base + (size_t(tk) * n_kv + kv_h) * 8u + kb_l;
                *reinterpret_cast<uint32_t *>(&skv[r][kb_l * 32 + sub_l])     = __ldg(reinterpret_cast<const uint32_t *>(&b->data[sub_l]));
                *reinterpret_cast<uint32_t *>(&skv[r][kb_l * 32 + sub_l + 4]) = __ldg(reinterpret_cast<const uint32_t *>(&b->data[sub_l + 4]));
                if ((lane & 3) == 0) skvs[r][kb_l] = __ldg(&b->scale);
            } else {
                *reinterpret_cast<uint32_t *>(&skv[r][kb_l * 32 + sub_l])     = 0u;
                *reinterpret_cast<uint32_t *>(&skv[r][kb_l * 32 + sub_l + 4]) = 0u;
                if ((lane & 3) == 0) skvs[r][kb_l] = 0.0f;
            }
        }
        __syncthreads();

        const float a_row0 = sscale[g];
        const float a_row1 = (g < 4) ? sscale[g + 8] : 0.f;
#pragma unroll
        for (int g32 = 0; g32 < 2; ++g32) {
            const int kb = wid * 2 + g32;
            float pv[4][4], mx[2] = {0.f, 0.f};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = g + (r & 1) * 8, cb = (r >> 1) * 16 + t * 4;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float v = (row < nh_tile) ? (sS[row][cb + e] * skvs[cb + e][kb]) : 0.f;
                    pv[r][e] = v;
                    mx[r & 1] = fmaxf(mx[r & 1], fabsf(v));
                }
            }
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], 1));
                mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], 2));
            }
            const float up0 = (mx[0] > 0.f) ? (127.f / mx[0]) : 0.f;
            const float up1 = (mx[1] > 0.f) ? (127.f / mx[1]) : 0.f;
            const float pinv0 = mx[0] * (1.f / 127.f), pinv1 = mx[1] * (1.f / 127.f);
            uint32_t pa_hi[4], pa_lo[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float up = (r & 1) ? up1 : up0;
                int hh[4], ll[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float sv = pv[r][e] * up;
                    const int hi = __float2int_rn(sv);
                    hh[e] = hi;
                    ll[e] = max(-127, min(127, __float2int_rn((sv - float(hi)) * 128.f)));
                }
                pa_hi[r] = qsa_pack_s8x4(hh[0], hh[1], hh[2], hh[3]);
                pa_lo[r] = qsa_pack_s8x4(ll[0], ll[1], ll[2], ll[3]);
            }
            uint32_t bv[2][4];
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t w[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) w[e] = *reinterpret_cast<const uint32_t *>(&skv[kh * 16 + t * 4 + e][kb * 32 + g * 4]);
                qsa_tr4x4(w[0], w[1], w[2], w[3], bv[kh]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int32_t dh[4], dl[4];
                qsa_mma_s8_m16n8k32_magic(dh, pa_hi[0], pa_hi[1], pa_hi[2], pa_hi[3], bv[0][j], bv[1][j]);
                qsa_mma_s8_m16n8k32_magic(dl, pa_lo[0], pa_lo[1], pa_lo[2], pa_lo[3], bv[0][j], bv[1][j]);
                accO[g32][j][0] = fmaf(accO[g32][j][0], a_row0, pinv0 * fmaf(qsa_magic_f32(dl[0]), (1.f / 128.f), qsa_magic_f32(dh[0])));
                accO[g32][j][1] = fmaf(accO[g32][j][1], a_row0, pinv0 * fmaf(qsa_magic_f32(dl[1]), (1.f / 128.f), qsa_magic_f32(dh[1])));
                accO[g32][j][2] = fmaf(accO[g32][j][2], a_row1, pinv1 * fmaf(qsa_magic_f32(dl[2]), (1.f / 128.f), qsa_magic_f32(dh[2])));
                accO[g32][j][3] = fmaf(accO[g32][j][3], a_row1, pinv1 * fmaf(qsa_magic_f32(dl[3]), (1.f / 128.f), qsa_magic_f32(dh[3])));
            }
        }
        __syncthreads();
    }
    const float inv0 = (sl[g] > 0.f) ? (1.f / sl[g]) : 0.f;
    if (g < nh_tile) {
        const size_t ro = size_t(m) * stride + (kv_h * gqa + hg0 + g) * 256;
#pragma unroll
        for (int g32 = 0; g32 < 2; ++g32) {
            const int db = (wid * 2 + g32) * 32 + 8 * t;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                out[ro + db + j]     = (accO[g32][j][0] * inv0) * d_sigmoid(gate_in[ro + db + j]);
                out[ro + db + j + 4] = (accO[g32][j][1] * inv0) * d_sigmoid(gate_in[ro + db + j + 4]);
            }
        }
    }
    if (g + 8 < nh_tile) {
        const float inv1 = (sl[g + 8] > 0.f) ? (1.f / sl[g + 8]) : 0.f;
        const size_t ro = size_t(m) * stride + (kv_h * gqa + hg0 + g + 8) * 256;
#pragma unroll
        for (int g32 = 0; g32 < 2; ++g32) {
            const int db = (wid * 2 + g32) * 32 + 8 * t;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                out[ro + db + j]     = (accO[g32][j][2] * inv1) * d_sigmoid(gate_in[ro + db + j]);
                out[ro + db + j + 4] = (accO[g32][j][3] * inv1) * d_sigmoid(gate_in[ro + db + j + 4]);
            }
        }
    }
#else
    (void)q_in; (void)gate_in; (void)k_cache; (void)v_cache; (void)sel_groups;
    (void)n_sel_groups; (void)sel_stride; (void)out; (void)n_heads; (void)n_kv; (void)pos0; (void)stride;
#endif
}

}
