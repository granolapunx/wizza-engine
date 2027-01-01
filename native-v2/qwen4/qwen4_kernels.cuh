// Wizza Native Qwen4 / Flash Next Engine — Model-Specific CUDA Kernels
// Implements the exact HuggingFace Apache-2.0 qwen4_exp mathematical operators:
//   1. GroupRMSNorm (4-stream HC & PLE norms, pre-baked GGUF weights)
//   2. Hyper-Connection Gated Residual Read-Mix & Write-Inject
//   3. PLE Signed-Sqrt Cross-Gate + Dilated Depthwise Causal Conv1D (dilation=3)
//   4. Gated DeltaNet Causal Conv1D + Fused Delta-Rule Recurrence + Gated RMSNorm
//   5. Qwen Sparse Attention (Per-Head Q/K Norm + Partial NeoX RoPE + Micro-Block Indexer + Flash GQA)
//   6. Sparse MoE Softmax Top-K Router + SwiGLU + Shared Expert Sigmoid Gate
//   7. GPU Argmax & Top-K Logits Extraction
// 100% Wizza-authored. Zero Strata, zero llama.cpp.
#pragma once

#include "../runtime/src/kernels/wizza_quants.cuh"
#include "../runtime/src/runtime/pdl.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace wizza {
namespace qwen4 {

// Hopper/Blackwell (SM 90+) Programmatic Dependent Launch (PDL) fence helpers.
// Backed by wizza::runtime::pdl_trigger() / pdl_wait() (real cudaLaunchKernelEx attribute).
#define WIZZA_PDL_SIGNAL() ::wizza::runtime::pdl_trigger()
#define WIZZA_PDL_WAIT()   ::wizza::runtime::pdl_wait()

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}
__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float d_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// ----------------------------------------------------------------------------
// 1. Group RMSNorm: normalizes each group of `G` floats independently.
//    Grid = (n_groups, M), Block = 256.
//    `w` has length `n_groups * G` (GGUF already pre-bakes 1+w!).
// ----------------------------------------------------------------------------
__global__ void k_group_rmsnorm(
    const float *x, const float *w, float *y,
    int n_groups, int G, int stride, float eps) {
    int g = blockIdx.x;
    int m = blockIdx.y;
    const float *xm = x + size_t(m) * stride + g * G;
    const float *wg = w + g * G;
    float *ym = y + size_t(m) * stride + g * G;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < G; i += blockDim.x) {
        float v = xm[i];
        ss = fmaf(v, v, ss);
    }
    __shared__ float smem[8];
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    ss = quant::d_warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        t = quant::d_warp_sum(t);
        if (lane == 0) smem[0] = rsqrtf(t / float(G) + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = threadIdx.x; i < G; i += blockDim.x) {
        ym[i] = xm[i] * inv * wg[i];
    }
}

// ----------------------------------------------------------------------------
// 2. Hyper-Connection (Gated Residual) Helpers
//    - k_scale_silu: y[i] = silu(x[i] * inv_c)  (for hc_down output, inv_c = 0.25)
//    - k_hc_read_mix: h_in[m, j] = (1/C) * sum_{c=0..C-1} sigmoid(up[m, c*H+j]) * hn[m, c*H+j]
//    - k_hc_write_inject: H_state[m, c*H+j] += (2 * sigmoid(inj_raw[m, c] * inv_c)) * sub_out[m, j]
// ----------------------------------------------------------------------------
__global__ void k_scale_silu(float *x, int n, int stride, float scale) {
    int m = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[size_t(m) * stride + i] * scale;
        x[size_t(m) * stride + i] = d_silu(v);
    }
}

__global__ void k_hc_read_mix(
    const float *hn, const float *up_logits, float *h_in,
    int H, int C, int hc_stride, int h_stride) {
    int m = blockIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;
    const float *hnm = hn + size_t(m) * hc_stride;
    const float *upm = up_logits + size_t(m) * hc_stride;
    float s = 0.0f;
    for (int c = 0; c < C; ++c) {
        float gate = d_sigmoid(upm[c * H + j]);
        s = fmaf(gate, hnm[c * H + j], s);
    }
    h_in[size_t(m) * h_stride + j] = s / float(C);
}

__global__ void k_hc_write_inject(
    float *H_state, const float *sub_out, const float *inj_raw,
    int H, int C, int hc_stride, int h_stride, int inj_stride) {
    int m = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C * H;
    if (idx >= total) return;
    int c = idx / H;
    int j = idx - c * H;
    float w = 2.0f * d_sigmoid(inj_raw[size_t(m) * inj_stride + c] / float(C));
    H_state[size_t(m) * hc_stride + idx] += w * sub_out[size_t(m) * h_stride + j];
}

// Fused HC write-inject adding CPU cold-miss output (`cpu_out`, optional) + GPU `sub_out` directly!
__global__ void k_hc_write_inject_add_cpu(
    float *H_state, const float *sub_out, const float *cpu_out, const float *inj_raw,
    int H, int C, int hc_stride, int h_stride, int inj_stride) {
    int m = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C * H;
    if (idx >= total) return;
    int c = idx / H;
    int j = idx - c * H;
    float w = 2.0f * d_sigmoid(inj_raw[size_t(m) * inj_stride + c] / float(C));
    float val = sub_out[size_t(m) * h_stride + j] + (cpu_out ? cpu_out[size_t(m) * h_stride + j] : 0.0f);
    H_state[size_t(m) * hc_stride + idx] += w * val;
}

// Expand initial token embedding `[H]` to `C` identical streams `[C * H]`.
__global__ void k_expand_streams(const float *emb, float *H_state, int H, int C, int h_stride, int hc_stride) {
    int m = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * H) return;
    int j = idx % H;
    H_state[size_t(m) * hc_stride + idx] = emb[size_t(m) * h_stride + j];
}

// ----------------------------------------------------------------------------
// 3. PLE (Per-Layer Embedding) Signed-Sqrt Cross-Gate & Dilated Conv1D
//    - Computes per-stream gate_c = sigmoid(copysign(sqrt(max(|dot(kn[c], qn[c])/sqrt(H)|, 1e-6)), dot))
//    - gv[c, j] = gate_c * val[j]
//    - Dilated causal conv1d (K=4, dilation=3 => ring buffer of 9 past gv_norm vectors!)
//    - H_state += gv + silu(conv_out)
// ----------------------------------------------------------------------------
__global__ void k_ple_cross_gate(
    const float *key_norm, const float *qry_norm, const float *val,
    float *gv_out, int H, int C, int hc_stride, int h_stride) {
    int c = blockIdx.x;
    int m = blockIdx.y;
    const float *kn = key_norm + size_t(m) * hc_stride + c * H;
    const float *qn = qry_norm + size_t(m) * hc_stride + c * H;
    const float *vm = val + size_t(m) * h_stride;
    float *out = gv_out + size_t(m) * hc_stride + c * H;

    float dot = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) dot = fmaf(kn[i], qn[i], dot);
    __shared__ float smem[8];
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    dot = quant::d_warp_sum(dot);
    if (lane == 0) smem[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        t = quant::d_warp_sum(t);
        if (lane == 0) {
            float sc = t * rsqrtf(float(H));
            float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
            float signed_sq = (sc > 0.0f) ? mag : ((sc < 0.0f) ? -mag : 0.0f);
            smem[0] = d_sigmoid(signed_sq);
        }
    }
    __syncthreads();
    float g = smem[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) out[i] = g * vm[i];
}

// Sequential over M tokens (M <= 8) for dilated causal depthwise conv1d (kernel=4, dilation=3, hist_len=9).
// `w_conv` is converted to F32 `[HC_DIM, 4]` (row-major: w_conv[ch * 4 + k], k=0 oldest .. k=3 newest!).
// `hist` has shape `[9, HC_DIM]` where hist[0] is oldest (t-9) .. hist[8] is t-1!
__global__ void k_ple_dilated_conv_add(
    float *H_state, const float *gv, const float *gv_norm,
    const float *w_conv, float *hist,
    int HC_DIM, int M, int hc_stride) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= HC_DIM) return;
    float w0 = w_conv[ch * 4 + 0];
    float w1 = w_conv[ch * 4 + 1];
    float w2 = w_conv[ch * 4 + 2];
    float w3 = w_conv[ch * 4 + 3];

    float hbuf[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) hbuf[k] = hist[size_t(k) * HC_DIM + ch];

    for (int m = 0; m < M; ++m) {
        float cur = gv_norm[size_t(m) * hc_stride + ch];
        if (H_state) {
            // Taps at t-9 (hbuf[0]), t-6 (hbuf[3]), t-3 (hbuf[6]), t (cur)
            float acc = w0 * hbuf[0] + w1 * hbuf[3] + w2 * hbuf[6] + w3 * cur;
            float out = gv[size_t(m) * hc_stride + ch] + d_silu(acc);
            H_state[size_t(m) * hc_stride + ch] += out;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) hbuf[k] = hbuf[k + 1];
        hbuf[8] = cur;
    }

#pragma unroll
    for (int k = 0; k < 9; ++k) hist[size_t(k) * HC_DIM + ch] = hbuf[k];
}

// ----------------------------------------------------------------------------
// 4. Gated DeltaNet: Causal Conv1D (k=4, dilation=1) + SiLU, then Fused Delta-Rule Recurrence
//    `conv_hist` has shape `[3, conv_dim]` (oldest to newest: t-3, t-2, t-1).
//    `w_conv` has shape `[conv_dim, 4]` (F32).
// ----------------------------------------------------------------------------
struct CommitWeights {
    const float *conv, *a, *bias, *norm, *index;
};

template<bool Grouped=false>
__global__ void k_gdn_conv1d_silu(
    float *qkv, const float *w_conv, float *conv_hist,
    int conv_dim, int M, int qkv_stride, const CommitWeights *table=nullptr) {
    if constexpr (Grouped) {
        qkv+=size_t(blockIdx.y)*16*qkv_stride;
        conv_hist+=size_t(blockIdx.y)*3*conv_dim;
        w_conv=table[blockIdx.y].conv;
    }
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim) return;
    float w0 = w_conv[ch * 4 + 0];
    float w1 = w_conv[ch * 4 + 1];
    float w2 = w_conv[ch * 4 + 2];
    float w3 = w_conv[ch * 4 + 3];
    float h0 = conv_hist[0 * conv_dim + ch];
    float h1 = conv_hist[1 * conv_dim + ch];
    float h2 = conv_hist[2 * conv_dim + ch];

    for (int m = 0; m < M; ++m) {
        float x = qkv[size_t(m) * qkv_stride + ch];
        float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        qkv[size_t(m) * qkv_stride + ch] = d_silu(y);
        h0 = h1; h1 = h2; h2 = x;
    }
    conv_hist[0 * conv_dim + ch] = h0;
    conv_hist[1 * conv_dim + ch] = h1;
    conv_hist[2 * conv_dim + ch] = h2;
}

// Fused Gated DeltaNet Recurrence + Gated RMSNorm!
// Grid = (n_v_heads), Block = 128 (exact 1 thread per V-column j in 0..127!).
// State `S` has shape `[n_v_heads, 128, 128]` (FP32, row-major S[hv][i][j]).
// Processes `M` tokens sequentially inside one single kernel launch (zero per-token launch overhead!).
// For D=128, each lane owns one column of the recurrent matrix. Reuse
// that column across the block and write it back once, in the original
// FP32 recurrence order. The generic implementation is the test oracle.
template<bool LocalColumn=false,bool Grouped=false>
__global__ void k_gdn_recurrence_fused(
    const float *qkv, const float *z_gate,
    const float *alpha_in, const float *beta_in,
    const float *ssm_a, const float *dt_bias, const float *ssm_norm_w,
    float *S_all, float *o_out,
    int n_kh, int n_vh, int D, int M,
    int qkv_stride, int z_stride, int ab_stride, int o_stride, float eps, const float *initial = nullptr, const CommitWeights *table=nullptr) {
    if constexpr (Grouped) {
        const auto i=blockIdx.y;
        qkv+=size_t(i)*16*qkv_stride;
        alpha_in+=size_t(i)*16*ab_stride;
        beta_in+=size_t(i)*16*ab_stride;
        S_all+=size_t(i)*n_vh*D*D;
        ssm_a=table[i].a; dt_bias=table[i].bias; ssm_norm_w=table[i].norm;
    }
    const int hv = blockIdx.x;
    const int j  = threadIdx.x; // 0..127
    if (j >= D) return;

    // GGUF qwen4exp stores V-heads tiled across K-head groups: hk = hv % n_kh!
    const int hk = hv % n_kh;
    const int key_dim = n_kh * D;
    float *S = S_all + size_t(hv) * D * D;
    float column[LocalColumn ? 128 : 1];
    if (LocalColumn) {
        const float *src=initial ? initial+size_t(hv)*128*128 : S;
#pragma unroll
        for(int i=0;i<128;++i) column[i]=src[i*128+j];
    }
    const float a_val = ssm_a[hv]; // pre-baked -exp(A_log)
    const float dt_b  = dt_bias[hv];
    const float nw    = ssm_norm_w[j];
    const float inv_sqrt_d = rsqrtf(float(D));

    __shared__ float sq[128], sk[128], so[128];
    __shared__ float s_red[4];

    for (int m = 0; m < M; ++m) {
        const float *qkv_m = qkv + size_t(m) * qkv_stride;
        const float *q_ptr = qkv_m + hk * D;
        const float *k_ptr = qkv_m + key_dim + hk * D;
        const float *v_ptr = qkv_m + 2 * key_dim + hv * D;

        // 1. L2-normalize Q and K per head (eps=1e-6), scale Q by 1/sqrt(D)
        float qj = q_ptr[j];
        float kj = k_ptr[j];
        float q2 = quant::d_warp_sum(qj * qj);
        float k2 = quant::d_warp_sum(kj * kj);
        int wid = j >> 5, lane = j & 31;
        if (lane == 0) s_red[wid] = q2;
        __syncthreads();
        float q_norm = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f) * inv_sqrt_d;
        __syncthreads();
        if (lane == 0) s_red[wid] = k2;
        __syncthreads();
        float k_norm = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f);

        sq[j] = qj * q_norm;
        sk[j] = kj * k_norm;
        __syncthreads();

        // 2. Decay & beta scalars
        float g_val = a_val * d_softplus(alpha_in[size_t(m) * ab_stride + hv] + dt_b);
        float decay = expf(g_val);
        float beta  = d_sigmoid(beta_in[size_t(m) * ab_stride + hv]);
        float vj    = v_ptr[j];

        // 3. Pass 1: compute kv_mem[j] = sum_i (S[i, j] * decay) * k[i] (NO global write!)
        const float *prev = (m == 0 && initial) ? initial + size_t(hv)*D*D : S;
        float kv_mem = 0.0f;
        if (LocalColumn) {
#pragma unroll
            for (int i=0;i<128;++i)
                kv_mem=fmaf(column[i]*decay,sk[i],kv_mem);
        } else for (int i = 0; i < D; ++i) {
            float s_ij = prev[i * D + j] * decay;
            kv_mem = fmaf(s_ij, sk[i], kv_mem);
        }

        // 4. Pass 2: decay + delta update + single write + read output o[j] = sum_i S_new[i, j] * q[i]
        const float delta_j=(vj-kv_mem)*beta;
        float oj = 0.0f;
        if (LocalColumn) {
#pragma unroll
            for (int i=0;i<128;++i) {
                column[i]=fmaf(sk[i],delta_j,column[i]*decay);
                if(o_out) oj=fmaf(column[i],sq[i],oj);
            }
        } else for (int i = 0; i < D; ++i) {
            float s_new = fmaf(sk[i], delta_j, prev[i * D + j] * decay);
            S[i * D + j] = s_new;
            oj = fmaf(s_new, sq[i], oj);
        }

        // 5. Gated RMSNorm per head: RMSNorm(o, ssm_norm_w) * sigmoid(z)
        // (qwen4_exp output_gate_type == "sigmoid"; skipped when o_out == nullptr during fast state replay!)
        if (o_out) {
            so[j] = oj;
            float o2 = quant::d_warp_sum(oj * oj);
            if (lane == 0) s_red[wid] = o2;
            __syncthreads();
            float o_inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(D) + eps);
            float zj = z_gate[size_t(m) * z_stride + hv * D + j];
            o_out[size_t(m) * o_stride + hv * D + j] = (so[j] * o_inv * nw) * d_sigmoid(zj);
        }
        __syncthreads();
    }
    if (LocalColumn) {
#pragma unroll
        for(int i=0;i<128;++i) S[i*128+j]=column[i];
    }
}

// ----------------------------------------------------------------------------
// 5. Qwen Sparse Attention (QSA) Kernels:
//    - k_qsa_q_norm_rope: split interleaved [Q, Gate] per head, RMSNorm(Q), partial NeoX RoPE(64)
//    - k_qsa_kv_store: RMSNorm(K), partial NeoX RoPE(64), store FP16 K/V into KV cache at pos0+m
//    - k_qsa_idx_q_norm_rope: RMSNorm(idx_q) + partial NeoX RoPE(64)
//    - k_qsa_idx_k_compress: append raw idx_k into 4-token micro-block tail; on every 4th token,
//      compute mean(4) -> RMSNorm(idx_k_norm) -> partial NeoX RoPE at group-start pos -> store FP16 CK!
//    - k_qsa_indexer_scores: score all complete compressed blocks for seq_len > top_k
//    - k_qsa_flash_attn: online-softmax GQA over full 0..pos (if pos < top_k) OR top-512 blocks + tail!
// ----------------------------------------------------------------------------
__device__ __forceinline__ void apply_partial_neox_rope(
    float *vec, int j, int rope_dim, int pos, float theta) {
    const int half_r = rope_dim >> 1;
    if (j < half_r) {
        float freq = powf(theta, -float(2 * j) / float(rope_dim));
        float ang = float(pos) * freq;
        float c = cosf(ang), s = sinf(ang);
        float x0 = vec[j];
        float x1 = vec[j + half_r];
        vec[j]          = x0 * c - x1 * s;
        vec[j + half_r] = x1 * c + x0 * s;
    }
}

// Split `[n_heads, 2 * D]` -> Q_out `[n_heads, D]` (normed + partial RoPE) and Gate `[n_heads, D]`.
// Grid = (n_heads, M), Block = 256.
// A captured target graph can replay at any absolute sequence offset.
// Eager calls and state rollback can still pass a scalar position.
struct QsaPosition {
    int offset;
    const int *current;
    __host__ __device__ QsaPosition(int p, const int *d=nullptr):offset(p),current(d) {}
    __device__ operator int() const { return current ? *current : offset; }
};

__global__ void k_qsa_q_norm_rope(
    const float *qg_in, const float *q_norm_w,
    float *q_out, float *gate_out,
    int n_heads, int D, int rope_dim, QsaPosition pos0, float theta, float eps,
    int qg_stride, int out_stride) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int j = threadIdx.x;
    if (j >= D) return;

    const float *src = qg_in + size_t(m) * qg_stride + h * (2 * D);
    float qv = src[j];
    float gv = src[D + j];

    float q2 = quant::d_warp_sum(qv * qv);
    __shared__ float smem[8], sq[256];
    int wid = j >> 5, lane = j & 31;
    if (lane == 0) smem[wid] = q2;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < (D >> 5)) ? smem[lane] : 0.0f;
        s = quant::d_warp_sum(s);
        if (lane == 0) smem[0] = rsqrtf(s / float(D) + eps);
    }
    __syncthreads();
    sq[j] = qv * smem[0] * q_norm_w[j];
    __syncthreads();
    apply_partial_neox_rope(sq, j, rope_dim, pos0 + m, theta);
    __syncthreads();

    q_out[size_t(m) * out_stride + h * D + j] = sq[j];
    gate_out[size_t(m) * out_stride + h * D + j] = gv;
}

// Norm K + partial RoPE + write K & V into FP16 KV cache `[max_ctx, n_kv, D]`.
// Grid = (n_kv, M), Block = 256.
// QSA only. 32 signed bytes and one FP32 scale per warp. Separate
// instantiations leave the original FP16 dot product free of format checks.
struct CompactKV {
    float scale;
    signed char data[32];
};
static_assert(sizeof(CompactKV)==36);

__device__ inline void store_qsa8(half *dst,size_t i,float value) {
    float v=__half2float(__float2half(value));
    float peak=quant::d_warp_max(fabsf(v));
    peak=__shfl_sync(0xffffffffu,peak,0);
    auto &block=reinterpret_cast<CompactKV*>(dst)[i>>5];
    float scale=peak/127.f;
    if(!(i&31)) block.scale=scale;
    block.data[i&31]=static_cast<signed char>(scale>0.f?__float2int_rn(v/scale):0);
}
template<bool Compact>
__device__ inline float read_qsa(const half *src,size_t offset) {
    if constexpr(Compact) {
        const auto &block=reinterpret_cast<const CompactKV*>(src)[offset>>5];
        return block.scale*float(block.data[offset&31]);
    } else return __half2float(src[offset]);
}
template<bool Compact=false>
__global__ void k_qsa_kv_store(
    const float *k_in, const float *v_in, const float *k_norm_w,
    half *k_cache, half *v_cache,
    int n_kv, int D, int rope_dim, QsaPosition pos0, float theta, float eps,
    int kv_in_stride) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int j = threadIdx.x;
    if (j >= D) return;

    const float *ks = k_in + size_t(m) * kv_in_stride + h * D;
    const float *vs = v_in + size_t(m) * kv_in_stride + h * D;
    float kv = ks[j];
    float k2 = quant::d_warp_sum(kv * kv);
    __shared__ float smem[8], sk[256];
    int wid = j >> 5, lane = j & 31;
    if (lane == 0) smem[wid] = k2;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < (D >> 5)) ? smem[lane] : 0.0f;
        s = quant::d_warp_sum(s);
        if (lane == 0) smem[0] = rsqrtf(s / float(D) + eps);
    }
    __syncthreads();
    sk[j] = kv * smem[0] * k_norm_w[j];
    __syncthreads();
    apply_partial_neox_rope(sk, j, rope_dim, pos0 + m, theta);
    __syncthreads();

    size_t dst_off = (size_t(pos0 + m) * n_kv + h) * D + j;
    if constexpr(Compact) {
        store_qsa8(k_cache,dst_off,sk[j]);
        store_qsa8(v_cache,dst_off,vs[j]);
    } else {
        k_cache[dst_off] = __float2half(sk[j]);
        v_cache[dst_off] = __float2half(vs[j]);
    }
}

// Indexer Q norm + partial RoPE (Grid = (idx_heads=4, M), Block = 128).
__global__ void k_qsa_idx_q_norm_rope(
    float *iq, const float *iq_norm_w,
    int idx_heads, int D, int rope_dim, QsaPosition pos0, float theta, float eps, int stride) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int j = threadIdx.x;
    if (j >= D) return;
    float *ptr = iq + size_t(m) * stride + h * D;
    float v = ptr[j];
    float s2 = quant::d_warp_sum(v * v);
    __shared__ float smem[4], sv[128];
    int wid = j >> 5, lane = j & 31;
    if (lane == 0) smem[wid] = s2;
    __syncthreads();
    float inv = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / float(D) + eps);
    sv[j] = v * inv * iq_norm_w[j];
    __syncthreads();
    apply_partial_neox_rope(sv, j, rope_dim, pos0 + m, theta);
    __syncthreads();
    ptr[j] = sv[j];
}

// Compress incoming indexer K `[M, 128]` into 4-token micro-blocks using `tail_buf[4, 128]`.
// Grid = (1), Block = 128.
template<bool Grouped=false>
__global__ void k_qsa_idx_k_compress(
    const float *ik_in, const float *ik_norm_w,
    float *tail_buf, half *ck_cache,
    int D, int rope_dim, int compress_ratio, QsaPosition pos0, int M,
    float theta, float eps, int in_stride, const CommitWeights *table=nullptr,int blocks=0) {
    if constexpr (Grouped) {
        const auto i=blockIdx.x;
        ik_in+=size_t(i)*16*in_stride;
        tail_buf+=size_t(i)*compress_ratio*D;
        ck_cache+=size_t(i)*blocks*D;
        ik_norm_w=table[i].index;
    }
    int j = threadIdx.x;
    if (j >= D) return;
    __shared__ float smem[4], sk[128];
    int wid = j >> 5, lane = j & 31;

    for (int m = 0; m < M; ++m) {
        int pos = pos0 + m;
        int slot = pos % compress_ratio;
        tail_buf[slot * D + j] = ik_in[size_t(m) * in_stride + j];
        __syncthreads();

        if (slot == compress_ratio - 1) {
            float avg = 0.0f;
            for (int r = 0; r < compress_ratio; ++r) avg += tail_buf[r * D + j];
            avg /= float(compress_ratio);
            float s2 = quant::d_warp_sum(avg * avg);
            if (lane == 0) smem[wid] = s2;
            __syncthreads();
            float inv = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / float(D) + eps);
            sk[j] = avg * inv * ik_norm_w[j];
            __syncthreads();
            int grp = pos / compress_ratio;
            apply_partial_neox_rope(sk, j, rope_dim, grp * compress_ratio, theta);
            __syncthreads();
            ck_cache[size_t(grp) * D + j] = __float2half(sk[j]);
        }
        __syncthreads();
    }
}

// Compute QSA micro-block scores for sparse selection when `seq_len > top_k`.
// Grid = (n_groups, M), Block = 128.
__global__ void k_qsa_idx_score_groups(
    const float *iq, const half *ck_cache, float *scores,
    int idx_heads, int D, int n_groups, QsaPosition pos0, int compress_ratio,
    int iq_stride, int score_stride) {
    int g = blockIdx.x;
    int m = blockIdx.y;
    int j = threadIdx.x;
    int complete_groups = (pos0 + m + 1) / compress_ratio;
    if (g >= complete_groups) {
        if (j == 0) scores[size_t(m) * score_stride + g] = -1e30f;
        return;
    }
    float ck = __half2float(ck_cache[size_t(g) * D + j]);
    const float *iqm = iq + size_t(m) * iq_stride;
    __shared__ float smem[4];
    int wid = j >> 5, lane = j & 31;
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        float d = quant::d_warp_sum(iqm[h * D + j] * ck);
        if (lane == 0) smem[wid] = d;
        __syncthreads();
        if (j == 0) {
            float dot = smem[0] + smem[1] + smem[2] + smem[3];
            total += fmaxf(dot, 0.0f);
        }
        __syncthreads();
    }
    if (j == 0) scores[size_t(m) * score_stride + g] = total * rsqrtf(float(D));
}

// Exact online-softmax GQA FlashAttention + Sigmoid Output Gate!
// If `sel_groups == nullptr` (when seq_len <= top_k = 2048), attends over ALL `0 .. pos0 + m`.
// If `sel_groups != nullptr`, attends over `sel_groups[m, 0..n_sel-1]` expanded by `compress_ratio` + tail tokens!
// Grid = (n_heads, M), Block = 256 (1 thread per head_dim element j in 0..255!).
template<bool Compact=false>
__global__ void k_qsa_flash_attn(
    const float *q_in, const float *gate_in,
    const half *k_cache, const half *v_cache,
    const int *sel_groups, int n_sel_groups, int sel_stride, int compress_ratio,
    float *out, int n_heads, int n_kv, int D, QsaPosition pos0, int stride,
    quant::QAct32 *o_act = nullptr, int o_act_stride = 0) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int j = threadIdx.x;
    if (j >= D) return;

    const int kv_h = h / (n_heads / n_kv);
    const int pos = pos0 + m;
    const float scale = rsqrtf(float(D));
    const float qj = q_in[size_t(m) * stride + h * D + j] * scale;

    float max_s = -1e30f;
    float sum_e = 0.0f;
    float acc_v = 0.0f;

    // Cooperatively stage eight independent dot products per pair of CTA
    // barriers. Evaluate the online softmax in the original token order.
    constexpr int tile=8;
    __shared__ float sums[tile][8];
    const int wid=j>>5, lane=j&31;
    int tail_start=((pos+1)/compress_ratio)*compress_ratio;
    int selected=n_sel_groups*compress_ratio;
    const int n=sel_groups ? selected+(pos+1-tail_start) : pos+1;
    for(int base=0;base<n;base+=tile) {
        float values[tile];
        unsigned active=0;
#pragma unroll
        for(int u=0;u<tile;++u) {
            int idx=base+u;
            int t=idx;
            if (sel_groups && idx<n) {
                if (idx<selected) {
                    int group=sel_groups[size_t(m)*sel_stride+idx/compress_ratio];
                    t=group*compress_ratio+idx%compress_ratio;
                } else t=tail_start+(idx-selected);
            }
            if (idx<n && t>=0 && t<=pos) {
                active|=1u<<u;
                size_t off=(size_t(t)*n_kv+kv_h)*D+j;
                values[u]=read_qsa<Compact>(v_cache,off);
                float dot=quant::d_warp_sum(qj*read_qsa<Compact>(k_cache,off));
                if(!lane) sums[u][wid]=dot;
            }
        }
        __syncthreads();
#pragma unroll
        for(int u=0;u<tile;++u) if(active&(1u<<u)) {
            const float *r=sums[u];
            float score=r[0]+r[1]+r[2]+r[3]+r[4]+r[5]+r[6]+r[7];
            float peak=fmaxf(max_s,score);
            float alpha=expf(max_s-peak), p=expf(score-peak);
            sum_e=sum_e*alpha+p;
            acc_v=acc_v*alpha+p*values[u];
            max_s=peak;
        }
        __syncthreads();
    }

    float o = (sum_e > 0.0f) ? (acc_v / sum_e) : 0.0f;
    float gate = d_sigmoid(gate_in[size_t(m) * stride + h * D + j]);
    const float out_v = o * gate;
    out[size_t(m) * stride + h * D + j] = out_v;
    if (o_act) {
        quant::quantize_warp_32(out_v, o_act + size_t(m) * o_act_stride + ((h * D + j) >> 5), j & 31);
    }
}

// ----------------------------------------------------------------------------
// 6. Sparse MoE Router (Softmax + Top-K + Renormalize) + SwiGLU + Shared Expert Gate
// ----------------------------------------------------------------------------
// Grid = (M), Block = 256 (supports up to 512 experts, 2 experts/thread!).
__global__ void k_moe_router_topk(
    const float *logits, int n_exp, int top_k, int stride,
    int *out_ids, float *out_weights,
    const uint8_t *const *slots=nullptr, unsigned *resident=nullptr) {
    int m = blockIdx.x;
    const float *row = logits + size_t(m) * stride;
    __shared__ float s_probs[512];
    __shared__ float s_max[8];
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;

    float lm = -1e30f;
    for (int e = tid; e < n_exp; e += blockDim.x) lm = fmaxf(lm, row[e]);
    lm = quant::d_warp_max(lm);
    if (lane == 0) s_max[wid] = lm;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_max[lane] : -1e30f;
        v = quant::d_warp_max(v);
        if (lane == 0) s_max[0] = v;
    }
    __syncthreads();
    float gmax = s_max[0];
    __syncthreads(); // s_max is reused for the sum reduction.

    float ls = 0.0f;
    for (int e = tid; e < n_exp; e += blockDim.x) {
        float p = expf(row[e] - gmax);
        s_probs[e] = p;
        ls += p;
    }
    ls = quant::d_warp_sum(ls);
    if (lane == 0) s_max[wid] = ls;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_max[lane] : 0.0f;
        v = quant::d_warp_sum(v);
        if (lane == 0) s_max[0] = v;
    }
    __syncthreads();
    float inv_sum = 1.0f / s_max[0];
    for (int e = tid; e < n_exp; e += blockDim.x) s_probs[e] *= inv_sum;
    __syncthreads();

    // Stable warp-wide top-k. Preserve probability order and lowest-ID ties.
    if (!wid) {
        int *ids=out_ids+size_t(m)*top_k;
        float *wts=out_weights+size_t(m)*top_k;
        float wsum=0.f;
        for(int k=0;k<top_k;++k) {
            int best=INT_MAX; float prob=-1.f;
            for(int e=lane;e<n_exp;e+=32) {
                float p=s_probs[e];
                if(p>prob) {prob=p;best=e;}
            }
#pragma unroll
            for(int step=16;step;step>>=1) {
                float p=__shfl_xor_sync(0xffffffff,prob,step);
                int e=__shfl_xor_sync(0xffffffff,best,step);
                if(p>prob || (p==prob && e<best)) {prob=p;best=e;}
            }
            if(!lane) {ids[k]=best;wts[k]=prob;wsum+=prob;s_probs[best]=-2.f;}
            __syncwarp();
        }
        if(!lane) {
            float inv=wsum>0.f?1.f/wsum:1.f;
            for(int k=0;k<top_k;++k) wts[k]*=inv;
        }
        if(resident) {
            __syncwarp();
            unsigned hit=__ballot_sync(0xffffffffu,lane<top_k && slots[ids[lane]]!=nullptr);
            if(!lane) resident[m]=hit;
        }
    }
}

__global__ void k_swiglu_mul(const float *gate, const float *up, float *out, int N, int stride) {
    int m = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        size_t off = size_t(m) * stride + i;
        out[off] = d_silu(gate[off]) * up[off];
    }
}

// Compute shared expert sigmoid gate and add `sigmoid(dot(w, x)) * sh_out` into `moe_acc`.
// Grid = (M), Block = 256.
__global__ void k_add_shared_expert(
    const float *h_in, const float *w_gate, const float *sh_out, float *moe_acc,
    int H, int h_stride, int w_ty) {
    int m = blockIdx.x;
    const float *hm = h_in + size_t(m) * h_stride;
    const float *sm = sh_out + size_t(m) * h_stride;
    float *am = moe_acc + size_t(m) * h_stride;
    const uint8_t *wb = reinterpret_cast<const uint8_t *>(w_gate);

    float dot = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float wv = (w_ty == 0) ? w_gate[i] :
                   (w_ty == 30 ? quant::d_bf16_at(wb + 2 * i) : quant::d_half_at(wb + 2 * i));
        dot = fmaf(wv, hm[i], dot);
    }
    __shared__ float smem[8];
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    dot = quant::d_warp_sum(dot);
    if (lane == 0) smem[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = quant::d_warp_sum(v);
        if (lane == 0) smem[0] = d_sigmoid(v);
    }
    __syncthreads();
    float g = smem[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        am[i] += g * sm[i];
    }
}

// Fast GPU Argmax over vocab (`248320`) for M rows.
// Grid = (M), Block = 256.
__global__ void k_argmax_vocab(const float *logits, int vocab, int stride, int *out_ids,
                               float *out_scores=nullptr, const int *remap=nullptr) {
    int m = blockIdx.x;
    const float *row = logits + size_t(m) * stride;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = blockIdx.y*blockDim.x+threadIdx.x; i < vocab; i += blockDim.x*gridDim.y) {
        float v = row[i];
        int id = remap ? remap[size_t(m)*stride+i] : i;
        if (v > best_v || (v == best_v && id < best_i)) { best_v = v; best_i = id; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, best_v, off);
        int oi = __shfl_xor_sync(0xffffffff, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        float bv = (lane < 8) ? sv[lane] : -1e30f;
        int bi = (lane < 8) ? si[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, off);
            int oi = __shfl_xor_sync(0xffffffff, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            const unsigned off=m*gridDim.y+blockIdx.y;
            out_ids[off]=bi;
            if(out_scores) out_scores[off]=bv;
        }
    }
}

// ----------------------------------------------------------------------------
// 8. Fused On-GPU Multi-Hit MoE Kernels (M=1 single-token decode: ZERO CPU sync!)
//    Reads `d_layer_slots[d_router_ids[k]]` directly on GPU:
//      - nullptr => cold miss (computed in parallel by 12-core AVX2 CpuMoePool!)
//      - non-null => VRAM hot hit (all top_k hits executed in just 3 launches/layer!)
// ----------------------------------------------------------------------------
template <int TY>
__global__ void k_moe_hits_gate_up_swiglu(
    const uint8_t *const *layer_slots, const int *router_ids,
    size_t off_u, size_t row_stride,
    const quant::QAct32 *act, float *mid_out, int moe_ffn, int H, int top_k) {
    int k = blockIdx.y;
    if (k >= top_k) return;
    int e = router_ids[k];
    const uint8_t *base = layer_slots[e];
    if (!base) return; // Cold miss -> handled on CPU!
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= moe_ffn) return;
    const quant::QAct32 *ap[1] = {act};
    float ag[1] = {0.0f}, au[1] = {0.0f};
    quant::warp_gemv_dual_row_dp4a<TY, 1>(base + size_t(r) * row_stride, base + off_u + size_t(r) * row_stride, H, ap, ag, au, lane);
    float sg = quant::d_warp_sum(ag[0]);
    float su = quant::d_warp_sum(au[0]);
    if (lane == 0) {
        mid_out[size_t(k) * moe_ffn + r] = d_silu(sg) * su;
    }
}

// Quantize intermediate `mid_out[k, 0..moe_ffn-1]` -> `act_ffn[k, 0..moe_ffn/32-1]` for all GPU-hit slots!
// Grid = ((moe_ffn + 255) / 256, top_k), Block = 256.
__global__ void k_moe_hits_quant_mid(
    const uint8_t *const *layer_slots, const int *router_ids,
    const float *mid_in, quant::QAct32 *act_out, int moe_ffn, int act_stride, int top_k) {
    int k = blockIdx.y;
    if (k >= top_k) return;
    if (!layer_slots[router_ids[k]]) return;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= moe_ffn) return;
    quant::quantize_warp_32(mid_in[size_t(k) * moe_ffn + i], act_out + size_t(k) * act_stride + (i >> 5), i & 31);
}

// Compute shared expert gate scalar `d_sh_gate_s[m] = sigmoid(dot(w_gate, h_in[m]))` (tiny 1-block kernel).
__global__ void k_compute_shexp_gate_scalar(
    const float *h_in, const void *w_gate, float *out_scalar, int H, int h_stride, int w_ty) {
    int m = blockIdx.x;
    const float *hm = h_in + size_t(m) * h_stride;
    const uint8_t *wb = static_cast<const uint8_t *>(w_gate);
    const float *wf = static_cast<const float *>(w_gate);
    float dot = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float wv = (w_ty == 0) ? wf[i] :
                   (w_ty == 30 ? quant::d_bf16_at(wb + 2 * i) : quant::d_half_at(wb + 2 * i));
        dot = fmaf(wv, hm[i], dot);
    }
    __shared__ float smem[8];
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    dot = quant::d_warp_sum(dot);
    if (lane == 0) smem[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = quant::d_warp_sum(v);
        if (lane == 0) out_scalar[m] = d_sigmoid(v);
    }
}

// Fused Down-Projection + Weighted Reduce across ALL GPU-hit experts + Shared Expert Add!
// Grid = ((H + 3) / 4), Block = 128 (4 warps = 4 output rows/block).
template <int TY>
__global__ void k_moe_hits_down_add_shexp(
    const uint8_t *const *layer_slots, const int *router_ids, const float *router_wts,
    size_t off_d, size_t row_stride,
    const quant::QAct32 *act_ffn, int act_stride,
    const float *sh_out, const float *sh_gate_scalar,
    float *sub_out, int H, int moe_ffn, int top_k) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= H) return;
    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int e = router_ids[k];
        const uint8_t *base = layer_slots[e];
        if (!base) continue;
        const quant::QAct32 *ap[1] = {act_ffn + size_t(k) * act_stride};
        float acc[1] = {0.0f};
        quant::warp_gemv_row_dp4a<TY, 1>(base + off_d + size_t(r) * row_stride, moe_ffn, ap, acc, lane);
        total += router_wts[k] * quant::d_warp_sum(acc[0]);
    }
    if (lane == 0) {
        sub_out[r] = total + (*sh_gate_scalar) * sh_out[r];
    }
}

// Half-warp (16-thread) M=1 Down-Projection for moe_ffn <= 512 (zero idle lanes on Qwen4!).
template <int TY>
__global__ void k_moe_hits_down_half16(
    const uint8_t *const *layer_slots, const int *router_ids, const float *router_wts,
    size_t off_d, size_t row_stride,
    const quant::QAct32 *act_ffn, int act_stride,
    const float *sh_out, const float *sh_gate_scalar,
    float *sub_out, int H, int moe_ffn, int top_k) {
    const int half_id = threadIdx.x >> 4;
    const int lane16  = threadIdx.x & 15;
    const int r = blockIdx.x * 4 + half_id;
    if (r >= H) return;
    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int e = router_ids[k];
        const uint8_t *base = layer_slots[e];
        if (!base) continue;
        const quant::QAct32 *ap[1] = {act_ffn + size_t(k) * act_stride};
        float acc[1] = {0.0f};
        quant::warp_gemv_row_dp4a<TY, 1>(base + off_d + size_t(r) * row_stride, moe_ffn, ap, acc, lane16);
        float s = acc[0];
        s += __shfl_xor_sync(0xffffffff, s, 8);
        s += __shfl_xor_sync(0xffffffff, s, 4);
        s += __shfl_xor_sync(0xffffffff, s, 2);
        s += __shfl_xor_sync(0xffffffff, s, 1);
        total += router_wts[k] * s;
    }
    if (lane16 == 0) {
        sub_out[r] = total + (*sh_gate_scalar) * sh_out[r];
    }
}

static inline bool launch_moe_hits_gate_up_swiglu(
    int ty, const uint8_t *const *layer_slots, const int *router_ids,
    size_t off_u, const quant::QAct32 *act, float *mid_out,
    int moe_ffn, int H, int top_k, cudaStream_t st) {
    if (!quant::has_fast_dp4a(ty)) return false;
    int be = quant::block_elems(ty), bb = quant::block_bytes(ty);
    size_t row_stride = size_t(H / be) * size_t(bb);
    dim3 grid((moe_ffn + 3) / 4, top_k);
    switch (ty) {
    case 8:  k_moe_hits_gate_up_swiglu<8><<<grid, 128, 0, st>>>(layer_slots, router_ids, off_u, row_stride, act, mid_out, moe_ffn, H, top_k); return true;
    case 2:  k_moe_hits_gate_up_swiglu<2><<<grid, 128, 0, st>>>(layer_slots, router_ids, off_u, row_stride, act, mid_out, moe_ffn, H, top_k); return true;
    case 12: k_moe_hits_gate_up_swiglu<12><<<grid, 128, 0, st>>>(layer_slots, router_ids, off_u, row_stride, act, mid_out, moe_ffn, H, top_k); return true;
    case 13: k_moe_hits_gate_up_swiglu<13><<<grid, 128, 0, st>>>(layer_slots, router_ids, off_u, row_stride, act, mid_out, moe_ffn, H, top_k); return true;
    case 14: k_moe_hits_gate_up_swiglu<14><<<grid, 128, 0, st>>>(layer_slots, router_ids, off_u, row_stride, act, mid_out, moe_ffn, H, top_k); return true;
    case 16: k_moe_hits_gate_up_swiglu<16><<<grid, 128, 0, st>>>(layer_slots, router_ids, off_u, row_stride, act, mid_out, moe_ffn, H, top_k); return true;
    case 17: k_moe_hits_gate_up_swiglu<17><<<grid, 128, 0, st>>>(layer_slots, router_ids, off_u, row_stride, act, mid_out, moe_ffn, H, top_k); return true;
    case 18: k_moe_hits_gate_up_swiglu<18><<<grid, 128, 0, st>>>(layer_slots, router_ids, off_u, row_stride, act, mid_out, moe_ffn, H, top_k); return true;
    case 20: k_moe_hits_gate_up_swiglu<20><<<grid, 128, 0, st>>>(layer_slots, router_ids, off_u, row_stride, act, mid_out, moe_ffn, H, top_k); return true;
    case 21: k_moe_hits_gate_up_swiglu<21><<<grid, 128, 0, st>>>(layer_slots, router_ids, off_u, row_stride, act, mid_out, moe_ffn, H, top_k); return true;
    case 22: k_moe_hits_gate_up_swiglu<22><<<grid, 128, 0, st>>>(layer_slots, router_ids, off_u, row_stride, act, mid_out, moe_ffn, H, top_k); return true;
    case 23: k_moe_hits_gate_up_swiglu<23><<<grid, 128, 0, st>>>(layer_slots, router_ids, off_u, row_stride, act, mid_out, moe_ffn, H, top_k); return true;
    case 29: k_moe_hits_gate_up_swiglu<29><<<grid, 128, 0, st>>>(layer_slots, router_ids, off_u, row_stride, act, mid_out, moe_ffn, H, top_k); return true;
    case 42: k_moe_hits_gate_up_swiglu<42><<<grid, 128, 0, st>>>(layer_slots, router_ids, off_u, row_stride, act, mid_out, moe_ffn, H, top_k); return true;
    default: return false;
    }
}

// ----------------------------------------------------------------------------
// 9. Fused Batched Multi-Hit MoE Kernels for M=2..8 (Prefill & DFlash2 Verify!)
//    Replaces ~4,800 per-expert launches + ~1,000 pageable H2D stalls with JUST
//    3 kernel launches/layer + 1 tiny pinned H2D descriptor!
//    Reads each VRAM-hit expert's Gate/Up/Down weights ONCE across all `cnt` tokens!
// ----------------------------------------------------------------------------
struct GpuHitDesc {
    const uint8_t *base;
    int cnt;       // 1..16 tokens sharing this expert
    int total;     // valid intermediates, only in descriptor 0
    int mid_off;   // flat slot offset in [0..159] for intermediate buffers
    int rows[16];  // token row index in 0..M-1
    float wts[16]; // router weight per token row
};

// Stable, row-major union. Each leader owns one unique expert. The exclusive
// prefix counts give the same descriptor order as the host miss list.
__global__ void k_route_union(const int *ids, const float *w, const uint8_t *const *slots,
                              GpuHitDesc *out, int used, int count) {
    __shared__ int leader[160], freq[160], index[160], offset[160];
    int t = threadIdx.x;
    int e = t < count ? ids[t] : -1;
    if (t < count) {
        int first = t, n = 0;
        if (slots[e]) {
            for (int i=0; i<count; ++i) if (ids[i] == e) {
                first = min(first, i);
                ++n;
            }
        }
        leader[t] = first;
        freq[t] = first == t ? n : 0;
        out[t].cnt = 0;
    }
    __syncthreads();
    if (t >= count) return;
    if (!t || freq[t]) {
        int n=0, off=0;
        for (int i=0;i<count;++i) {
            if (i == t) { index[t]=n; offset[t]=off; }
            n += freq[i] != 0;
            off += freq[i];
        }
        if (!t) out[0].total = off;
        if (freq[t]) {
            auto &hit = out[index[t]];
            hit.base = slots[e];
            hit.cnt = freq[t];
            hit.mid_off = offset[t];
            int j=0;
            for (int i=t;i<count;++i) if (leader[i] == t) {
                hit.rows[j]=i/used;
                hit.wts[j++]=w[i];
            }
        }
    }
}

template <int TY>
__global__ void k_moe_batch_hits_gate_up_swiglu(
    const GpuHitDesc *hits, int n_hits,
    size_t off_u, size_t row_stride,
    const quant::QAct32 *acts, int act_stride,
    float *mid_out, int moe_ffn, int H) {
    int hi = blockIdx.y;
    if (hi >= n_hits) return;
    const GpuHitDesc &hd = hits[hi];
    int cnt = hd.cnt;
    if (cnt <= 0) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= moe_ffn) return;
    const uint8_t *wg_r = hd.base + size_t(r) * row_stride;
    const uint8_t *wu_r = hd.base + off_u + size_t(r) * row_stride;

    for (int off = 0; off < cnt; off += 8) {
        const int chunk = min(8, cnt - off);
        auto run_cnt = [&](auto tag) {
            constexpr int C = decltype(tag)::value;
            const quant::QAct32 *ap[C];
#pragma unroll
            for (int c = 0; c < C; ++c) ap[c] = acts + size_t(hd.rows[off + c]) * act_stride;
            float ag[C] = {}, au[C] = {};
            quant::warp_gemv_dual_row_dp4a<TY, C>(wg_r, wu_r, H, ap, ag, au, lane);
#pragma unroll
            for (int c = 0; c < C; ++c) {
                float sg = quant::d_warp_sum(ag[c]);
                float su = quant::d_warp_sum(au[c]);
                if (lane == 0) {
                    mid_out[size_t(hd.mid_off + off + c) * moe_ffn + r] = d_silu(sg) * su;
                }
            }
        };

        switch (chunk) {
        case 1: run_cnt(std::integral_constant<int, 1>{}); break;
        case 2: run_cnt(std::integral_constant<int, 2>{}); break;
        case 3: run_cnt(std::integral_constant<int, 3>{}); break;
        case 4: run_cnt(std::integral_constant<int, 4>{}); break;
        case 5: run_cnt(std::integral_constant<int, 5>{}); break;
        case 6: run_cnt(std::integral_constant<int, 6>{}); break;
        case 7: run_cnt(std::integral_constant<int, 7>{}); break;
        default: run_cnt(std::integral_constant<int, 8>{}); break;
        }
    }
}

// Quantize ALL `total_mid_slots` (`<= M * top_k <= 80`) hit intermediates in ONE launch!
// Grid = ((moe_ffn + 255) / 256, total_mid_slots), Block = 256.
__global__ void k_moe_batch_hits_quant_mid(
    const float *mid_in, quant::QAct32 *act_out, int moe_ffn, int act_stride, int total_slots, const GpuHitDesc *hits) {
    int s = blockIdx.y;
    if (s >= total_slots || s >= hits[0].total) return;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= moe_ffn) return;
    quant::quantize_warp_32(mid_in[size_t(s) * moe_ffn + i], act_out + size_t(s) * act_stride + (i >> 5), i & 31);
}

// Fused Down-Projection + Weighted Scatter-Reduce across ALL `n_hits` experts + Shared Expert Add for M=1..8!
// Grid = ((H + 3) / 4), Block = 128 (4 warps = 4 output rows/block).
template <int TY>
__global__ void k_moe_batch_hits_down_add_shexp(
    const GpuHitDesc *hits, int n_hits,
    size_t off_d, size_t row_stride,
    const quant::QAct32 *act_ffn, int act_stride,
    const float *sh_out, const float *sh_gate_s,
    float *sub_out, int H, int moe_ffn, int M) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= H) return;

    float out_acc[16] = {};
    for (int hi = 0; hi < n_hits; ++hi) {
        const GpuHitDesc &hd = hits[hi];
        const int cnt = hd.cnt;
        if (!cnt) break;
        const uint8_t *wd_r = hd.base + off_d + size_t(r) * row_stride;

        for (int off = 0; off < cnt; off += 8) {
            const int chunk = min(8, cnt - off);
            auto accum_cnt = [&](auto tag) {
                constexpr int C = decltype(tag)::value;
                const quant::QAct32 *ap[C];
#pragma unroll
                for (int c = 0; c < C; ++c) ap[c] = act_ffn + size_t(hd.mid_off + off + c) * act_stride;
                float acc[C] = {};
                quant::warp_gemv_row_dp4a<TY, C>(wd_r, moe_ffn, ap, acc, lane);
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    float s = quant::d_warp_sum(acc[c]);
                    if (lane == 0) out_acc[hd.rows[off + c]] += hd.wts[off + c] * s;
                }
            };

            switch (chunk) {
            case 1: accum_cnt(std::integral_constant<int, 1>{}); break;
            case 2: accum_cnt(std::integral_constant<int, 2>{}); break;
            case 3: accum_cnt(std::integral_constant<int, 3>{}); break;
            case 4: accum_cnt(std::integral_constant<int, 4>{}); break;
            case 5: accum_cnt(std::integral_constant<int, 5>{}); break;
            case 6: accum_cnt(std::integral_constant<int, 6>{}); break;
            case 7: accum_cnt(std::integral_constant<int, 7>{}); break;
            default: accum_cnt(std::integral_constant<int, 8>{}); break;
            }
        }
    }
    if (lane == 0) {
        if (sh_out) {
            for (int m = 0; m < M; ++m) {
                sub_out[size_t(m) * H + r] = out_acc[m] + sh_gate_s[m] * sh_out[size_t(m) * H + r];
            }
        } else {
            for (int m = 0; m < M; ++m) {
                sub_out[size_t(m) * H + r] += out_acc[m];
            }
        }
    }
}

// Half-warp (16-thread, 64-thread CTA) Batched Down-Projection for moe_ffn <= 512 (nb32 <= 16).
// Eliminates 50% idle warp lanes -> empirically 1.85x-1.90x faster on Qwen4 Q4_K/Q5_K/IQ4_XS with 0.00e+00 diff!
template <int TY,bool panel=false>
__global__ void k_moe_batch_hits_down_half16(
    const GpuHitDesc *hits, int n_hits,
    size_t off_d, size_t row_stride,
    const quant::QAct32 *act_ffn, int act_stride,
    const float *sh_out, const float *sh_gate_s,
    float *sub_out, int H, int moe_ffn, int M) {
    const int half_id = threadIdx.x >> 4;
    const int lane16  = threadIdx.x & 15;
    const int r = blockIdx.x * 4 + half_id;
    if (r >= H) return;

    float out_acc[16] = {};
    for (int hi = panel ? int(blockIdx.y) : 0; hi < n_hits; ++hi) {
        const GpuHitDesc &hd = hits[hi];
        const int cnt = hd.cnt;
        if (!cnt) break;
        const uint8_t *wd_r = hd.base + off_d + size_t(r) * row_stride;

        for (int off = 0; off < cnt; off += 8) {
            const int chunk = min(8, cnt - off);
            auto accum_cnt = [&](auto tag) {
                constexpr int C = decltype(tag)::value;
                const quant::QAct32 *ap[C];
#pragma unroll
                for (int c = 0; c < C; ++c) ap[c] = act_ffn + size_t(hd.mid_off + off + c) * act_stride;
                float acc[C] = {};
                quant::warp_gemv_row_dp4a<TY, C>(wd_r, moe_ffn, ap, acc, lane16);
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    float s = acc[c];
                    s += __shfl_xor_sync(0xffffffff, s, 8);
                    s += __shfl_xor_sync(0xffffffff, s, 4);
                    s += __shfl_xor_sync(0xffffffff, s, 2);
                    s += __shfl_xor_sync(0xffffffff, s, 1);
                    if (lane16 == 0) {
                        if constexpr(panel) sub_out[size_t(hd.mid_off + off + c) * H + r] = s;
                        else out_acc[hd.rows[off + c]] += hd.wts[off + c] * s;
                    }
                }
            };

            switch (chunk) {
            case 1: accum_cnt(std::integral_constant<int, 1>{}); break;
            case 2: accum_cnt(std::integral_constant<int, 2>{}); break;
            case 3: accum_cnt(std::integral_constant<int, 3>{}); break;
            case 4: accum_cnt(std::integral_constant<int, 4>{}); break;
            case 5: accum_cnt(std::integral_constant<int, 5>{}); break;
            case 6: accum_cnt(std::integral_constant<int, 6>{}); break;
            case 7: accum_cnt(std::integral_constant<int, 7>{}); break;
            default: accum_cnt(std::integral_constant<int, 8>{}); break;
            }
        }
        if constexpr(panel) return;
    }
    if constexpr(panel) return;
    if (lane16 == 0) {
        if (sh_out) {
            for (int m = 0; m < M; ++m) {
                sub_out[size_t(m) * H + r] = out_acc[m] + sh_gate_s[m] * sh_out[size_t(m) * H + r];
            }
        } else {
            for (int m = 0; m < M; ++m) {
                sub_out[size_t(m) * H + r] += out_acc[m];
            }
        }
    }
}

static inline bool launch_moe_batch_hits_gate_up_swiglu(
    int ty, const GpuHitDesc *hits, int n_hits,
    size_t off_u, const quant::QAct32 *acts, int act_stride,
    float *mid_out, int moe_ffn, int H, cudaStream_t st) {
    if (n_hits <= 0 || !quant::has_fast_dp4a(ty)) return (n_hits <= 0);
    int be = quant::block_elems(ty), bb = quant::block_bytes(ty);
    size_t row_stride = size_t(H / be) * size_t(bb);
    dim3 grid((moe_ffn + 3) / 4, n_hits);
    switch (ty) {
    case 8:  k_moe_batch_hits_gate_up_swiglu<8><<<grid, 128, 0, st>>>(hits, n_hits, off_u, row_stride, acts, act_stride, mid_out, moe_ffn, H); return true;
    case 2:  k_moe_batch_hits_gate_up_swiglu<2><<<grid, 128, 0, st>>>(hits, n_hits, off_u, row_stride, acts, act_stride, mid_out, moe_ffn, H); return true;
    case 12: k_moe_batch_hits_gate_up_swiglu<12><<<grid, 128, 0, st>>>(hits, n_hits, off_u, row_stride, acts, act_stride, mid_out, moe_ffn, H); return true;
    case 13: k_moe_batch_hits_gate_up_swiglu<13><<<grid, 128, 0, st>>>(hits, n_hits, off_u, row_stride, acts, act_stride, mid_out, moe_ffn, H); return true;
    case 14: k_moe_batch_hits_gate_up_swiglu<14><<<grid, 128, 0, st>>>(hits, n_hits, off_u, row_stride, acts, act_stride, mid_out, moe_ffn, H); return true;
    case 16: k_moe_batch_hits_gate_up_swiglu<16><<<grid, 128, 0, st>>>(hits, n_hits, off_u, row_stride, acts, act_stride, mid_out, moe_ffn, H); return true;
    case 17: k_moe_batch_hits_gate_up_swiglu<17><<<grid, 128, 0, st>>>(hits, n_hits, off_u, row_stride, acts, act_stride, mid_out, moe_ffn, H); return true;
    case 18: k_moe_batch_hits_gate_up_swiglu<18><<<grid, 128, 0, st>>>(hits, n_hits, off_u, row_stride, acts, act_stride, mid_out, moe_ffn, H); return true;
    case 20: k_moe_batch_hits_gate_up_swiglu<20><<<grid, 128, 0, st>>>(hits, n_hits, off_u, row_stride, acts, act_stride, mid_out, moe_ffn, H); return true;
    case 21: k_moe_batch_hits_gate_up_swiglu<21><<<grid, 128, 0, st>>>(hits, n_hits, off_u, row_stride, acts, act_stride, mid_out, moe_ffn, H); return true;
    case 22: k_moe_batch_hits_gate_up_swiglu<22><<<grid, 128, 0, st>>>(hits, n_hits, off_u, row_stride, acts, act_stride, mid_out, moe_ffn, H); return true;
    case 23: k_moe_batch_hits_gate_up_swiglu<23><<<grid, 128, 0, st>>>(hits, n_hits, off_u, row_stride, acts, act_stride, mid_out, moe_ffn, H); return true;
    case 29: k_moe_batch_hits_gate_up_swiglu<29><<<grid, 128, 0, st>>>(hits, n_hits, off_u, row_stride, acts, act_stride, mid_out, moe_ffn, H); return true;
    case 42: k_moe_batch_hits_gate_up_swiglu<42><<<grid, 128, 0, st>>>(hits, n_hits, off_u, row_stride, acts, act_stride, mid_out, moe_ffn, H); return true;
    default: return false;
    }
}

static inline bool launch_expert_panels(
    int ty, const GpuHitDesc *hits, int n_hits,
    size_t off_d, const quant::QAct32 *act_ffn, int act_stride,
    const float *sh_out, const float *sh_gate_s,
    float *sub_out, int H, int moe_ffn, int M, cudaStream_t st) {
    if (!quant::has_fast_dp4a(ty)) return false;
    int be = quant::block_elems(ty), bb = quant::block_bytes(ty);
    size_t row_stride = size_t(moe_ffn / be) * size_t(bb);
    dim3 grid((H+3)/4,n_hits);
    switch(ty) {
        case 8: k_moe_batch_hits_down_half16<8,true><<<grid,64,0,st>>>(hits,n_hits,off_d,row_stride,act_ffn,act_stride,sh_out,sh_gate_s,sub_out,H,moe_ffn,M); return true;
        case 2: k_moe_batch_hits_down_half16<2,true><<<grid,64,0,st>>>(hits,n_hits,off_d,row_stride,act_ffn,act_stride,sh_out,sh_gate_s,sub_out,H,moe_ffn,M); return true;
        case 12: k_moe_batch_hits_down_half16<12,true><<<grid,64,0,st>>>(hits,n_hits,off_d,row_stride,act_ffn,act_stride,sh_out,sh_gate_s,sub_out,H,moe_ffn,M); return true;
        case 13: k_moe_batch_hits_down_half16<13,true><<<grid,64,0,st>>>(hits,n_hits,off_d,row_stride,act_ffn,act_stride,sh_out,sh_gate_s,sub_out,H,moe_ffn,M); return true;
        case 14: k_moe_batch_hits_down_half16<14,true><<<grid,64,0,st>>>(hits,n_hits,off_d,row_stride,act_ffn,act_stride,sh_out,sh_gate_s,sub_out,H,moe_ffn,M); return true;
        case 16: k_moe_batch_hits_down_half16<16,true><<<grid,64,0,st>>>(hits,n_hits,off_d,row_stride,act_ffn,act_stride,sh_out,sh_gate_s,sub_out,H,moe_ffn,M); return true;
        case 17: k_moe_batch_hits_down_half16<17,true><<<grid,64,0,st>>>(hits,n_hits,off_d,row_stride,act_ffn,act_stride,sh_out,sh_gate_s,sub_out,H,moe_ffn,M); return true;
        case 18: k_moe_batch_hits_down_half16<18,true><<<grid,64,0,st>>>(hits,n_hits,off_d,row_stride,act_ffn,act_stride,sh_out,sh_gate_s,sub_out,H,moe_ffn,M); return true;
        case 20: k_moe_batch_hits_down_half16<20,true><<<grid,64,0,st>>>(hits,n_hits,off_d,row_stride,act_ffn,act_stride,sh_out,sh_gate_s,sub_out,H,moe_ffn,M); return true;
        case 21: k_moe_batch_hits_down_half16<21,true><<<grid,64,0,st>>>(hits,n_hits,off_d,row_stride,act_ffn,act_stride,sh_out,sh_gate_s,sub_out,H,moe_ffn,M); return true;
        case 22: k_moe_batch_hits_down_half16<22,true><<<grid,64,0,st>>>(hits,n_hits,off_d,row_stride,act_ffn,act_stride,sh_out,sh_gate_s,sub_out,H,moe_ffn,M); return true;
        case 23: k_moe_batch_hits_down_half16<23,true><<<grid,64,0,st>>>(hits,n_hits,off_d,row_stride,act_ffn,act_stride,sh_out,sh_gate_s,sub_out,H,moe_ffn,M); return true;
        case 29: k_moe_batch_hits_down_half16<29,true><<<grid,64,0,st>>>(hits,n_hits,off_d,row_stride,act_ffn,act_stride,sh_out,sh_gate_s,sub_out,H,moe_ffn,M); return true;
        case 42: k_moe_batch_hits_down_half16<42,true><<<grid,64,0,st>>>(hits,n_hits,off_d,row_stride,act_ffn,act_stride,sh_out,sh_gate_s,sub_out,H,moe_ffn,M); return true;
        default: return false;
    }
}

static inline bool launch_moe_batch_hits_down_add_shexp(
    int ty, const GpuHitDesc *hits, int n_hits,
    size_t off_d, const quant::QAct32 *act_ffn, int act_stride,
    const float *sh_out, const float *sh_gate_s,
    float *sub_out, int H, int moe_ffn, int M, cudaStream_t st) {
    if (!quant::has_fast_dp4a(ty)) return false;
    int be = quant::block_elems(ty), bb = quant::block_bytes(ty);
    size_t row_stride = size_t(moe_ffn / be) * size_t(bb);
    int grid = (H + 3) / 4;
    if (moe_ffn <= 512) {
        switch (ty) {
        case 8:  k_moe_batch_hits_down_half16<8><<<grid, 64, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
        case 2:  k_moe_batch_hits_down_half16<2><<<grid, 64, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
        case 12: k_moe_batch_hits_down_half16<12><<<grid, 64, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
        case 13: k_moe_batch_hits_down_half16<13><<<grid, 64, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
        case 14: k_moe_batch_hits_down_half16<14><<<grid, 64, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
        case 16: k_moe_batch_hits_down_half16<16><<<grid, 64, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
        case 17: k_moe_batch_hits_down_half16<17><<<grid, 64, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
        case 18: k_moe_batch_hits_down_half16<18><<<grid, 64, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
        case 20: k_moe_batch_hits_down_half16<20><<<grid, 64, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
        case 21: k_moe_batch_hits_down_half16<21><<<grid, 64, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
        case 22: k_moe_batch_hits_down_half16<22><<<grid, 64, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
        case 23: k_moe_batch_hits_down_half16<23><<<grid, 64, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
        case 29: k_moe_batch_hits_down_half16<29><<<grid, 64, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
        case 42: k_moe_batch_hits_down_half16<42><<<grid, 64, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
        default: return false;
        }
    }
    switch (ty) {
    case 8:  k_moe_batch_hits_down_add_shexp<8><<<grid, 128, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
    case 2:  k_moe_batch_hits_down_add_shexp<2><<<grid, 128, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
    case 12: k_moe_batch_hits_down_add_shexp<12><<<grid, 128, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
    case 13: k_moe_batch_hits_down_add_shexp<13><<<grid, 128, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
    case 14: k_moe_batch_hits_down_add_shexp<14><<<grid, 128, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
    case 16: k_moe_batch_hits_down_add_shexp<16><<<grid, 128, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
    case 17: k_moe_batch_hits_down_add_shexp<17><<<grid, 128, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
    case 18: k_moe_batch_hits_down_add_shexp<18><<<grid, 128, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
    case 20: k_moe_batch_hits_down_add_shexp<20><<<grid, 128, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
    case 21: k_moe_batch_hits_down_add_shexp<21><<<grid, 128, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
    case 22: k_moe_batch_hits_down_add_shexp<22><<<grid, 128, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
    case 23: k_moe_batch_hits_down_add_shexp<23><<<grid, 128, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
    case 29: k_moe_batch_hits_down_add_shexp<29><<<grid, 128, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
    case 42: k_moe_batch_hits_down_add_shexp<42><<<grid, 128, 0, st>>>(hits, n_hits, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_s, sub_out, H, moe_ffn, M); return true;
    default: return false;
    }
}

static inline bool launch_moe_hits_down_add_shexp(
    int ty, const uint8_t *const *layer_slots, const int *router_ids, const float *router_wts,
    size_t off_d, const quant::QAct32 *act_ffn, int act_stride,
    const float *sh_out, const float *sh_gate_scalar,
    float *sub_out, int H, int moe_ffn, int top_k, cudaStream_t st) {
    if (!quant::has_fast_dp4a(ty)) return false;
    int be = quant::block_elems(ty), bb = quant::block_bytes(ty);
    size_t row_stride = size_t(moe_ffn / be) * size_t(bb);
    int grid = (H + 3) / 4;
    if (moe_ffn <= 512) {
        switch (ty) {
        case 8:  k_moe_hits_down_half16<8><<<grid, 64, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
        case 2:  k_moe_hits_down_half16<2><<<grid, 64, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
        case 12: k_moe_hits_down_half16<12><<<grid, 64, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
        case 13: k_moe_hits_down_half16<13><<<grid, 64, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
        case 14: k_moe_hits_down_half16<14><<<grid, 64, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
        case 16: k_moe_hits_down_half16<16><<<grid, 64, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
        case 17: k_moe_hits_down_half16<17><<<grid, 64, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
        case 18: k_moe_hits_down_half16<18><<<grid, 64, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
        case 20: k_moe_hits_down_half16<20><<<grid, 64, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
        case 21: k_moe_hits_down_half16<21><<<grid, 64, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
        case 22: k_moe_hits_down_half16<22><<<grid, 64, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
        case 23: k_moe_hits_down_half16<23><<<grid, 64, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
        case 29: k_moe_hits_down_half16<29><<<grid, 64, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
        case 42: k_moe_hits_down_half16<42><<<grid, 64, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
        default: return false;
        }
    }
    switch (ty) {
    case 8:  k_moe_hits_down_add_shexp<8><<<grid, 128, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
    case 2:  k_moe_hits_down_add_shexp<2><<<grid, 128, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
    case 12: k_moe_hits_down_add_shexp<12><<<grid, 128, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
    case 13: k_moe_hits_down_add_shexp<13><<<grid, 128, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
    case 14: k_moe_hits_down_add_shexp<14><<<grid, 128, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
    case 16: k_moe_hits_down_add_shexp<16><<<grid, 128, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
    case 17: k_moe_hits_down_add_shexp<17><<<grid, 128, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
    case 18: k_moe_hits_down_add_shexp<18><<<grid, 128, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
    case 20: k_moe_hits_down_add_shexp<20><<<grid, 128, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
    case 21: k_moe_hits_down_add_shexp<21><<<grid, 128, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
    case 22: k_moe_hits_down_add_shexp<22><<<grid, 128, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
    case 23: k_moe_hits_down_add_shexp<23><<<grid, 128, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
    case 29: k_moe_hits_down_add_shexp<29><<<grid, 128, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
    case 42: k_moe_hits_down_add_shexp<42><<<grid, 128, 0, st>>>(layer_slots, router_ids, router_wts, off_d, row_stride, act_ffn, act_stride, sh_out, sh_gate_scalar, sub_out, H, moe_ffn, top_k); return true;
    default: return false;
    }
}

// Fast batched GPU Top-K extraction (`K <= 64`) for `M` logit rows (used by DFlash2 CandidateSelector & Official Sampling!).
// One 256-thread block per row, refilling exhausted runs on demand.
__global__ void k_topk_vocab_batch(
    const float *logits, int vocab, int stride, int K,
    int *out_ids, float *out_vals, int out_stride, const int *remap=nullptr) {
    int m = blockIdx.x;
    const float *row = logits + size_t(m) * stride;
    int tid = threadIdx.x;
    int kk = (K > 64) ? 64 : K;

    // Exact 256-way merge. A lane that supplies all four candidates refills
    // below its last emitted (score, id), including ties in ascending ID order.
    __shared__ float wv[8];
    __shared__ int wi[8], winner;
    int lane = tid & 31, warp = tid >> 5;
    float lv[4], ceiling = __int_as_float(0x7f800000);
    int li[4], last = -1, head = 4;
    for (int k=0; k<kk; ++k) {
        if (head == 4) {
#pragma unroll
            for (int j=0; j<4; ++j) { lv[j]=-__int_as_float(0x7f800000); li[j]=INT_MAX; }
            for (int j0=blockIdx.y*256+tid; j0<vocab; j0+=256*gridDim.y) {
                float v=row[j0];
                int i=remap ? remap[size_t(m)*stride+j0] : j0;
                if (v > ceiling || (v == ceiling && i <= last)) continue;
                if (v > lv[3] || (v == lv[3] && i < li[3])) {
                    int j=3;
                    while (j && (v>lv[j-1] || (v==lv[j-1] && i<li[j-1]))) { lv[j]=lv[j-1]; li[j]=li[j-1]; --j; }
                    lv[j]=v; li[j]=i;
                }
            }
            head=0;
        }
        float v=lv[head]; int id=li[head];
#pragma unroll
        for (int off=16;off;off>>=1) {
            float a=__shfl_xor_sync(0xffffffff,v,off);
            int b=__shfl_xor_sync(0xffffffff,id,off);
            if (a>v || (a==v && b<id)) {v=a;id=b;}
        }
        if (!lane) {wv[warp]=v;wi[warp]=id;}
        __syncthreads();
        if (!warp) {
            v=wv[lane&7];id=wi[lane&7];
#pragma unroll
            for (int off=4;off;off>>=1) {
                float a=__shfl_xor_sync(0xffffffff,v,off);
                int b=__shfl_xor_sync(0xffffffff,id,off);
                if (a>v || (a==v && b<id)) {v=a;id=b;}
            }
            if (!lane) {
                out_ids[(size_t(m)*gridDim.y+blockIdx.y)*out_stride+k]=winner=id;
                out_vals[(size_t(m)*gridDim.y+blockIdx.y)*out_stride+k]=v;
            }
        }
        __syncthreads();
        if (li[head]==winner) {ceiling=lv[head];last=li[head++];}
        __syncthreads();
    }
}

// Partition the vocabulary, not the candidates. The global top K is a
// subset of the union of local top K under the same (score, id) order.
constexpr int VOCAB_SHARDS=64;
inline void select_vocab(cudaStream_t st,const float *logits,int rows,int vocab,
                         int k,int *ids,float *scores,int stride,
                         int *partial_ids,float *partial_scores) {
    const int tiles=(partial_ids && partial_scores && vocab>=32768) ?
                    (vocab>=131072 ? VOCAB_SHARDS : VOCAB_SHARDS/2) : 1;
    if(!scores) {
        if(tiles==1) k_argmax_vocab<<<rows,256,0,st>>>(logits,vocab,vocab,ids);
        else {
            k_argmax_vocab<<<dim3(rows,tiles),256,0,st>>>(logits,vocab,vocab,partial_ids,partial_scores);
            k_argmax_vocab<<<rows,256,0,st>>>(partial_scores,tiles,tiles,ids,nullptr,partial_ids);
        }
    } else if(tiles==1) {
        k_topk_vocab_batch<<<rows,256,0,st>>>(logits,vocab,vocab,k,ids,scores,stride);
    } else {
        k_topk_vocab_batch<<<dim3(rows,tiles),256,0,st>>>(logits,vocab,vocab,k,partial_ids,partial_scores,k);
        k_topk_vocab_batch<<<rows,256,0,st>>>(partial_scores,k*tiles,k*tiles,k,ids,scores,stride,partial_ids);
    }
}

} // namespace qwen4
} // namespace wizza
