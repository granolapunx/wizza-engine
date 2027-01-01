// Wizza Native Nemo — Layer-First Expert-Sorted Streaming Prefill (up to 4096 tokens).
// Eliminates PCIe thrashing during prefill by collecting T*K routed pairs across an entire layer,
// counting-sorting them by expert_id [0..511], running cached hits immediately with Tensor Cores,
// offloading small cold buckets to AVX-512 VNNI CPU threads in parallel, and streaming remaining
// cold experts ONCE per layer in double-buffered DMA batches using borrowed tail slots.
#pragma once

// Counting sort (t, k) pairs by expert_id in [0..511] and probe Bank keys for cache hits.
// Also marks any spare slots whose `until` deadline is violated by `pos_end` invalid.
__global__ void pf_count_sort_and_probe(
    const int *ids, int n_pairs, Bank b, int a, int c, int pos_end,
    int *bucket_cnt, int *bucket_off, const byte_t **exp_ptr) {
    int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) {
        bucket_cnt[e] = 0;
        exp_ptr[e] = nullptr;
    }
    __syncthreads();
    for (int p = tid; p < n_pairs; p += blockDim.x) {
        int e = ids[p];
        if (e >= 0 && e < 512) atomicAdd(&bucket_cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int off = 0;
        for (int e = 0; e < 512; ++e) {
            bucket_off[e] = off;
            off += bucket_cnt[e];
        }
    }
    __syncthreads();
    // Probe cache slots safely (never returning a spare slot overlapping KV writes up to pos_end).
    for (int s = tid; s < b.count; s += blockDim.x) {
        if (b.spare && s >= b.fixed && pos_end > b.spare[s - b.fixed].until) {
            b.keys[s] = -1;
            b.age[s] = 0;
            continue;
        }
        int k = b.keys[s];
        if (k >= 0 && k < 512) {
            const byte_t *p = (b.spare && s >= b.fixed)
                ? b.spare[s - b.fixed].ptr
                : b.pool + size_t(s) * (a + c);
            exp_ptr[k] = p;
        }
    }
}

__global__ void pf_invalidate_tail(Bank b, int start_slot, int count) {
    int i = threadIdx.x;
    int perm = b.spare ? b.fixed : b.count;
    if (i < count && start_slot + i < perm) {
        b.keys[start_slot + i] = -1;
        b.age[start_slot + i] = 0;
    }
}

// Copy row-major [n_tok, width_d] between strided buffers.
__global__ void pf_pack_compact(const float *src, float *dst, int src_stride, int dst_stride, int n_tok, int width_d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_tok * width_d;
    if (idx >= total) return;
    int t = idx / width_d, c = idx % width_d;
    dst[size_t(t) * dst_stride + c] = src[size_t(t) * src_stride + c];
}

__global__ void pf_unpack_compact(const float *src, float *dst, int src_stride, int dst_stride, int n_tok, int width_d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_tok * width_d;
    if (idx >= total) return;
    int t = idx / width_d, c = idx % width_d;
    dst[size_t(t) * dst_stride + c] = src[size_t(t) * src_stride + c];
}

// Quantize compact [n_tok, D] floats into compact [n_tok, D/32] Act structs.
__global__ void pf_quant_compact(const float *x, Act *out, int n_tok, int width_d) {
    int ng = width_d >> 5;
    int g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int total_g = n_tok * ng;
    if (g >= total_g) return;
    int lane = threadIdx.x & 31;
    quant_warp_write(x[size_t(g) * 32 + lane], out + g, lane);
}

// Apply SiLU-like capped squared ReLU on compact [n_pairs, F] buffer (+ optional Act quant).
__global__ void pf_act_quant_compact(float *up_h, Act *qout, int n_pairs, bool do_quant) {
    int pair = blockIdx.y;
    if (pair >= n_pairs) return;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= F) return;
    float *p = up_h + size_t(pair) * F + i;
    float y = fmaxf(0.f, 16.f * tanhf(*p / 16.f));
    y = y * y;
    if (do_quant) quant_warp_write(y, qout + size_t(pair) * (F / 32) + (i >> 5), i & 31);
    else *p = y;
}

// Scatter batch down-outputs back to exact (tok*K + k)*D positions for order-preserving reduction.
__global__ void pf_scatter_dn(const float *batch_dn, int n_items,
                              const int *local_pair_idx, const int *pair_tok, const int *pair_k,
                              float *dn_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_items * D;
    if (idx >= total) return;
    int item = idx / D, d = idx % D;
    int p = local_pair_idx[item];
    int tok = pair_tok[p], k = pair_k[p];
    dn_out[(size_t(tok) * K + k) * D + d] = batch_dn[idx];
}

// Scatter dense contiguous down-outputs (CPU batch) directly to dn_out.
__global__ void pf_scatter_dn_flat(const float *src, int n_items,
                                   const int *dst_tok, const int *dst_k, float *dn_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_items * D;
    if (idx >= total) return;
    int item = idx / D, d = idx % D;
    dn_out[(size_t(dst_tok[item]) * K + dst_k[item]) * D + d] = src[idx];
}

// Exact k=0..K-1 reduction + RMSNorm + optional Act quantization for s_n tokens at once.
__global__ void pf_reduce_norm_quant(const float *dn_out, const float *weights, const float *rw,
                                     int n_tok, float *out, Act *qout) {
    int tok = blockIdx.z;
    if (tok >= n_tok) return;
    const float *parts = dn_out + size_t(tok) * K * D;
    const float *wt = weights + size_t(tok) * K;
    float *o = out + size_t(tok) * P;
    Act *qo = qout ? (qout + size_t(tok) * 2048) : nullptr;
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float vals[3], v = 0.f;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        int g = w + c * 8;
        int i = (g << 5) + lane;
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < K; ++e) s = fmaf(parts[e * D + i], wt[e], s);
        vals[c] = s;
        v += s * s;
    }
    float f = rsqrtf(blocksum(v) / D + 1e-5f);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        int g = w + c * 8;
        int i = (g << 5) + lane;
        float y = vals[c] * f * rw[i];
        o[i] = y;
        if (qo) quant_warp_write(y, qo + g, lane);
    }
}

// Dispatches bucket_moe_tc_list for all supported formats (SM80+ INT8 TC, SM75 DP4A, generic fallback).
static inline void launch_bucket_moe_list(
    W w, const byte_t *const *exp_ptrs, size_t ptr_off, const int *bucket_ids, int n_items,
    const int *pair_tok, const int *bucket_off, const int *bucket_cnt,
    const float *x_in, const Act *act_in, int ng_act, float *y_out, int is_down,
    cudaStream_t s) {
    if (n_items <= 0) return;
    dim3 g((w.m + 31) / 32, n_items);
#define TC_CASE(Q) case Q: bucket_moe_tc_list<Q><<<g, 128, 0, s>>>(w, exp_ptrs, ptr_off, bucket_ids, n_items, pair_tok, bucket_off, bucket_cnt, act_in, ng_act, y_out, is_down); return
    switch (w.type) {
        TC_CASE(16); TC_CASE(17); TC_CASE(22); TC_CASE(19);
        TC_CASE(12); TC_CASE(2); TC_CASE(8);
    default: {
        dim3 gg((w.m + 7) / 8, n_items);
        bucket_moe_generic_list<<<gg, 256, 0, s>>>(
            w, exp_ptrs, ptr_off, bucket_ids, n_items, pair_tok, bucket_off, bucket_cnt, x_in, y_out, is_down);
        return;
    }
    }
#undef TC_CASE
}

// Compact pre/post kernels for dense Tensor Core streaming prefill (eliminating M=8 weight re-reads).
__global__ void pf_read_compact(const float *st, const float *rd, const float *weight,
                                float *x_out, Act *q_out, int n_tok, int width_d) {
    int tok = blockIdx.z;
    if (tok >= n_tok) return;
    const float *x = st + size_t(tok) * 3 * E;
    float *o = x_out + size_t(tok) * width_d;
    int ng = width_d >> 5;
    Act *qo = q_out ? (q_out + size_t(tok) * ng) : nullptr;
    int j = threadIdx.x, nw = blockDim.x >> 5, w = j >> 5, l = j & 31;
    float vals[12], v = 0.f;
    int c = 0;
    for (int g = w; g < ng; g += nw) {
        int i = (g << 5) + l;
        float t = fmaf(rd[0], x[3 * i], fmaf(rd[1], x[3 * i + 1], rd[2] * x[3 * i + 2]));
        vals[c++] = t;
        v += t * t;
    }
    float f = rsqrtf(blocksum(v) / width_d + 1e-5f);
    c = 0;
    for (int g = w; g < ng; g += nw) {
        int i = (g << 5) + l;
        float y = vals[c++] * f * weight[i];
        o[i] = y;
        if (qo) quant_warp_write(y, qo + g, l);
    }
}

__global__ void pf_layernorm_quant_compact(const float *x_in, const float *weight, const float *bias,
                                           float *out, Act *q_out, int n_tok, int width_d, float eps) {
    int tok = blockIdx.z;
    if (tok >= n_tok) return;
    const float *x = x_in + size_t(tok) * width_d;
    float *o = out + size_t(tok) * width_d;
    int ng = width_d >> 5;
    Act *qo = q_out ? (q_out + size_t(tok) * ng) : nullptr;
    int j = threadIdx.x, nw = blockDim.x >> 5, w = j >> 5, l = j & 31;
    float m = 0.f;
    for (int i = j; i < width_d; i += blockDim.x) m += x[i];
    m = blocksum(m) / width_d;
    float vals[12], v = 0.f;
    int c = 0;
    for (int g = w; g < ng; g += nw) {
        int i = (g << 5) + l;
        float t = x[i] - m;
        vals[c++] = t;
        v += t * t;
    }
    float f = rsqrtf(blocksum(v) / width_d + eps);
    c = 0;
    for (int g = w; g < ng; g += nw) {
        int i = (g << 5) + l;
        float y = vals[c++] * f * weight[i] + (bias ? bias[i] : 0.f);
        o[i] = y;
        if (qo) quant_warp_write(y, qo + g, l);
    }
}

template <class T>
__global__ void pf_write_compact(float *st, const T *mix, const float *w,
                                 const float *x, const float *z, int n_tok) {
    int tok = blockIdx.z;
    if (tok >= n_tok) return;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= E) return;
    float *s = st + size_t(tok) * 3 * E;
    float u = x[size_t(tok) * E + i] + (z ? z[size_t(tok) * E + i] : 0.f);
    float a = float(__float2half(s[i * 3]));
    float b = float(__float2half(s[i * 3 + 1]));
    float c = float(__float2half(s[i * 3 + 2]));
#pragma unroll
    for (int l = 0; l < 3; ++l) {
        float h = a * float(mix[3 * l]) + b * float(mix[3 * l + 1]) + c * float(mix[3 * l + 2]);
        s[3 * i + l] = __fadd_rn(float(__float2half(h)), __fmul_rn(w[l], u));
    }
}

__global__ void pf_route_compact(const float *logits, const float *bias, int *ids, float *weights, int n_tok) {
    int tok = blockIdx.z;
    if (tok >= n_tok) return;
    const float *logit = logits + size_t(tok) * 512;
    int *id_out = ids + size_t(tok) * K;
    float *w_out = weights + size_t(tok) * K;
    route_top_k(logit,bias,id_out,w_out);
}

__global__ void pf_gated_quant_compact(float *x_all, const float *gate_all, const float *w,
                                       Act *q_out, int n_tok) {
    int tok = blockIdx.z;
    if (tok >= n_tok) return;
    float *x = x_all + size_t(tok) * 1536;
    const float *gate = gate_all + size_t(tok) * 1536;
    int i = blockIdx.x * 64 + threadIdx.x;
    float t = x[i] * silu(gate[i]);
    float f = rsqrtf(blocksum(t * t) / 64 + 1e-5f);
    float y = t * f * w[i];
    x[i] = y;
    if (q_out) {
        int wp = threadIdx.x >> 5, ln = threadIdx.x & 31;
        quant_warp_write(y, q_out + size_t(tok) * 48 + blockIdx.x * 2 + wp, ln);
    }
}

__global__ void pf_reduce_norm_quant_compact(const float *dn_out, const float *weights, const float *rw,
                                             int n_tok, float *out, Act *qout) {
    int tok = blockIdx.z;
    if (tok >= n_tok) return;
    const float *parts = dn_out + size_t(tok) * K * D;
    const float *wt = weights + size_t(tok) * K;
    float *o = out + size_t(tok) * D;
    Act *qo = qout ? (qout + size_t(tok) * (D / 32)) : nullptr;
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float vals[3], v = 0.f;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        int g = w + c * 8;
        int i = (g << 5) + lane;
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < K; ++e) s = fmaf(parts[e * D + i], wt[e], s);
        vals[c] = s;
        v += s * s;
    }
    float f = rsqrtf(blocksum(v) / D + 1e-5f);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        int g = w + c * 8;
        int i = (g << 5) + lane;
        float y = vals[c] * f * rw[i];
        o[i] = y;
        if (qo) quant_warp_write(y, qo + g, lane);
    }
}

__global__ void pf_act_quant_compact_w(float *up_h, Act *qout, int n_rows, int width_f, bool do_quant) {
    int row = blockIdx.y;
    if (row >= n_rows) return;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= width_f) return;
    float *p = up_h + size_t(row) * width_f + i;
    float y = fmaxf(0.f, 16.f * tanhf(*p / 16.f));
    y = y * y;
    if (do_quant) quant_warp_write(y, qout + size_t(row) * (width_f >> 5) + (i >> 5), i & 31);
    else *p = y;
}

static inline bool can_pf_dense_tc(const W &w, bool has_tc) {
    if (w.type == 0) return true;
    return has_tc && (w.n & 31) == 0 && (!w.tiled || w.type == 8 || (w.m & 31) == 0) &&
           (w.type == 8 || w.type == 12 || w.type == 13 || w.type == 14) &&
           ((w.type == 8) || (w.n & 255) == 0);
}

static inline void launch_pf_dense(
    W w, const float *x, const Act *act, int n_tok,
    float *y, int x_stride, int y_stride, bool has_tc, cudaStream_t s) {
    if (n_tok <= 0) return;
    if (w.type == 0) {
        dim3 g((w.m + 7) / 8, (n_tok + 15) / 16);
        dense_f32_compact<<<g, 256, 0, s>>>(w, x, x_stride, n_tok, y, y_stride);
        return;
    }
    (void)has_tc;
    int ng_act = w.n >> 5;
    dim3 g((w.m + 31) / 32, (n_tok + 63) / 64);
    if (w.tiled) {
        switch (w.type) {
        case 8:  dense_tc_compact_tiled<8><<<g, 128, 0, s>>>(w, act, ng_act, n_tok, y, y_stride); return;
        case 12: dense_tc_compact_tiled<12><<<g, 128, 0, s>>>(w, act, ng_act, n_tok, y, y_stride); return;
        case 13: dense_tc_compact_tiled<13><<<g, 128, 0, s>>>(w, act, ng_act, n_tok, y, y_stride); return;
        case 14: dense_tc_compact_tiled<14><<<g, 128, 0, s>>>(w, act, ng_act, n_tok, y, y_stride); return;
        }
    } else {
        switch (w.type) {
        case 8:  dense_tc_compact_plain<8><<<g, 128, 0, s>>>(w, act, ng_act, n_tok, y, y_stride); return;
        case 12: dense_tc_compact_plain<12><<<g, 128, 0, s>>>(w, act, ng_act, n_tok, y, y_stride); return;
        case 13: dense_tc_compact_plain<13><<<g, 128, 0, s>>>(w, act, ng_act, n_tok, y, y_stride); return;
        case 14: dense_tc_compact_plain<14><<<g, 128, 0, s>>>(w, act, ng_act, n_tok, y, y_stride); return;
        }
    }
}

// Warp-owned buckets preserve token and top-k order without serial scatter.
__global__ void pf_route_scatter(const int *ids, int n, const int *cnt, const int *off,
                                 int *tok, int *rank) {
    int e=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x&31;
    if(e>=512 || !cnt[e]) return;
    int at=off[e], end=at+cnt[e];
    for(int tile=0;tile<n && at<end;tile+=32){
        int i=tile+lane;
        unsigned mask=__ballot_sync(0xffffffff,i<n && ids[i]==e);
        if(mask & (1u<<lane)){
            int dst=at+__popc(mask & ((1u<<lane)-1));
            tok[dst]=i/K;
            rank[dst]=i%K;
        }
        at+=__popc(mask);
    }
}

// By-value publication keeps staging independent of CPU scheduling.
struct PfFill { int key[512]; };
__global__ void pf_publish(Bank b, PfFill fill, int limit, int epoch) {
    int slot=blockIdx.x*blockDim.x+threadIdx.x;
    if(slot>=limit || fill.key[slot]<0) return;
    b.keys[slot]=fill.key[slot];
    b.age[slot]=epoch+1;
}
