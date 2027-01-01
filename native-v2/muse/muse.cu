// Wizza Muse: 100% Standalone Dense + DFlash2 CUDA Engine (zero llama.cpp / ggml / cuBLAS).
// Supports all 30 GGUF quant types (900/900 ordered pairs), all NVIDIA RTX 20/30/40/50 + Orin + DGX
// (SM 75 through SM 121+ with forward-compatible PTX), Windows & Linux, CUDA Graph capture,
// 32-row coalesced striped DP4A kernels, GQA 16:1 Split-K Flash-Decoding, GPU Top-K/Min-P filter,
// and adaptive double-buffered CPU layer spill for 6/8 GB GPUs or 256K context.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include "../runtime/src/hardware/device_probe.cuh"

namespace muse {
using namespace std;
using byte_t = unsigned char;

// Compile-time buffer strides (exact fit for Muse Glimmer 1.5 30B:
//   n_embd=6656, n_ff=19968, fc_in=5*6656=33280, q_dim=4096, vocab=202048).
constexpr int P = 20480;          // floats per activation row (fits n_ff=19968, multiple of 256!)
constexpr int TAP_P = 33280;      // floats per tap row (5 * 6656 = 33280)
constexpr int Q_STRIDE = 1040;    // Act blocks per row (33280 / 32)
constexpr int MAX_BATCH = 128;    // two 64-row GEMM tiles in one graph
constexpr int PAD_ROWS = 16;      // extra dummy rows so padded M=16 reads stay 100% in-bounds
constexpr int MAX_VERIFY = 16;    // max DFlash2 block / verify rows (1 anchor + 15 drafts)
constexpr int MAX_DRAFT = 15;     // max proposed tokens per round
constexpr int MAX_LAYERS = 64;
constexpr int MAX_DLAYERS = 8;
constexpr int MAX_TAPS = 8;

constexpr int SF_CAP = 1024;      // max GPU-filtered candidates per row (0% host fallback on softcap 30!)

#define CU(call)                                                                                   \
    do {                                                                                           \
        cudaError_t e_ = (call);                                                                   \
        if (e_ != cudaSuccess)                                                                     \
            throw runtime_error(string(#call) + ": " + cudaGetErrorString(e_));                    \
    } while (0)

__device__ __forceinline__ float sum(float a) {
#pragma unroll
    for (int i = 16; i; i >>= 1)
        a += __shfl_xor_sync(0xffffffff, a, i);
    return a;
}
__device__ __forceinline__ float mx(float a) {
#pragma unroll
    for (int i = 16; i; i >>= 1)
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, i));
    return a;
}
__device__ __forceinline__ float sig(float a) { return 1.f / (1.f + expf(-a)); }
__device__ __forceinline__ float silu(float a) { return a * sig(a); }

struct W {
    const byte_t *p = nullptr;
    int type = 0, n = 0, m = 0, bytes = 0;
    bool striped = false;
    bool spilled = false;
    const byte_t *host_p = nullptr; // pinned host copy (already pre-striped if striped==true!)
    size_t total_bytes = 0;
    const int *tile_ids = nullptr;
};

#include "muse_formats.cuh"
#include "muse_quant.cuh"
#include "muse_attn.cuh"
#include "muse_draft.cuh"
#include "muse_tiles.cuh"
#include "muse_tc_attn.cuh"

// ============================================================================
// Fused Logit Scale + Softcap + Row Argmax / Maxval (Target LM Head)
// ============================================================================

__global__ void logit_scale_softcap_max(float *logits, int vocab, float logit_scale, float softcap,
                                        float *row_max, int *row_best) {
    // Grid: (256, rows), Block: 256 -> Stage 1 applies scale & softcap in-place + block max!
    // Wait: we use 2-stage reduction via sh_max/sh_id to return exact (max, argmax) in 1 pass!
    int row = blockIdx.y;
    int chunk = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    __shared__ float sm[8];
    __shared__ int si[8];

    float *lr = logits + size_t(row) * vocab;
    int stride = gridDim.x * blockDim.x;
    float bm = -1e38f;
    int bi = -1;
    const bool do_cap = softcap > 0.f;
    const float inv_cap = do_cap ? (1.f / softcap) : 0.f;

    for (int i = chunk * blockDim.x + tid; i < vocab; i += stride) {
        float v = lr[i] * logit_scale;
        if (do_cap) v = softcap * tanhf(v * inv_cap);
        lr[i] = v;
        if (v > bm || (v == bm && i < bi)) { bm = v; bi = i; }
    }
#pragma unroll
    for (int off = 16; off; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, bm, off);
        int oi = __shfl_xor_sync(0xffffffff, bi, off);
        if (ov > bm || (ov == bm && oi < bi)) { bm = ov; bi = oi; }
    }
    if (!lane) { sm[wid] = bm; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : -1e38f;
        int id = (lane < 8) ? si[lane] : -1;
#pragma unroll
        for (int off = 4; off; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, v, off);
            int oi = __shfl_xor_sync(0xffffffff, id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (!lane) {
            row_max[size_t(row) * gridDim.x + chunk] = v;
            row_best[size_t(row) * gridDim.x + chunk] = id;
        }
    }
}

__global__ void reduce_row_max(const float *part_max, const int *part_best,
                               float *out_max, int *out_best, int n_chunks) {
    int row = blockIdx.x;
    int tid = threadIdx.x; // 256 threads (matches n_chunks=256!)
    int wid = tid >> 5, lane = tid & 31;
    __shared__ float sm[8];
    __shared__ int si[8];

    float bm = (tid < n_chunks) ? part_max[size_t(row) * n_chunks + tid] : -1e38f;
    int bi = (tid < n_chunks) ? part_best[size_t(row) * n_chunks + tid] : -1;
    for(int i=tid+256;i<n_chunks;i+=256){
        float x=part_max[size_t(row)*n_chunks+i];
        int idx=part_best[size_t(row)*n_chunks+i];
        if(x>bm || (x==bm && idx<bi)){bm=x;bi=idx;}
    }
#pragma unroll
    for (int off = 16; off; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, bm, off);
        int oi = __shfl_xor_sync(0xffffffff, bi, off);
        if (ov > bm || (ov == bm && oi < bi)) { bm = ov; bi = oi; }
    }
    if (!lane) { sm[wid] = bm; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : -1e38f;
        int id = (lane < 8) ? si[lane] : -1;
#pragma unroll
        for (int off = 4; off; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, v, off);
            int oi = __shfl_xor_sync(0xffffffff, id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (!lane) {
            out_max[row] = v;
            out_best[row] = id;
        }
    }
}

// ============================================================================
// GPU Top-K / Min-P / Top-P Candidate Filter (ms_sample_filter)
// Handles Official Muse sampling (temp=1.0, top_k=64, top_p=0.95, min_p=0)
// AND Nemo/custom sampling (min_p > 0, top_k == 0) in ~18 us with < 4 KB PCIe!
// ============================================================================

__global__ void sf_histogram(const float *logits, const float *row_max,
                             int *hist, int vocab) {
    // Piecewise 256-bin histogram covering full softcap span [0, 58.3] below row_max:
    //   bins   0..127: [ 0.0, 16.0) at 0.125 logit width (high resolution near peak)
    //   bins 128..254: [16.0, 58.3) at 0.333 logit width (covers confident code/JSON tails!)
    __shared__ int sh[256];
    int tid = threadIdx.x;
    sh[tid] = 0;
    __syncthreads();

    int row = blockIdx.y;
    const float vmax = row_max[row];
    const float *lr = logits + size_t(row) * vocab;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < vocab; i += stride) {
        float delta = vmax - lr[i];
        int b;
        if (delta <= 0.f)       b = 0;
        else if (delta < 16.f)  b = int(delta * 8.f);
        else                    b = 128 + int((delta - 16.f) * 3.f);
        if (b > 255) b = 255;
        atomicAdd(&sh[b], 1);
    }
    __syncthreads();
    if (sh[tid]) atomicAdd(&hist[row * 256 + tid], sh[tid]);
}

__global__ void sf_find_floor(const int *hist, const float *row_max,
                              float *row_floor, int *row_counts, float *row_sums,
                              int top_k, float temp, float min_p) {
    int row = blockIdx.x;
    if (threadIdx.x != 0) return;
    float vmax = row_max[row];
    float floor_v = -1e38f;
    if (min_p > 0.f && min_p <= 1.f) {
        floor_v = fmaxf(floor_v, vmax + temp * logf(min_p) - 1e-4f);
    }
    if (top_k > 0 && top_k <= 256) {
        int acc = 0;
        int cut = 255;
        const int *hr = hist + row * 256;
        for (int b = 0; b < 256; ++b) {
            acc += hr[b];
            if (acc >= top_k) {
                cut = b;
                break;
            }
        }
        if (cut < 255 && acc <= SF_CAP) {
            float cut_delta = (cut < 128)
                ? (float(cut + 1) * 0.125f)
                : (16.f + float(cut - 127) * (1.f / 3.f));
            float k_floor = vmax - cut_delta - 1e-5f;
            floor_v = fmaxf(floor_v, k_floor);
        } else {
            // Too many ties in histogram bins -> signal instant host fallback without atomic storm!
            row_floor[row] = 1e38f;
            row_counts[row] = SF_CAP + 1;
            row_sums[row] = 0.f;
            return;
        }
    }
    row_floor[row] = floor_v;
    row_counts[row] = 0;
    row_sums[row] = 0.f;
}

__global__ void sf_collect(const float *logits, const float *row_max, const float *row_floor,
                           int *row_counts, float *row_sums, int *out_ids, float *out_vals,
                           int vocab, float inv_temp, int need_sum) {
    // Grid: (128, rows), Block: 256
    __shared__ float sh_s[8];
    int row = blockIdx.y;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float vmax = row_max[row];
    const float floor_v = row_floor[row];
    const float *lr = logits + size_t(row) * vocab;
    int *id_dst = out_ids + size_t(row) * SF_CAP;
    float *val_dst = out_vals + size_t(row) * SF_CAP;
    int stride = gridDim.x * blockDim.x;
    float s_loc = 0.f;

    for (int i = blockIdx.x * blockDim.x + tid; i < vocab; i += stride) {
        float v = lr[i];
        if (need_sum) s_loc += expf((v - vmax) * inv_temp);
        if (v >= floor_v) {
            int pos = atomicAdd(&row_counts[row], 1);
            if (pos < SF_CAP) {
                id_dst[pos] = i;
                val_dst[pos] = v;
            }
        }
    }
    if (need_sum) {
        s_loc = sum(s_loc);
        if (!lane) sh_s[wid] = s_loc;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 8) ? sh_s[lane] : 0.f;
            tot = sum(tot);
            if (!lane) atomicAdd(&row_sums[row], tot);
        }
    }
}

// ============================================================================
// Main Standalone Wizza Muse Engine
// ============================================================================

struct MuseConfig {
    int n_layer = 52;
    int n_embd = 6656;
    int n_ff = 19968;
    int n_head = 32;
    int n_head_kv = 2;
    int head_dim = 128;
    int n_vocab = 202048;
    int n_swa = 2048;
    float freq_base = 500000.f;
    float rms_eps = 1e-5f;
    float post_eps = 1e-8f;
    float logit_scale = 0.1961161345243454f;
    float softcap = 20.f;
    int swa_pattern[MAX_LAYERS] = {};

    // Draft (DFlash2) config
    int has_draft = 0;
    int d_layers = 5;
    int d_head = 32;
    int d_head_kv = 8;
    int d_block_size = 16;
    int d_conv_k = 2;
    int d_conv_group = 16;
    int d_rank = 256;
    int d_topk = 16;
    int d_swa = 2048;
    int d_mask_tok = 201818;
    int n_taps = 5;
    int taps[MAX_TAPS] = {2, 14, 26, 38, 50};
};

struct LayerWeights {
    const float *attn_norm = nullptr;
    const float *post_attn_norm = nullptr;
    const float *attn_q_norm = nullptr;
    const float *attn_k_norm = nullptr;
    const float *ffn_norm = nullptr;
    const float *post_ffn_norm = nullptr;
    W wq, wk, wv, wgate, wo;
    W ffn_gate, ffn_up, ffn_down;
    bool spilled = false;
    size_t spill_bytes = 0;
    byte_t *spill_host = nullptr; // single contiguous pinned host slab for all 8 matrices of this layer!
    size_t off_wq = 0, off_wk = 0, off_wv = 0, off_wgate = 0, off_wo = 0;
    size_t off_fg = 0, off_fu = 0, off_fd = 0;
};

struct DraftLayerWeights {
    const float *attn_norm = nullptr;
    const float *attn_q_norm = nullptr;
    const float *attn_k_norm = nullptr;
    const float *ffn_norm = nullptr;
    const float *attn_conv_base = nullptr;
    const float *ffn_conv_base = nullptr;
    W attn_conv_proj, ffn_conv_proj;
    W wq, wk, wv, wo;
    W ffn_gate, ffn_up, ffn_down;
};

struct RawTensor {
    string name;
    int type, n, m;
    const byte_t *src;
    size_t bytes;
};

struct GraphSlot {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    void clear() {
        if (exec) { cudaGraphExecDestroy(exec); exec = nullptr; }
        if (graph) { cudaGraphDestroy(graph); graph = nullptr; }
    }
};

__global__ void remap_draft_top16(int *ids, const int *tiles) {
    const int i = threadIdx.x;
    const int id = ids[i];
    if (id >= 0) ids[i] = tiles[id >> 5] * 32 + (id & 31);
}

struct Engine {
    MuseConfig cfg;
    int ctx = 65536;
    int swa_ring = 2112;
    int draft_ring = 2112;
    int pos = 0;
    int draft_pos = 0;
    static constexpr int MAX_SNAPS = 2;
    struct PrefixSnap {
        bool valid = false;
        int pos = 0;
        int draft_pos = 0;
        vector<half> swa_kv;
        vector<half> draft_kv;
    };
    PrefixSnap snaps[MAX_SNAPS]{};
    bool sleep_wait = true;
    bool initialized = false;
    int resident_layers = 0;
    int spilled_layers = 0;
    int has_tc = 0;
    int batch_rows = 64;
    size_t vram_allocated = 0;

    cudaStream_t stream = nullptr;
    cudaStream_t aux = nullptr;
    cudaStream_t io_stream = nullptr;
    cudaEvent_t ev_main = nullptr;
    cudaEvent_t ev_aux = nullptr;
    cudaEvent_t ev_io[2] = {nullptr, nullptr};
    cudaEvent_t ev_done = nullptr;
    cudaEvent_t ev_stage = nullptr;
    cudaEvent_t ev_commit = nullptr;

    vector<void *> gpu_allocs;
    vector<void *> host_allocs;
    vector<RawTensor> raw_tensors;

    // CPU-resident token_embd (view into caller's mmap; zero VRAM!)
    W tok_embd_cpu;

    // Target GPU weights
    const float *output_norm = nullptr;
    W output_w;
    LayerWeights layers[MAX_LAYERS];
    int tap_index_of_layer[MAX_LAYERS];

    // Draft GPU weights
    const float *d_enc_norm = nullptr;
    const float *d_output_norm = nullptr;
    W d_fc, d_sel_hidden, d_sel_prev, d_sel_next;
    DraftLayerWeights dlayers[MAX_DLAYERS];

    // KV caches: flat FP16 ring for SWA layers, elastic 4K-token paged pool (FP16 or Q8_0) for Global layers!
    bool global_kv_q8 = false;
    bool kv_mode_explicit = false;
    half *k_cache[MAX_LAYERS] = {};
    half *v_cache[MAX_LAYERS] = {};
    half *k_pages_host[MAX_LAYERS][KV_MAX_PAGES] = {};
    half *v_pages_host[MAX_LAYERS][KV_MAX_PAGES] = {};
    half **k_pages_dev[MAX_LAYERS] = {};
    half **v_pages_dev[MAX_LAYERS] = {};
    int8_t *k_q8_pages_host[MAX_LAYERS][KV_MAX_PAGES] = {};
    int8_t *v_q8_pages_host[MAX_LAYERS][KV_MAX_PAGES] = {};
    half *k_sc_pages_host[MAX_LAYERS][KV_MAX_PAGES] = {};
    half *v_sc_pages_host[MAX_LAYERS][KV_MAX_PAGES] = {};
    int8_t **k_q8_pages_dev[MAX_LAYERS] = {};
    int8_t **v_q8_pages_dev[MAX_LAYERS] = {};
    half **k_sc_pages_dev[MAX_LAYERS] = {};
    half **v_sc_pages_dev[MAX_LAYERS] = {};
    int global_pages_alloc = 0;
    int global_pages_max = 0;
    half *dk_cache[MAX_DLAYERS] = {};
    half *dv_cache[MAX_DLAYERS] = {};
    half *dk_noise = nullptr;
    half *dv_noise = nullptr;
    int dyn_stride = 2048;

    // Double-buffered GPU staging for spilled layers (only allocated if spilled_layers > 0)
    byte_t *spill_stage[2] = {nullptr, nullptr};
    size_t max_layer_bytes = 0;

    // Activation & workspace buffers (allocated once, reused by all CUDA graphs!)
    byte_t *h_embd_stage = nullptr;    // pinned host staging for token_embd rows
    byte_t *d_embd_stage = nullptr;    // GPU copy of token_embd rows
    int *d_pos = nullptr;
    int *d_anchor = nullptr;
    float *h_buf = nullptr;            // [MAX_BATCH, P]
    float *norm_buf = nullptr;         // [MAX_BATCH, P]
    Act *act_q = nullptr;              // [MAX_BATCH, Q_STRIDE]
    float *q_buf = nullptr;            // [MAX_BATCH, P]
    float *k_buf = nullptr;            // [MAX_BATCH, P]
    float *v_buf = nullptr;            // [MAX_BATCH, P]
    float *gate_buf = nullptr;         // [MAX_BATCH, P]
    float *up_buf = nullptr;           // [MAX_BATCH, P]
    float *o_buf = nullptr;            // [MAX_BATCH, P]
    float *split_out = nullptr;        // [MAX_BATCH, 32, ATTN_SPLITS_GLOBAL, 128]
    float *split_m = nullptr;          // [MAX_BATCH, 32, ATTN_SPLITS_GLOBAL]
    float *split_l = nullptr;          // [MAX_BATCH, 32, ATTN_SPLITS_GLOBAL]
    float *splitk_buf = nullptr;       // [4, MAX_BATCH, 512] deterministic Split-K scratch (256 KB)
    float *tap_buf = nullptr;          // [MAX_BATCH, n_taps * n_embd]
    float *logits_buf = nullptr;       // [MAX_VERIFY, n_vocab]
    float *part_max = nullptr;         // [MAX_VERIFY, 256]
    int *part_best = nullptr;          // [MAX_VERIFY, 256]
    float *row_max = nullptr;          // [MAX_VERIFY]
    int *row_best = nullptr;           // [MAX_VERIFY]

    // GPU sample filter scratch
    int *sf_hist = nullptr;            // [MAX_VERIFY, 256]
    float *sf_floor = nullptr;         // [MAX_VERIFY]
    int *sf_counts = nullptr;          // [MAX_VERIFY]
    float *sf_sums = nullptr;          // [MAX_VERIFY]
    int *sf_ids = nullptr;             // [MAX_VERIFY, SF_CAP]
    float *sf_vals = nullptr;          // [MAX_VERIFY, SF_CAP]

    // Draft workspace
    float *d_h_buf = nullptr;          // [MAX_VERIFY, P]
    float *d_dyn_buf = nullptr;        // [MAX_VERIFY, P]
    float *d_conv_buf = nullptr;       // [MAX_VERIFY, P]
    float *d_embd_out = nullptr;       // [MAX_VERIFY, P]
    CandPair *d_top16_s1 = nullptr;    // [MAX_DRAFT, 256 * 16]
    int *d_cand_ids = nullptr;         // [MAX_DRAFT, 16]
    float *d_unary = nullptr;          // [MAX_DRAFT, 16]
    float *d_scores = nullptr;         // [MAX_DRAFT, 16 * 16]
    float *d_u_rand = nullptr;         // [MAX_DRAFT]
    int *d_proposed = nullptr;         // [MAX_DRAFT]
    float *d_q_probs = nullptr;        // [MAX_DRAFT, 16]

    // Pinned host return & input scalar buffers (zero race with cudaMemcpyAsync!)
    int *h_pos = nullptr;
    int *h_commit_pos = nullptr;
    int *h_anchor = nullptr;
    int *h_best = nullptr;             // [MAX_VERIFY]
    int *h_cand_ids = nullptr;         // [MAX_DRAFT * 16]
    float *h_scores = nullptr;         // [MAX_DRAFT * 16 * 16]
    float *h_u_rand = nullptr;         // [MAX_DRAFT]
    int *h_proposed = nullptr;         // [MAX_DRAFT]
    float *h_q_probs = nullptr;        // [MAX_DRAFT * 16]

    // Hot decode/verify (1, 4, 8, 16) + draft propose (4, 8, 16) + M=64 prefill (no-commit, commit)!
    bool gate_mma[MAX_BATCH+1]={};
    bool tc_prefill=false;
    int attn_tile[2]={8,8};
    bool fused_head[MAX_VERIFY+1]={};
    void emit_head(int rows,bool fused){
        if(!fused){
            dispatch_mm(output_w, norm_buf, act_q, logits_buf, cfg.n_vocab, rows, 0, stream);
            logit_scale_softcap_max<<<dim3(256, rows), 256, 0, stream>>>(
                logits_buf, cfg.n_vocab, cfg.logit_scale, cfg.softcap, part_max, part_best);
            reduce_row_max<<<rows, 256, 0, stream>>>(part_max, part_best, row_max, row_best, 256);
            return;
        }
        // The last FFN is finished. Reuse two idle buffers for tile maxima.
        int tiles=output_w.m/32;
        MuseHead h{cfg.logit_scale,cfg.softcap,gate_buf,reinterpret_cast<int*>(up_buf)};
        switch(rows){
            case 4:muse_head_q5<4><<<tiles,32,0,stream>>>(output_w,act_q,logits_buf,h);break;
            case 8:muse_head_q5<8><<<tiles,32,0,stream>>>(output_w,act_q,logits_buf,h);break;
            case 16:muse_head_q5<16><<<tiles,32,0,stream>>>(output_w,act_q,logits_buf,h);break;
            default:throw runtime_error("Muse head width");
        }
        reduce_row_max<<<rows,256,0,stream>>>(h.maxima,h.indices,row_max,row_best,tiles);
    }
    void tune_head(){
        if(!has_tc || !output_w.striped || output_w.type!=13 || output_w.m!=cfg.n_vocab ||
           output_w.m/32>P || output_w.m/32<2048 || output_w.m%32) return;
        vector<Act> x(size_t(output_w.n/32)*ACT_T_STRIDE);
        unsigned u=707;
        for(auto &a:x){
            a.scale=.0001f;
            for(auto &q:a.q){u=u*1664525u+1013904223u;q=int(u);}
        }
        CU(cudaMemcpyAsync(act_q,x.data(),x.size()*sizeof(Act),cudaMemcpyHostToDevice,stream));
        struct Events {
            cudaEvent_t a=nullptr,b=nullptr;
            ~Events(){if(a)cudaEventDestroy(a);if(b)cudaEventDestroy(b);}
        } tm;
        CU(cudaEventCreate(&tm.a));CU(cudaEventCreate(&tm.b));
        for(int rows:{4,8,16}){
            auto bench=[&](bool fast){
                CU(cudaEventRecord(tm.a,stream));
                emit_head(rows,fast);
                CU(cudaEventRecord(tm.b,stream));CU(cudaEventSynchronize(tm.b));
                float ms=0;CU(cudaEventElapsedTime(&ms,tm.a,tm.b));return ms;
            };
            auto read=[&](){
                size_t n=size_t(rows)*cfg.n_vocab;
                vector<unsigned> data(n+2*rows);
                CU(cudaMemcpy(data.data(),logits_buf,n*4,cudaMemcpyDeviceToHost));
                CU(cudaMemcpy(data.data()+n,row_max,rows*4,cudaMemcpyDeviceToHost));
                CU(cudaMemcpy(data.data()+n+rows,row_best,rows*4,cudaMemcpyDeviceToHost));
                return data;
            };
            bench(false);auto ref=read();
            bench(true);if(read()!=ref)continue;
            float base[5],fast[5];
            for(int j=0;j<5;j++){
                if(j&1){base[j]=bench(false);fast[j]=bench(true);}
                else{fast[j]=bench(true);base[j]=bench(false);}
            }
            sort(base,base+5);sort(fast,fast+5);
            fused_head[rows]=fast[2]<base[2]*.98f;
        }
    }
    void tune_attention(){
        // Benchmark scratch is the unused first sliding layer before the first prompt.
        if(!cfg.swa_pattern[0] || !k_cache[0] || !v_cache[0] || cfg.n_swa<256) return;
        int start=min(cfg.n_swa,1536);
        const int count=(start+64)*256;
        vector<half> data(count);
        for(int i=0;i<count;i++)data[i]=__float2half(float((i*73+31)%251-125)/128.f);
        CU(cudaMemcpyAsync(k_cache[0],data.data(),count*sizeof(half),cudaMemcpyHostToDevice,stream));
        CU(cudaMemcpyAsync(v_cache[0],data.data(),count*sizeof(half),cudaMemcpyHostToDevice,stream));
        vector<float> q(64*P);
        for(size_t i=0;i<q.size();i++)q[i]=float(int((i*37+19)%257)-128)/128.f;
        CU(cudaMemcpyAsync(q_buf,q.data(),q.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
        CU(cudaMemsetAsync(gate_buf,0,q.size()*sizeof(float),stream));
        CU(cudaMemcpyAsync(d_pos,&start,sizeof(int),cudaMemcpyHostToDevice,stream));
        struct Events{
            cudaEvent_t a=nullptr,b=nullptr;
            ~Events(){if(a)cudaEventDestroy(a);if(b)cudaEventDestroy(b);}
        } tm;
        CU(cudaEventCreate(&tm.a));CU(cudaEventCreate(&tm.b));
        for(int rows:{8,64}){
            auto bench=[&](int qt){
                CU(cudaEventRecord(tm.a,stream));
                for(int it=0;it<3;++it){
#define TUNE_Q(Q) case Q: gqa16_flash_prefill<Q><<<dim3(rows/Q,8,2),Q*32,0,stream>>>(q_buf,gate_buf,k_cache[0],v_cache[0],nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,norm_buf,act_q,d_pos,rows,cfg.n_swa,swa_ring,0,1.f/sqrtf(128.f),1);break
                    switch(qt){TUNE_Q(1);TUNE_Q(2);TUNE_Q(4);TUNE_Q(8);}
#undef TUNE_Q
                }
                CU(cudaEventRecord(tm.b,stream));CU(cudaEventSynchronize(tm.b));
                float ms=0;CU(cudaEventElapsedTime(&ms,tm.a,tm.b));return ms/3;
            };
            float best=1e9f;
            vector<float> ref(rows*4096),test(ref.size());
            for(int qt:{8,4,2,1}){
                bench(qt);
                float v[3];
                for(int j=0;j<3;j++)v[j]=bench(qt);
                sort(v,v+3);
                CU(cudaMemcpy2D(test.data(),4096*sizeof(float),norm_buf,P*sizeof(float),
                                4096*sizeof(float),rows,cudaMemcpyDeviceToHost));
                if(qt==8)ref=test;
                if(memcmp(test.data(),ref.data(),test.size()*sizeof(float)))continue;
                if(v[1]<best*0.97f){attn_tile[rows==64]=qt;best=v[1];}
            }
        }
        CU(cudaMemsetAsync(d_pos,0,2*sizeof(int),stream));
        CU(cudaStreamSynchronize(stream));
    }
    void tune_tiles() {
        if(!has_tc)return;
#ifdef WIZZA_MUSE_TEST
        // FP16 probability packing is not bit exact. Test binaries only.
        tc_prefill = getenv("WIZZA_MUSE_VALIDATE_TC") && string(getenv("WIZZA_MUSE_VALIDATE_TC"))=="1";
#endif
        for(int l=0;l<cfg.n_layer;++l){
            const auto &L=layers[l];
            if(L.spilled || !muse_gate_shape(L.ffn_gate,L.ffn_up))continue;
            const W &a=L.ffn_gate, &b=L.ffn_up;
            // The activation arena is unused until the first prompt.
            vector<Act> x(size_t(a.n/32)*ACT_T_STRIDE);
            unsigned state=37;
            for(auto &u:x){
                u.scale=0.004f+float(state%13)*.001f;
                for(int &v:u.q){state=1664525u*state+1013904223u; v=int(state);}
            }
            CU(cudaMemcpyAsync(act_q,x.data(),x.size()*sizeof(Act),cudaMemcpyHostToDevice,stream));
            struct Timers{
                cudaEvent_t start=nullptr,stop=nullptr;
                ~Timers(){if(start)cudaEventDestroy(start);if(stop)cudaEventDestroy(stop);}
            } tm;
            CU(cudaEventCreate(&tm.start)); CU(cudaEventCreate(&tm.stop));
            for(int m:{4,8,16,32,64,128}){
                if (m>batch_rows) break;
                auto bench=[&](bool fast){
                    CU(cudaEventRecord(tm.start,stream));
                    if(fast)muse_gate_launch(a,b,act_q,gate_buf,up_buf,m,stream);
                    else dispatch_dual_mm(a,b,norm_buf,act_q,gate_buf,up_buf,P,m,0,
                                         stream,aux,ev_main,ev_aux,P,true);
                    CU(cudaEventRecord(tm.stop,stream));
                    CU(cudaEventSynchronize(tm.stop));
                    float ms=0;
                    CU(cudaEventElapsedTime(&ms,tm.start,tm.stop));return ms;
                };
                vector<float> ref(size_t(m)*a.m*2), test(ref.size());
                auto read=[&](vector<float>& r){
                    for(int j=0;j<2;++j)
                        CU(cudaMemcpy2D(r.data()+j*size_t(m)*a.m,a.m*sizeof(float),
                             j?up_buf:gate_buf,P*sizeof(float),a.m*sizeof(float),m,cudaMemcpyDeviceToHost));
                };
                bench(false);read(ref);bench(true);read(test);
                if(memcmp(ref.data(),test.data(),ref.size()*sizeof(float))){
#ifdef WIZZA_MUSE_TEST
                    int diffs=0;
                    float err=0;
                    for(int i=0;i<ref.size();i++)if(ref[i]!=test[i]){
                        err=max(err,fabsf(ref[i]-test[i]));diffs++;
                    }
                    fprintf(stderr,"Mismatch M%d diff %d max %g\n",m,diffs,err);
#endif
                    continue;
                }
                float t0[5],t1[5];
                for(int i=0;i<5;++i){
                    if(i&1){t1[i]=bench(true);t0[i]=bench(false);}
                    else{t0[i]=bench(false);t1[i]=bench(true);}
                }
                sort(t0,t0+5);sort(t1,t1+5);
                gate_mma[m]=t1[2]<0.97f*t0[2];
#ifdef WIZZA_MUSE_TEST
                fprintf(stderr,"Muse tile M%d ref %.4f reg %.4f parity ok pick %d\n",m,t0[2],t1[2],int(gate_mma[m]));
#endif
            }
            break;
        }
    }
    GraphSlot g_target_logits[MAX_VERIFY + 1];
    GraphSlot g_propose[MAX_VERIFY + 1];
    GraphSlot g_prefill[4], g_tree[2];
    GraphSlot g_short[MAX_VERIFY+1], g_commit[MAX_VERIFY+1];
    int *draft_tiles = nullptr;
    bool shortlist = false, tree_arm = false, defer_best = false, tree_pending = false;
    int tree_pick = -1, tree_rows = 0;
    static constexpr int short_rows = 65536;
    // Only speculative logits use the compact head. Target always uses the complete table.
    int dense_plan(const int *tiles, int n) {
        shortlist = false;
        if (!n || !cfg.has_draft || !output_w.striped || cfg.n_vocab <= short_rows) return 0;
        // Only select whole 32-row tiles with a single-warp head reduction.
        if (output_w.type==21 || cfg.n_vocab % 32) return 0;
        if (!tiles || n != short_rows/32) return -1;
        for (int i=0;i<n;i++)
            if (tiles[i]<0 || tiles[i]>=cfg.n_vocab/32 || (i && tiles[i]<=tiles[i-1])) return -1;
        if (!draft_tiles) {
            size_t available=0,total=0;
            CU(cudaMemGetInfo(&available,&total));
            if(available < (64ull<<20)) return 0;
            draft_tiles=galloc<int>(n);
        }
        CU(cudaMemcpyAsync(draft_tiles,tiles,n*sizeof(int),cudaMemcpyHostToDevice,stream));
        CU(cudaStreamSynchronize(stream));
        shortlist=true;
        return 1;
    }
    void accept_leaf(int slot, int depth) {
        // Leaf slots lie strictly after the trunk. Copy only the selected KV row
        // and its taps before draft injection, including both Q8 scale arrays.
        int from=pos+slot, to=pos+depth;
        int fp=from >> KV_PAGE_SHIFT, tp=to >> KV_PAGE_SHIFT;
        int fi=from & KV_PAGE_MASK, ti=to & KV_PAGE_MASK;
        const int width=cfg.n_head_kv*cfg.head_dim;
        auto row=[&](auto *dst,int di,auto *src,int si,int n){
            CU(cudaMemcpyAsync(dst+size_t(di)*n,src+size_t(si)*n,n*sizeof(*dst),cudaMemcpyDeviceToDevice,stream));
        };
        for(int l=0;l<cfg.n_layer;++l){
            if(cfg.swa_pattern[l]){
                row(k_cache[l],to%swa_ring,k_cache[l],from%swa_ring,width);
                row(v_cache[l],to%swa_ring,v_cache[l],from%swa_ring,width);
            } else if(global_kv_q8){
                row(k_q8_pages_host[l][tp],ti,k_q8_pages_host[l][fp],fi,width);
                row(v_q8_pages_host[l][tp],ti,v_q8_pages_host[l][fp],fi,width);
                row(k_sc_pages_host[l][tp],ti,k_sc_pages_host[l][fp],fi,width/32);
                row(v_sc_pages_host[l][tp],ti,v_sc_pages_host[l][fp],fi,width/32);
            } else {
                row(k_pages_host[l][tp],ti,k_pages_host[l][fp],fi,width);
                row(v_pages_host[l][tp],ti,v_pages_host[l][fp],fi,width);
            }
        }
        row(tap_buf,depth,tap_buf,slot,TAP_P);
    }

    Engine() {
        for (int i = 0; i < MAX_LAYERS; ++i) {
            cfg.swa_pattern[i] = ((i % 4) != 3) ? 1 : 0;
            tap_index_of_layer[i] = -1;
        }
    }

    ~Engine() {
        for (int i = 0; i <= MAX_VERIFY; ++i) {
            g_target_logits[i].clear();
            g_propose[i].clear();
            g_short[i].clear();
            g_commit[i].clear();
        }
        g_tree[0].clear(); g_tree[1].clear();
        for(auto &graph:g_prefill) graph.clear();
        if (ev_main) cudaEventDestroy(ev_main);
        if (ev_aux) cudaEventDestroy(ev_aux);
        if (ev_io[0]) cudaEventDestroy(ev_io[0]);
        if (ev_io[1]) cudaEventDestroy(ev_io[1]);
        if (ev_done) cudaEventDestroy(ev_done);
        if (ev_stage) cudaEventDestroy(ev_stage);
        if (ev_commit) cudaEventDestroy(ev_commit);
        if (stream) cudaStreamDestroy(stream);
        if (aux) cudaStreamDestroy(aux);
        if (io_stream) cudaStreamDestroy(io_stream);
        for (void *p : gpu_allocs) cudaFree(p);
        for (void *p : host_allocs) cudaFreeHost(p);
    }

    template <typename T>
    T *galloc(size_t count, int zero = -1) {
        T *p = nullptr;
        size_t sz = count * sizeof(T);
        if (sz == 0) sz = 16;
        CU(cudaMalloc(&p, sz));
        gpu_allocs.push_back(p);
        vram_allocated += sz;
        if (zero >= 0) CU(cudaMemset(p, zero, sz));
        return p;
    }

    template <typename T>
    T *halloc(size_t count) {
        T *p = nullptr;
        size_t sz = max(size_t(16), count * sizeof(T));
        CU(cudaHostAlloc(&p, sz, cudaHostAllocDefault));
        host_allocs.push_back(p);
        return p;
    }

    void sync_stream() {
        if (!sleep_wait) {
            CU(cudaStreamSynchronize(stream));
            return;
        }
        CU(cudaEventRecord(ev_done, stream));
        CU(cudaEventSynchronize(ev_done));
    }

    void add_raw(const char *name, int type, int n, int m, const void *src, size_t bytes) {
        raw_tensors.push_back({string(name), type, n, m, static_cast<const byte_t *>(src), bytes});
    }

    // Simple bump-allocator GPU Arena (collapses ~950 cudaMallocs into ~5 arenas -> reclaims 500+ MiB WDDM slack!)
    struct Arena {
        byte_t *base = nullptr;
        size_t cap = 0, used = 0;
        static size_t align256(size_t x) { return (x + 255) & ~size_t(255); }
        void init(Engine &e, size_t total_bytes) {
            cap = align256(max(size_t(256), total_bytes));
            used = 0;
            base = e.galloc<byte_t>(cap);
        }
        template <typename T>
        T *alloc(size_t count, int zero = -1, cudaStream_t s = nullptr) {
            size_t sz = count * sizeof(T);
            size_t off = align256(used);
            if (off + sz > cap) throw runtime_error("GPU arena overflow");
            used = off + sz;
            T *p = reinterpret_cast<T *>(base + off);
            if (zero >= 0 && sz > 0) {
                if (s) CU(cudaMemsetAsync(p, zero, sz, s));
                else   CU(cudaMemset(p, zero, sz));
            }
            return p;
        }
    };

    Arena arena_scratch;
    Arena arena_swa_kv;
    Arena arena_draft_w;
    Arena arena_target_w;

    // Upload a 1D/3D F32 tensor into an Arena (zero individual cudaMalloc fragmentation!)
    const float *upload_f32_arena(Arena &ar, const RawTensor &rt) {
        float *p = ar.alloc<float>(rt.bytes / sizeof(float));
        CU(cudaMemcpyAsync(p, rt.src, rt.bytes, cudaMemcpyHostToDevice, stream));
        CU(cudaStreamSynchronize(stream));
        return p;
    }

    // Upload a 2D weight matrix into an Arena and stripe in-place if eligible
    W upload_weight_arena(Arena &ar, const RawTensor &rt, bool allow_stripe,
                          byte_t *scratch, size_t scratch_bytes) {
        W w;
        w.type = rt.type;
        w.n = rt.n;
        w.m = rt.m;
        w.bytes = int(rt.bytes / size_t(rt.m));
        w.total_bytes = rt.bytes;
        byte_t *gp = ar.alloc<byte_t>(rt.bytes);
        CU(cudaMemcpyAsync(gp, rt.src, rt.bytes, cudaMemcpyHostToDevice, stream));
        w.p = gp;
        int bw = block_width_of(rt.type);
        if (allow_stripe && is_striped_type(rt.type) && (rt.m % 32) == 0 && (rt.n % bw) == 0) {
            stripe_weight_inplace(gp, rt.type, rt.n, rt.m, scratch, scratch_bytes, stream);
            w.striped = true;
        }
        CU(cudaStreamSynchronize(stream));
        return w;
    }

    // Map a tiny/sparse lookup table (d_sel_prev / d_sel_next, 58 MiB total) in zero-copy pinned host RAM!
    // Saves 58 MiB of VRAM while dflash2_selector_score only reads 2.3 KB/step (~0.015 ms)!
    W upload_weight_zerocopy(const RawTensor &rt) {
        W w;
        w.type = rt.type;
        w.n = rt.n;
        w.m = rt.m;
        w.bytes = int(rt.bytes / size_t(rt.m));
        w.total_bytes = rt.bytes;
        void *hp = nullptr;
        CU(cudaHostAlloc(&hp, max(size_t(256), rt.bytes), cudaHostAllocMapped));
        host_allocs.push_back(hp);
        memcpy(hp, rt.src, rt.bytes);
        void *dp = nullptr;
        CU(cudaHostGetDevicePointer(&dp, hp, 0));
        w.p = static_cast<const byte_t *>(dp);
        w.striped = false;
        return w;
    }

    // Legacy standalone uploader (used only by unit-test probes)
    W upload_weight(const RawTensor &rt, bool allow_stripe, byte_t *scratch, size_t scratch_bytes) {
        W w;
        w.type = rt.type;
        w.n = rt.n;
        w.m = rt.m;
        w.bytes = int(rt.bytes / size_t(rt.m));
        w.total_bytes = rt.bytes;
        byte_t *gp = galloc<byte_t>(rt.bytes);
        CU(cudaMemcpyAsync(gp, rt.src, rt.bytes, cudaMemcpyHostToDevice, stream));
        w.p = gp;
        int bw = block_width_of(rt.type);
        if (allow_stripe && is_striped_type(rt.type) && (rt.m % 32) == 0 && (rt.n % bw) == 0) {
            stripe_weight_inplace(gp, rt.type, rt.n, rt.m, scratch, scratch_bytes, stream);
            w.striped = true;
        }
        CU(cudaStreamSynchronize(stream));
        return w;
    }

    // Pre-stripe a spilled matrix into a pinned host buffer using temporary GPU scratch
    W prepare_spilled_weight(const RawTensor &rt, byte_t *host_dst, byte_t *gpu_tmp,
                             byte_t *scratch, size_t scratch_bytes) {
        W w;
        w.type = rt.type;
        w.n = rt.n;
        w.m = rt.m;
        w.bytes = int(rt.bytes / size_t(rt.m));
        w.total_bytes = rt.bytes;
        w.spilled = true;
        w.host_p = host_dst;
        int bw = block_width_of(rt.type);
        if (is_striped_type(rt.type) && (rt.m % 32) == 0 && (rt.n % bw) == 0) {
            CU(cudaMemcpyAsync(gpu_tmp, rt.src, rt.bytes, cudaMemcpyHostToDevice, stream));
            stripe_weight_inplace(gpu_tmp, rt.type, rt.n, rt.m, scratch, scratch_bytes, stream);
            CU(cudaMemcpyAsync(host_dst, gpu_tmp, rt.bytes, cudaMemcpyDeviceToHost, stream));
            CU(cudaStreamSynchronize(stream));
            w.striped = true;
        } else {
            memcpy(host_dst, rt.src, rt.bytes);
        }
        return w;
    }

    void init(int context_len) {
        ctx = context_len;

        int dev = 0, cc_maj = 7;
        CU(cudaGetDevice(&dev));
        CU(cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev));
        has_tc = (cc_maj >= 8) ? 1 : 0;
        // Keep the smaller arena for constrained devices and large GGUFs.
        size_t available=0, total=0, model_bytes=0;
        wizza::hw::query_physical_free_vram(dev,&available,&total);
        if (!total) CU(cudaMemGetInfo(&available,&total));
        for (const auto &tensor: raw_tensors)
            if (tensor.name != "token_embd.weight") model_bytes+=tensor.bytes;
        if (has_tc && available > model_bytes && available-model_bytes > (896ull<<20))
            batch_rows = MAX_BATCH;
        swa_ring = cfg.n_swa + batch_rows;
        draft_ring = cfg.d_swa + batch_rows;
        CU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CU(cudaStreamCreateWithFlags(&aux, cudaStreamNonBlocking));
        CU(cudaStreamCreateWithFlags(&io_stream, cudaStreamNonBlocking));
        CU(cudaEventCreateWithFlags(&ev_main, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&ev_aux, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&ev_io[0], cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&ev_io[1], cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&ev_done, cudaEventBlockingSync | cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&ev_stage, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&ev_commit, cudaEventDisableTiming));
        if (!kv_mode_explicit) {
            char kv_buf[32] = {};
            bool have_kv = false;
#ifdef _WIN32
            have_kv = GetEnvironmentVariableA("WIZZA_MUSE_KV", kv_buf, sizeof(kv_buf)) > 0;
#else
            if (const char *ev = getenv("WIZZA_MUSE_KV")) {
                strncpy(kv_buf, ev, sizeof(kv_buf) - 1);
                have_kv = (kv_buf[0] != '\0');
            }
#endif
            if (have_kv) {
                for (char *cp = kv_buf; *cp; ++cp) {
                    if (*cp >= 'A' && *cp <= 'Z') *cp = char(*cp - 'A' + 'a');
                }
                if (strcmp(kv_buf, "q8_0") == 0 || strcmp(kv_buf, "q8") == 0 || strcmp(kv_buf, "int8") == 0)
                    global_kv_q8 = true;
                else if (strcmp(kv_buf, "f16") == 0 || strcmp(kv_buf, "fp16") == 0)
                    global_kv_q8 = false;
            }
        }

        // Build lookup map of raw tensors
        unordered_map<string, RawTensor> map;
        map.reserve(raw_tensors.size() * 2);
        for (const auto &rt : raw_tensors) map[rt.name] = rt;

        auto need = [&](const string &k) -> const RawTensor & {
            auto it = map.find(k);
            if (it == map.end()) throw runtime_error("Missing tensor: " + k);
            return it->second;
        };

        // Check whether draft tensors were added
        cfg.has_draft = map.count("d.fc.weight") ? 1 : 0;
        for (int i = 0; i < MAX_LAYERS; ++i) tap_index_of_layer[i] = -1;
        if (cfg.has_draft) {
            for (int t = 0; t < cfg.n_taps; ++t) {
                int lid = cfg.taps[t];
                if (lid >= 0 && lid < cfg.n_layer) tap_index_of_layer[lid] = t;
            }
        }

        // 1. CPU-resident token_embd (zero VRAM!)
        {
            const auto &te = need("token_embd.weight");
            tok_embd_cpu.p = te.src;
            tok_embd_cpu.type = te.type;
            tok_embd_cpu.n = te.n;
            tok_embd_cpu.m = te.m;
            tok_embd_cpu.bytes = int(te.bytes / size_t(te.m));
            tok_embd_cpu.total_bytes = te.bytes;
        }

        // 2. Temporary 24 MB GPU striping scratch (freed immediately after init!)
        constexpr size_t SCRATCH_BYTES = 24ULL << 20;
        byte_t *stripe_scratch = nullptr;
        CU(cudaMalloc(&stripe_scratch, SCRATCH_BYTES));
        struct ScopedFree { byte_t *&p; ~ScopedFree() { if (p) cudaFree(p); } } sf_guard{stripe_scratch};

        // 3. Allocate fixed activation & output buffers in ONE single scratch arena!
        h_embd_stage = halloc<byte_t>(size_t(batch_rows) * tok_embd_cpu.bytes);
        h_pos = halloc<int>(2);
        h_commit_pos = halloc<int>(1);
        h_anchor = halloc<int>(1);
        h_best = halloc<int>(MAX_VERIFY);

        auto a256 = [](size_t x) { return (x + 255) & ~size_t(255); };
        const int A_ROWS = batch_rows + PAD_ROWS;
        int n_groups_d = cfg.n_embd / cfg.d_conv_group;
        dyn_stride = max(2048, ((4 * n_groups_d + 255) / 256) * 256);
        size_t split_elems = size_t(32) * cfg.n_head * ATTN_SPLITS_GLOBAL;
        size_t split_out_cnt = max(split_elems * cfg.head_dim, size_t(MAX_VERIFY + PAD_ROWS) * P);
        size_t scr_sz = 0;
        scr_sz += a256(size_t(batch_rows) * tok_embd_cpu.bytes);
        scr_sz += a256(sizeof(int)) * 2;
        scr_sz += a256(size_t(batch_rows) * P * sizeof(float)) * 7; // h, q, k, v, gate, up, o
        scr_sz += a256(size_t(A_ROWS) * P * sizeof(float));        // norm_buf
        scr_sz += a256(size_t(Q_STRIDE) * ACT_T_STRIDE * sizeof(Act));
        scr_sz += a256(split_out_cnt * sizeof(float));
        scr_sz += a256(split_elems * sizeof(float)) * 2;
        scr_sz += a256(size_t(4) * batch_rows * 512 * sizeof(float));
        scr_sz += a256(size_t(MAX_VERIFY) * cfg.n_vocab * sizeof(float));
        scr_sz += a256(size_t(MAX_VERIFY) * 256 * sizeof(float)) + a256(size_t(MAX_VERIFY) * 256 * sizeof(int));
        scr_sz += a256(size_t(MAX_VERIFY) * sizeof(float)) + a256(size_t(MAX_VERIFY) * sizeof(int));
        scr_sz += a256(size_t(MAX_VERIFY) * 256 * sizeof(int));
        scr_sz += a256(size_t(MAX_VERIFY) * sizeof(float)) * 2 + a256(size_t(MAX_VERIFY) * sizeof(int));
        scr_sz += a256(size_t(MAX_VERIFY) * SF_CAP * sizeof(int)) + a256(size_t(MAX_VERIFY) * SF_CAP * sizeof(float));
        // Device pointer tables for global KV pages
        int n_global_layers = 0;
        for (int il = 0; il < cfg.n_layer; ++il) if (!cfg.swa_pattern[il]) n_global_layers++;
        scr_sz += (a256(size_t(KV_MAX_PAGES) * sizeof(half *)) * 4 +
                   a256(size_t(KV_MAX_PAGES) * sizeof(int8_t *)) * 2) * size_t(n_global_layers);
        if (cfg.has_draft) {
            scr_sz += a256(size_t(batch_rows + PAD_ROWS) * TAP_P * sizeof(float));
            scr_sz += a256(size_t(MAX_VERIFY) * dyn_stride * sizeof(float));
            scr_sz += a256(size_t(MAX_DRAFT) * 256 * 16 * sizeof(CandPair));
            scr_sz += a256(size_t(MAX_DRAFT) * 16 * sizeof(int));
            scr_sz += a256(size_t(MAX_DRAFT) * 16 * sizeof(float));
            scr_sz += a256(size_t(MAX_DRAFT) * 16 * 16 * sizeof(float));
            scr_sz += a256(size_t(MAX_DRAFT) * sizeof(float));
            scr_sz += a256(size_t(MAX_DRAFT) * sizeof(int));
            scr_sz += a256(size_t(MAX_DRAFT) * 16 * sizeof(float));
            scr_sz += a256(size_t(MAX_VERIFY) * cfg.d_head_kv * cfg.head_dim * sizeof(half)) * 2;
        }
        arena_scratch.init(*this, scr_sz + 4096);

        d_embd_stage = arena_scratch.alloc<byte_t>(size_t(batch_rows) * tok_embd_cpu.bytes);
        d_pos = arena_scratch.alloc<int>(2, 0, stream);
        d_anchor = arena_scratch.alloc<int>(1, 0, stream);
        h_buf = arena_scratch.alloc<float>(size_t(batch_rows) * P);
        norm_buf = arena_scratch.alloc<float>(size_t(A_ROWS) * P);
        act_q = arena_scratch.alloc<Act>(size_t(Q_STRIDE) * ACT_T_STRIDE, 0, stream);
        q_buf = arena_scratch.alloc<float>(size_t(batch_rows) * P);
        k_buf = arena_scratch.alloc<float>(size_t(batch_rows) * P);
        v_buf = arena_scratch.alloc<float>(size_t(batch_rows) * P);
        gate_buf = arena_scratch.alloc<float>(size_t(batch_rows) * P);
        up_buf = arena_scratch.alloc<float>(size_t(batch_rows) * P);
        o_buf = arena_scratch.alloc<float>(size_t(batch_rows) * P);
        split_out = arena_scratch.alloc<float>(split_out_cnt);
        split_m = arena_scratch.alloc<float>(split_elems);
        split_l = arena_scratch.alloc<float>(split_elems);
        splitk_buf = arena_scratch.alloc<float>(size_t(4) * batch_rows * 512);
        logits_buf = arena_scratch.alloc<float>(size_t(MAX_VERIFY) * cfg.n_vocab);
        part_max = arena_scratch.alloc<float>(size_t(MAX_VERIFY) * 256);
        part_best = arena_scratch.alloc<int>(size_t(MAX_VERIFY) * 256);
        row_max = arena_scratch.alloc<float>(MAX_VERIFY);
        row_best = arena_scratch.alloc<int>(MAX_VERIFY);
        sf_hist = arena_scratch.alloc<int>(size_t(MAX_VERIFY) * 256);
        sf_floor = arena_scratch.alloc<float>(MAX_VERIFY);
        sf_counts = arena_scratch.alloc<int>(MAX_VERIFY);
        sf_sums = arena_scratch.alloc<float>(MAX_VERIFY);
        sf_ids = arena_scratch.alloc<int>(size_t(MAX_VERIFY) * SF_CAP);
        sf_vals = arena_scratch.alloc<float>(size_t(MAX_VERIFY) * SF_CAP);

        // 4. Allocate ONE single SWA KV Arena (39 target SWA rings + 5 draft SWA rings -> zero 2 MiB fragmentation!)
        global_pages_max = (ctx + KV_PAGE_TOK - 1) / KV_PAGE_TOK;
        if (global_pages_max > KV_MAX_PAGES)
            throw runtime_error("Context exceeds 256K paged KV limit: " + to_string(ctx));
        size_t swa_kv_sz = 0;
        size_t t_swa_elems = size_t(swa_ring) * cfg.n_head_kv * cfg.head_dim;
        size_t d_swa_elems = size_t(draft_ring) * cfg.d_head_kv * cfg.head_dim;
        for (int il = 0; il < cfg.n_layer; ++il)
            if (cfg.swa_pattern[il]) swa_kv_sz += a256(t_swa_elems * sizeof(half)) * 2;
        if (cfg.has_draft)
            swa_kv_sz += a256(d_swa_elems * sizeof(half)) * 2 * size_t(cfg.d_layers);
        arena_swa_kv.init(*this, swa_kv_sz + 4096);

        for (int il = 0; il < cfg.n_layer; ++il) {
            if (cfg.swa_pattern[il]) {
                k_cache[il] = arena_swa_kv.alloc<half>(t_swa_elems);
                v_cache[il] = arena_swa_kv.alloc<half>(t_swa_elems);
            } else {
                k_pages_dev[il] = arena_scratch.alloc<half *>(KV_MAX_PAGES, 0, stream);
                v_pages_dev[il] = arena_scratch.alloc<half *>(KV_MAX_PAGES, 0, stream);
                k_q8_pages_dev[il] = arena_scratch.alloc<int8_t *>(KV_MAX_PAGES, 0, stream);
                v_q8_pages_dev[il] = arena_scratch.alloc<int8_t *>(KV_MAX_PAGES, 0, stream);
                k_sc_pages_dev[il] = arena_scratch.alloc<half *>(KV_MAX_PAGES, 0, stream);
                v_sc_pages_dev[il] = arena_scratch.alloc<half *>(KV_MAX_PAGES, 0, stream);
            }
        }
        // Start with 1 initial 4K page (52 MiB, allocated in 1 single slab!) -> grows on-demand to 64K/256K!
        global_pages_alloc = 0;
        ensure_global_pages(KV_PAGE_TOK);

        // 5. Upload DFlash2 draft weights in ONE single Draft Weight Arena (+ zero-copy selector tables!)
        if (cfg.has_draft) {
            tap_buf = arena_scratch.alloc<float>(size_t(batch_rows + PAD_ROWS) * TAP_P);
            d_h_buf = h_buf;
            d_conv_buf = split_out;
            d_embd_out = norm_buf;
            d_dyn_buf = arena_scratch.alloc<float>(size_t(MAX_VERIFY) * dyn_stride);
            d_top16_s1 = arena_scratch.alloc<CandPair>(size_t(MAX_DRAFT) * 256 * 16);
            d_cand_ids = arena_scratch.alloc<int>(size_t(MAX_DRAFT) * 16);
            d_unary = arena_scratch.alloc<float>(size_t(MAX_DRAFT) * 16);
            d_scores = arena_scratch.alloc<float>(size_t(MAX_DRAFT) * 16 * 16);
            d_u_rand = arena_scratch.alloc<float>(size_t(MAX_DRAFT));
            d_proposed = arena_scratch.alloc<int>(size_t(MAX_DRAFT));
            d_q_probs = arena_scratch.alloc<float>(size_t(MAX_DRAFT) * 16);
            h_cand_ids = halloc<int>(MAX_DRAFT * 16);
            h_scores = halloc<float>(MAX_DRAFT * 16 * 16);
            h_u_rand = halloc<float>(MAX_DRAFT);
            h_proposed = halloc<int>(MAX_DRAFT);
            h_q_probs = halloc<float>(MAX_DRAFT * 16);

            dk_noise = arena_scratch.alloc<half>(size_t(MAX_VERIFY) * cfg.d_head_kv * cfg.head_dim);
            dv_noise = arena_scratch.alloc<half>(size_t(MAX_VERIFY) * cfg.d_head_kv * cfg.head_dim);
            for (int il = 0; il < cfg.d_layers; ++il) {
                dk_cache[il] = arena_swa_kv.alloc<half>(d_swa_elems);
                dv_cache[il] = arena_swa_kv.alloc<half>(d_swa_elems);
            }

            // Compute exact Draft Weight Arena byte size (excludes zero-copy selector_predecessor/successor!)
            size_t dw_sz = a256(need("d.enc.output_norm.weight").bytes) +
                           a256(need("d.output_norm.weight").bytes) +
                           a256(need("d.fc.weight").bytes) +
                           a256(need("d.selector_hidden.weight").bytes);
            const char *d_norms[6] = {"attn_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                                      "ffn_norm.weight", "attn_conv_base", "ffn_conv_base"};
            const char *d_mats[9] = {"attn_conv_proj.weight", "ffn_conv_proj.weight",
                                     "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                     "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"};
            for (int il = 0; il < cfg.d_layers; ++il) {
                string p = "d.blk." + to_string(il) + ".";
                for (const char *k : d_norms) dw_sz += a256(need(p + k).bytes);
                for (const char *k : d_mats)  dw_sz += a256(need(p + k).bytes);
            }
            arena_draft_w.init(*this, dw_sz + 4096);

            d_enc_norm = upload_f32_arena(arena_draft_w, need("d.enc.output_norm.weight"));
            d_output_norm = upload_f32_arena(arena_draft_w, need("d.output_norm.weight"));
            d_fc = upload_weight_arena(arena_draft_w, need("d.fc.weight"), true, stripe_scratch, SCRATCH_BYTES);
            d_sel_hidden = upload_weight_arena(arena_draft_w, need("d.selector_hidden.weight"), true, stripe_scratch, SCRATCH_BYTES);
            // Zero-copy pinned host RAM for sparse 202048x256 selector tables (saves 58 MiB VRAM!)
            d_sel_prev = upload_weight_zerocopy(need("d.selector_predecessor.weight"));
            d_sel_next = upload_weight_zerocopy(need("d.selector_successor.weight"));

            for (int il = 0; il < cfg.d_layers; ++il) {
                string p = "d.blk." + to_string(il) + ".";
                auto &dl = dlayers[il];
                dl.attn_norm = upload_f32_arena(arena_draft_w, need(p + "attn_norm.weight"));
                dl.attn_q_norm = upload_f32_arena(arena_draft_w, need(p + "attn_q_norm.weight"));
                dl.attn_k_norm = upload_f32_arena(arena_draft_w, need(p + "attn_k_norm.weight"));
                dl.ffn_norm = upload_f32_arena(arena_draft_w, need(p + "ffn_norm.weight"));
                dl.attn_conv_base = upload_f32_arena(arena_draft_w, need(p + "attn_conv_base"));
                dl.ffn_conv_base = upload_f32_arena(arena_draft_w, need(p + "ffn_conv_base"));
                dl.attn_conv_proj = upload_weight_arena(arena_draft_w, need(p + "attn_conv_proj.weight"), true, stripe_scratch, SCRATCH_BYTES);
                dl.ffn_conv_proj = upload_weight_arena(arena_draft_w, need(p + "ffn_conv_proj.weight"), true, stripe_scratch, SCRATCH_BYTES);
                dl.wq = upload_weight_arena(arena_draft_w, need(p + "attn_q.weight"), true, stripe_scratch, SCRATCH_BYTES);
                dl.wk = upload_weight_arena(arena_draft_w, need(p + "attn_k.weight"), true, stripe_scratch, SCRATCH_BYTES);
                dl.wv = upload_weight_arena(arena_draft_w, need(p + "attn_v.weight"), true, stripe_scratch, SCRATCH_BYTES);
                dl.wo = upload_weight_arena(arena_draft_w, need(p + "attn_output.weight"), true, stripe_scratch, SCRATCH_BYTES);
                dl.ffn_gate = upload_weight_arena(arena_draft_w, need(p + "ffn_gate.weight"), true, stripe_scratch, SCRATCH_BYTES);
                dl.ffn_up = upload_weight_arena(arena_draft_w, need(p + "ffn_up.weight"), true, stripe_scratch, SCRATCH_BYTES);
                dl.ffn_down = upload_weight_arena(arena_draft_w, need(p + "ffn_down.weight"), true, stripe_scratch, SCRATCH_BYTES);
            }
        }

        // 6. Compute exact per-layer sizes + decide resident vs spilled adaptively!
        vector<size_t> layer_bytes(cfg.n_layer, 0);
        vector<size_t> layer_norm_bytes(cfg.n_layer, 0);
        size_t total_layers_bytes = 0, total_norms_bytes = 0;
        max_layer_bytes = 0;
        const char *t_norms[6] = {"attn_norm.weight", "post_attention_norm.weight", "attn_q_norm.weight",
                                  "attn_k_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight"};
        const char *t_mats[8] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight",
                                 "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"};
        for (int il = 0; il < cfg.n_layer; ++il) {
            string p = "blk." + to_string(il) + ".";
            size_t nb = 0, mb = 0;
            for (const char *k : t_norms) nb += a256(need(p + k).bytes);
            for (const char *k : t_mats)  mb += a256(need(p + k).bytes);
            layer_norm_bytes[il] = nb;
            layer_bytes[il] = mb;
            total_norms_bytes += nb;
            total_layers_bytes += mb;
            max_layer_bytes = max(max_layer_bytes, mb);
        }
        size_t out_head_bytes = a256(need("output_norm.weight").bytes) + a256(need("output.weight").bytes);

        int cur_dev = 0;
        cudaGetDevice(&cur_dev);
        size_t free_vram = 0, total_vram = 0;
        wizza::hw::query_physical_free_vram(cur_dev, &free_vram, &total_vram);
        if (total_vram == 0) CU(cudaMemGetInfo(&free_vram, &total_vram));
#ifdef _WIN32
        size_t reserve = 420ULL << 20;
#else
        size_t reserve = 256ULL << 20;
#endif
        int forced_spill = 0;
#ifdef _WIN32
        char env_buf[32] = {};
        if (GetEnvironmentVariableA("WIZZA_MUSE_SPILL_LAYERS", env_buf, sizeof(env_buf)) > 0)
            forced_spill = max(0, atoi(env_buf));
#else
        if (const char *ev = getenv("WIZZA_MUSE_SPILL_LAYERS")) forced_spill = max(0, atoi(ev));
#endif

        size_t avail = (free_vram > reserve + out_head_bytes + total_norms_bytes)
                     ? (free_vram - reserve - out_head_bytes - total_norms_bytes) : 0;
        vector<bool> spill_layer(cfg.n_layer, false);
        size_t resident_sum = total_layers_bytes;
        if (forced_spill > 0 || total_layers_bytes > avail) {
            size_t stage_need = 2 * max_layer_bytes;
            size_t budget = (avail > stage_need) ? (avail - stage_need) : 0;
            int n_spilled = 0;
            for (int pass = 0; pass < 2; ++pass) {
                for (int il = 0; il < cfg.n_layer; ++il) {
                    if (spill_layer[il]) continue;
                    if (pass == 0 && !cfg.swa_pattern[il]) continue;
                    if (resident_sum <= budget && n_spilled >= forced_spill) break;
                    spill_layer[il] = true;
                    resident_sum -= layer_bytes[il];
                    n_spilled++;
                }
            }
        }

        // 7. Allocate ONE single Target Weight Arena (output_w + all norms + all resident layers!)
        arena_target_w.init(*this, out_head_bytes + total_norms_bytes + resident_sum + 4096);
        output_norm = upload_f32_arena(arena_target_w, need("output_norm.weight"));
        output_w = upload_weight_arena(arena_target_w, need("output.weight"), true, stripe_scratch, SCRATCH_BYTES);

        byte_t *tmp_gpu_mat = nullptr;
        bool any_spill = false;
        for (int il = 0; il < cfg.n_layer; ++il) if (spill_layer[il]) any_spill = true;
        if (any_spill) {
            spill_stage[0] = galloc<byte_t>(max_layer_bytes);
            spill_stage[1] = galloc<byte_t>(max_layer_bytes);
            tmp_gpu_mat = spill_stage[0];
        }

        resident_layers = 0;
        spilled_layers = 0;
        for (int il = 0; il < cfg.n_layer; ++il) {
            string p = "blk." + to_string(il) + ".";
            auto &L = layers[il];
            L.attn_norm = upload_f32_arena(arena_target_w, need(p + "attn_norm.weight"));
            L.post_attn_norm = upload_f32_arena(arena_target_w, need(p + "post_attention_norm.weight"));
            L.attn_q_norm = upload_f32_arena(arena_target_w, need(p + "attn_q_norm.weight"));
            L.attn_k_norm = upload_f32_arena(arena_target_w, need(p + "attn_k_norm.weight"));
            L.ffn_norm = upload_f32_arena(arena_target_w, need(p + "ffn_norm.weight"));
            L.post_ffn_norm = upload_f32_arena(arena_target_w, need(p + "post_ffw_norm.weight"));
            L.spilled = spill_layer[il];

            if (!L.spilled) {
                L.wq = upload_weight_arena(arena_target_w, need(p + "attn_q.weight"), true, stripe_scratch, SCRATCH_BYTES);
                L.wk = upload_weight_arena(arena_target_w, need(p + "attn_k.weight"), true, stripe_scratch, SCRATCH_BYTES);
                L.wv = upload_weight_arena(arena_target_w, need(p + "attn_v.weight"), true, stripe_scratch, SCRATCH_BYTES);
                L.wgate = upload_weight_arena(arena_target_w, need(p + "attn_gate.weight"), true, stripe_scratch, SCRATCH_BYTES);
                L.wo = upload_weight_arena(arena_target_w, need(p + "attn_output.weight"), true, stripe_scratch, SCRATCH_BYTES);
                L.ffn_gate = upload_weight_arena(arena_target_w, need(p + "ffn_gate.weight"), true, stripe_scratch, SCRATCH_BYTES);
                L.ffn_up = upload_weight_arena(arena_target_w, need(p + "ffn_up.weight"), true, stripe_scratch, SCRATCH_BYTES);
                L.ffn_down = upload_weight_arena(arena_target_w, need(p + "ffn_down.weight"), true, stripe_scratch, SCRATCH_BYTES);
                resident_layers++;
            } else {
                L.spill_bytes = layer_bytes[il];
                L.spill_host = halloc<byte_t>(L.spill_bytes);
                size_t cur = 0;
                auto add_sp = [&](W &dst, size_t &off, const string &name) {
                    const auto &rt = need(p + name);
                    off = cur;
                    dst = prepare_spilled_weight(rt, L.spill_host + cur, tmp_gpu_mat, stripe_scratch, SCRATCH_BYTES);
                    cur += a256(rt.bytes);
                };
                add_sp(L.wq, L.off_wq, "attn_q.weight");
                add_sp(L.wk, L.off_wk, "attn_k.weight");
                add_sp(L.wv, L.off_wv, "attn_v.weight");
                add_sp(L.wgate, L.off_wgate, "attn_gate.weight");
                add_sp(L.wo, L.off_wo, "attn_output.weight");
                add_sp(L.ffn_gate, L.off_fg, "ffn_gate.weight");
                add_sp(L.ffn_up, L.off_fu, "ffn_up.weight");
                add_sp(L.ffn_down, L.off_fd, "ffn_down.weight");
                spilled_layers++;
            }
        }

        raw_tensors.clear();
        raw_tensors.shrink_to_fit();
        tune_tiles();
        tune_head();
        tune_attention();
        initialized = true;
    }

    // Grow elastic 4K-token Global KV pages on demand (1 single slab per grow, zero fragmentation!)
    void ensure_global_pages(int needed_tokens) {
        int need_pages = (needed_tokens + KV_PAGE_TOK - 1) / KV_PAGE_TOK;
        if (need_pages <= global_pages_alloc) return;
        if (need_pages > global_pages_max)
            throw runtime_error("Requested tokens exceed context limit");
        int n_gl = 0;
        for (int il = 0; il < cfg.n_layer; ++il) if (!cfg.swa_pattern[il]) n_gl++;
        size_t page_elems = size_t(KV_PAGE_TOK) * cfg.n_head_kv * cfg.head_dim;
        int add_pages = need_pages - global_pages_alloc;
        if (global_kv_q8) {
            auto a256 = [](size_t x) { return (x + 255) & ~size_t(255); };
            size_t sc_elems = page_elems / 32;
            size_t q_bytes = a256(page_elems * sizeof(int8_t));
            size_t s_bytes = a256(sc_elems * sizeof(half));
            byte_t *slab = galloc<byte_t>(size_t(add_pages) * size_t(n_gl) * 2 * (q_bytes + s_bytes));
            size_t off = 0;
            for (int pg = global_pages_alloc; pg < need_pages; ++pg) {
                for (int il = 0; il < cfg.n_layer; ++il) {
                    if (cfg.swa_pattern[il]) continue;
                    k_q8_pages_host[il][pg] = reinterpret_cast<int8_t *>(slab + off); off += q_bytes;
                    k_sc_pages_host[il][pg] = reinterpret_cast<half *>(slab + off); off += s_bytes;
                    v_q8_pages_host[il][pg] = reinterpret_cast<int8_t *>(slab + off); off += q_bytes;
                    v_sc_pages_host[il][pg] = reinterpret_cast<half *>(slab + off); off += s_bytes;
                }
            }
            for (int il = 0; il < cfg.n_layer; ++il) {
                if (cfg.swa_pattern[il]) continue;
                CU(cudaMemcpyAsync(k_q8_pages_dev[il] + global_pages_alloc,
                                   k_q8_pages_host[il] + global_pages_alloc,
                                   size_t(add_pages) * sizeof(int8_t *), cudaMemcpyHostToDevice, stream));
                CU(cudaMemcpyAsync(v_q8_pages_dev[il] + global_pages_alloc,
                                   v_q8_pages_host[il] + global_pages_alloc,
                                   size_t(add_pages) * sizeof(int8_t *), cudaMemcpyHostToDevice, stream));
                CU(cudaMemcpyAsync(k_sc_pages_dev[il] + global_pages_alloc,
                                   k_sc_pages_host[il] + global_pages_alloc,
                                   size_t(add_pages) * sizeof(half *), cudaMemcpyHostToDevice, stream));
                CU(cudaMemcpyAsync(v_sc_pages_dev[il] + global_pages_alloc,
                                   v_sc_pages_host[il] + global_pages_alloc,
                                   size_t(add_pages) * sizeof(half *), cudaMemcpyHostToDevice, stream));
            }
        } else {
            half *slab = galloc<half>(size_t(add_pages) * size_t(n_gl) * 2 * page_elems);
            size_t off = 0;
            for (int pg = global_pages_alloc; pg < need_pages; ++pg) {
                for (int il = 0; il < cfg.n_layer; ++il) {
                    if (cfg.swa_pattern[il]) continue;
                    k_pages_host[il][pg] = slab + off; off += page_elems;
                    v_pages_host[il][pg] = slab + off; off += page_elems;
                }
            }
            for (int il = 0; il < cfg.n_layer; ++il) {
                if (cfg.swa_pattern[il]) continue;
                CU(cudaMemcpyAsync(k_pages_dev[il] + global_pages_alloc,
                                   k_pages_host[il] + global_pages_alloc,
                                   size_t(add_pages) * sizeof(half *),
                                   cudaMemcpyHostToDevice, stream));
                CU(cudaMemcpyAsync(v_pages_dev[il] + global_pages_alloc,
                                   v_pages_host[il] + global_pages_alloc,
                                   size_t(add_pages) * sizeof(half *),
                                   cudaMemcpyHostToDevice, stream));
            }
        }
        CU(cudaStreamSynchronize(stream));
        global_pages_alloc = need_pages;
    }

    // Bind a layer's weights (either resident GPU pointers or active staging slot)
    void bind_layer_ptrs(const LayerWeights &L, int stage_idx,
                         W &wq, W &wk, W &wv, W &wgate, W &wo, W &fg, W &fu, W &fd) const {
        wq = L.wq; wk = L.wk; wv = L.wv; wgate = L.wgate;
        wo = L.wo; fg = L.ffn_gate; fu = L.ffn_up; fd = L.ffn_down;
        if (L.spilled) {
            const byte_t *base = spill_stage[stage_idx];
            wq.p = base + L.off_wq; wk.p = base + L.off_wk;
            wv.p = base + L.off_wv; wgate.p = base + L.off_wgate;
            wo.p = base + L.off_wo; fg.p = base + L.off_fg;
            fu.p = base + L.off_fu; fd.p = base + L.off_fd;
        }
    }

    // Record target forward pass for `rows` tokens into `stream` (capturable as a CUDA Graph when spilled_layers==0!)
    void emit_target_forward(int rows, bool compute_logits) {
        const float kq_scale = 1.f / sqrtf(float(cfg.head_dim));

        // 1. Decode token embeddings + unit RMSNorm (eps=1e-5)
        embed_decode_norm<<<rows, 256, 0, stream>>>(
            d_embd_stage, tok_embd_cpu.type, cfg.n_embd, tok_embd_cpu.bytes,
            h_buf, 1, cfg.rms_eps);

        // Layer 0 pre-attn norm + quant (layers 1..51 are fused into the end of layer il-1!)
        bool need_fp0 = is_fp_type(layers[0].wq.type) || is_fp_type(layers[0].wk.type) ||
                        is_fp_type(layers[0].wv.type) || is_fp_type(layers[0].wgate.type) ||
                        (!layers[0].wq.striped && !is_fp_type(layers[0].wq.type) && (layers[0].wq.n & 31));
        rms_norm_quant<<<rows, 256, 0, stream>>>(
            h_buf, layers[0].attn_norm, norm_buf, act_q, cfg.n_embd, cfg.rms_eps, int(need_fp0));

        // Optional tap at layer 0 (if ever configured)
        if (cfg.has_draft && tap_index_of_layer[0] >= 0) {
            int ts = tap_index_of_layer[0];
            for (int t = 0; t < rows; ++t) {
                CU(cudaMemcpyAsync(
                    tap_buf + size_t(t) * cfg.n_taps * cfg.n_embd + size_t(ts) * cfg.n_embd,
                    h_buf + size_t(t) * P, cfg.n_embd * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream));
            }
        }

        // Race-free double-buffered prefetch of spilled layers using monotonic slot = k & 1!
        int spilled_ids[MAX_LAYERS];
        int n_spilled_list = 0;
        if (spilled_layers > 0) {
            for (int l = 0; l < cfg.n_layer; ++l) {
                if (layers[l].spilled) spilled_ids[n_spilled_list++] = l;
            }
            // Wait for any previous forward pass on `stream` to finish reading staging slots before overwriting!
            CU(cudaEventRecord(ev_main, stream));
            CU(cudaStreamWaitEvent(io_stream, ev_main, 0));
            for (int k = 0; k < min(2, n_spilled_list); ++k) {
                int l = spilled_ids[k];
                CU(cudaMemcpyAsync(spill_stage[k], layers[l].spill_host, layers[l].spill_bytes,
                                   cudaMemcpyHostToDevice, io_stream));
                CU(cudaEventRecord(ev_io[k], io_stream));
            }
        }

        int spill_cursor = 0;
        for (int il = 0; il < cfg.n_layer; ++il) {
            const auto &L = layers[il];
            int stg = 0;
            if (L.spilled) {
                stg = spill_cursor & 1;
                CU(cudaStreamWaitEvent(stream, ev_io[stg], 0));
            }

            W wq, wk, wv, wgate, wo, fg, fu, fd;
            bind_layer_ptrs(L, stg, wq, wk, wv, wgate, wo, fg, fu, fd);

            // Fused triple (wq, wgate, wk) on main stream || Deterministic Split-K wv completely hidden on aux!
            dispatch_qkvg(wq, wgate, wk, wv, norm_buf, act_q, q_buf, gate_buf, k_buf, v_buf,
                          P, rows, 0, stream, aux, ev_main, ev_aux, has_tc != 0, splitk_buf);

            // Fused QK-norm + conditional RoPE_NORM (SWA only; Global = NoPE!) + KV store
            int is_swa = cfg.swa_pattern[il];
            int use_q8 = (!is_swa && global_kv_q8) ? 1 : 0;
            qk_norm_rope_store_target<<<dim3(cfg.n_head + cfg.n_head_kv, rows), 32, 0, stream>>>(
                q_buf, k_buf, v_buf, L.attn_q_norm, L.attn_k_norm,
                k_cache[il], v_cache[il], k_pages_dev[il], v_pages_dev[il],
                k_q8_pages_dev[il], v_q8_pages_dev[il], k_sc_pages_dev[il], v_sc_pages_dev[il],
                d_pos, cfg.n_head, cfg.n_head_kv,
                is_swa, is_swa ? swa_ring : 0, use_q8, cfg.freq_base, cfg.rms_eps);

            // Cooperative Flash Prefill (8Q x 32K, fused gate+quant) for wide batches & SWA verify;
            // Split-K Flash-Decoding for decode and long-context global verify!
            bool wo_fp = is_fp_type(wo.type);
            if(tc_prefill && rows==64 && !compute_logits) {
                muse_tc_prefill<<<dim3((rows+3)/4,cfg.n_head_kv),128,0,stream>>>(
                    q_buf,gate_buf,k_cache[il],v_cache[il],k_pages_dev[il],v_pages_dev[il],
                    k_q8_pages_dev[il],v_q8_pages_dev[il],k_sc_pages_dev[il],v_sc_pages_dev[il],
                    norm_buf,act_q,d_pos,rows,is_swa?cfg.n_swa:0,is_swa?swa_ring:0,
                    use_q8,kq_scale,int(wo_fp));
            } else if (rows >= 32 || (is_swa && rows >= 8 && !tree_pending)) {
                // The sliding window and global Q8 workload have different reuse.
                int qt=attn_tile[rows>=32];
                switch(qt){
                case 1: gqa16_flash_prefill<1><<<dim3(rows,cfg.n_head_kv*4,cfg.n_head_kv),32,0,stream>>>(
                    q_buf, gate_buf, k_cache[il], v_cache[il], k_pages_dev[il], v_pages_dev[il],
                    k_q8_pages_dev[il], v_q8_pages_dev[il], k_sc_pages_dev[il], v_sc_pages_dev[il],
                    norm_buf, act_q, d_pos, rows, is_swa ? cfg.n_swa : 0, is_swa ? swa_ring : 0,
                    use_q8, kq_scale, int(wo_fp)); break;
                case 2: gqa16_flash_prefill<2><<<dim3((rows+1)/2,cfg.n_head_kv*4,cfg.n_head_kv),64,0,stream>>>(
                    q_buf, gate_buf, k_cache[il], v_cache[il], k_pages_dev[il], v_pages_dev[il],
                    k_q8_pages_dev[il], v_q8_pages_dev[il], k_sc_pages_dev[il], v_sc_pages_dev[il],
                    norm_buf, act_q, d_pos, rows, is_swa ? cfg.n_swa : 0, is_swa ? swa_ring : 0,
                    use_q8, kq_scale, int(wo_fp)); break;
                case 4: gqa16_flash_prefill<4><<<dim3((rows+3)/4,cfg.n_head_kv*4,cfg.n_head_kv),128,0,stream>>>(
                    q_buf, gate_buf, k_cache[il], v_cache[il], k_pages_dev[il], v_pages_dev[il],
                    k_q8_pages_dev[il], v_q8_pages_dev[il], k_sc_pages_dev[il], v_sc_pages_dev[il],
                    norm_buf, act_q, d_pos, rows, is_swa ? cfg.n_swa : 0, is_swa ? swa_ring : 0,
                    use_q8, kq_scale, int(wo_fp)); break;
                case 8: gqa16_flash_prefill<8><<<dim3((rows+7)/8,cfg.n_head_kv*4,cfg.n_head_kv),256,0,stream>>>(
                    q_buf, gate_buf, k_cache[il], v_cache[il], k_pages_dev[il], v_pages_dev[il],
                    k_q8_pages_dev[il], v_q8_pages_dev[il], k_sc_pages_dev[il], v_sc_pages_dev[il],
                    norm_buf, act_q, d_pos, rows, is_swa ? cfg.n_swa : 0, is_swa ? swa_ring : 0,
                    use_q8, kq_scale, int(wo_fp)); break;
                }
            } else {
                int n_splits = is_swa ? ATTN_SPLITS_SWA : ATTN_SPLITS_GLOBAL;
                gqa16_flash_split<<<dim3(n_splits, cfg.n_head_kv, rows), 256, 0, stream>>>(
                    q_buf, k_cache[il], v_cache[il], k_pages_dev[il], v_pages_dev[il],
                    k_q8_pages_dev[il], v_q8_pages_dev[il], k_sc_pages_dev[il], v_sc_pages_dev[il],
                    split_out, split_m, split_l,
                    d_pos, n_splits, is_swa ? cfg.n_swa : 0, is_swa ? swa_ring : 0, use_q8, kq_scale);
                gqa16_reduce_gate_quant<<<dim3(cfg.n_head, rows), 128, 0, stream>>>(
                    split_out, split_m, split_l, gate_buf, norm_buf, act_q, n_splits, int(wo_fp));
            }

            // Output projection wo
            dispatch_mm(wo, norm_buf, act_q, o_buf, P, rows, 0, stream, P, has_tc != 0);

            // Fused post_attn_norm(1e-8) + residual + ffn_norm(1e-5) + quant
            bool ffn_fp = is_fp_type(fg.type) || is_fp_type(fu.type);
            fused_post_res_pre_quant<<<rows, 256, 0, stream>>>(
                h_buf, o_buf, L.post_attn_norm, L.ffn_norm, norm_buf, act_q,
                nullptr, -1, 0, cfg.n_embd, cfg.post_eps, cfg.rms_eps, int(ffn_fp));

            // Fused dual (ffn_gate, ffn_up) in ONE grid launch (zero fork/join stream barriers!)
            if(gate_mma[rows] && muse_gate_shape(fg,fu))
                muse_gate_launch(fg,fu,act_q,gate_buf,up_buf,rows,stream);
            else dispatch_dual_mm(fg, fu, norm_buf, act_q, gate_buf, up_buf, P, rows, 0,
                             stream, aux, ev_main, ev_aux, P, has_tc != 0);

            // Fused SwiGLU + quant
            bool fd_fp = is_fp_type(fd.type);
            fused_swiglu_quant<<<dim3((cfg.n_ff + 255) / 256, 1, rows), 256, 0, stream>>>(
                gate_buf, up_buf, norm_buf, act_q, cfg.n_ff, int(fd_fp));

            // ffn_down
            dispatch_mm(fd, norm_buf, act_q, o_buf, P, rows, 0, stream, P, has_tc != 0);

            // Once ffn_down finishes reading spill_stage[stg], immediately prefetch spilled_ids[spill_cursor + 2] into it!
            if (L.spilled) {
                if (spill_cursor + 2 < n_spilled_list) {
                    int upcoming = spilled_ids[spill_cursor + 2];
                    CU(cudaEventRecord(ev_main, stream));
                    CU(cudaStreamWaitEvent(io_stream, ev_main, 0));
                    CU(cudaMemcpyAsync(spill_stage[stg], layers[upcoming].spill_host,
                                       layers[upcoming].spill_bytes, cudaMemcpyHostToDevice, io_stream));
                    CU(cudaEventRecord(ev_io[stg], io_stream));
                }
                spill_cursor++;
            }

            // Fused post_ffn_norm(1e-8) + residual + optional tap copy + next pre_norm(1e-5) + quant!
            const float *next_w = nullptr;
            bool next_fp = false;
            int tap_slot = -1;
            if (il + 1 < cfg.n_layer) {
                next_w = layers[il + 1].attn_norm;
                next_fp = is_fp_type(layers[il + 1].wq.type) || is_fp_type(layers[il + 1].wk.type) ||
                          is_fp_type(layers[il + 1].wv.type) || is_fp_type(layers[il + 1].wgate.type);
                if (cfg.has_draft) tap_slot = tap_index_of_layer[il + 1];
            } else if (compute_logits) {
                next_w = output_norm;
                next_fp = is_fp_type(output_w.type);
            }
            fused_post_res_pre_quant<<<rows, 256, 0, stream>>>(
                h_buf, o_buf, L.post_ffn_norm, next_w, norm_buf, act_q,
                cfg.has_draft ? tap_buf : nullptr, tap_slot, cfg.n_taps,
                cfg.n_embd, cfg.post_eps, cfg.rms_eps, int(next_fp));
        }

        if (compute_logits) {
            emit_head(rows, fused_head[rows]);
        }
    }

    // Record DFlash2 target-feature KV injection for `n` rows sitting in `tap_buf`
    void emit_draft_commit(int n) {
        // 1. Quantize tap_buf [n, 33280] -> act_q (pitch of tap_buf is TAP_P == 33280!)
        int fc_in = cfg.n_taps * cfg.n_embd;
        if (!is_fp_type(d_fc.type)) {
            quant_rows<<<dim3((fc_in + 255) / 256, 1, n), 256, 0, stream>>>(tap_buf, act_q, fc_in, TAP_P);
        }
        // 2. fc: [33280 -> 6656]
        dispatch_mm(d_fc, tap_buf, act_q, o_buf, P, n, 0, stream, TAP_P, has_tc != 0);
        // 3. enc.output_norm + quant
        bool kv_fp = false;
        for (int il = 0; il < cfg.d_layers; ++il)
            kv_fp = kv_fp || is_fp_type(dlayers[il].wk.type) || is_fp_type(dlayers[il].wv.type);
        rms_norm_quant<<<n, 256, 0, stream>>>(o_buf, d_enc_norm, norm_buf, act_q, cfg.n_embd, cfg.rms_eps, int(kv_fp));

        // 4. For each draft layer, project K & V concurrently -> k_norm + RoPE_NEOX -> store in draft SWA ring
        for (int il = 0; il < cfg.d_layers; ++il) {
            const auto &dl = dlayers[il];
            CU(cudaEventRecord(ev_main, stream));
            CU(cudaStreamWaitEvent(aux, ev_main, 0));

            dispatch_mm(dl.wk, norm_buf, act_q, k_buf, P, n, 0, stream, P, has_tc != 0);
            dispatch_mm(dl.wv, norm_buf, act_q, v_buf, P, n, 0, aux, P, has_tc != 0);
            CU(cudaEventRecord(ev_aux, aux));
            CU(cudaStreamWaitEvent(stream, ev_aux, 0));

            draft_inject_kv_neox<<<dim3(cfg.d_head_kv, n), 32, 0, stream>>>(
                k_buf, v_buf, dl.attn_k_norm, dk_cache[il], dv_cache[il],
                d_pos, cfg.d_head_kv, draft_ring, cfg.freq_base, cfg.rms_eps);
        }
    }

    // Record DFlash2 noise-block forward + Top-16 + Pairwise Selector for B = n_draft + 1 tokens
    void emit_draft_propose(int B) {
        const int n_draft = B - 1;
        const int n_groups = cfg.n_embd / cfg.d_conv_group;
        const float kq_scale = 1.f / sqrtf(float(cfg.head_dim));

        // 1. Raw target token embeddings (NO embd_norm in DFlash2!)
        embed_decode_norm<<<B, 256, 0, stream>>>(
            d_embd_stage, tok_embd_cpu.type, cfg.n_embd, tok_embd_cpu.bytes,
            d_h_buf, 0, cfg.rms_eps);

        // Layer 0 attn_norm + quant
        rms_norm_quant<<<B, 256, 0, stream>>>(
            d_h_buf, dlayers[0].attn_norm, norm_buf, act_q, cfg.n_embd, cfg.rms_eps, 1);

        for (int il = 0; il < cfg.d_layers; ++il) {
            const auto &dl = dlayers[il];

            // Pre-attn dynamic conv: attn_dyn = attn_conv_proj @ noise_norm
            dispatch_mm(dl.attn_conv_proj, norm_buf, act_q, d_dyn_buf, dyn_stride, B, 0, stream);
            bool qkv_fp = is_fp_type(dl.wq.type) || is_fp_type(dl.wk.type) || is_fp_type(dl.wv.type);
            dflash2_conv_in_quant<<<dim3((cfg.n_embd + 255) / 256, 1, B), 256, 0, stream>>>(
                norm_buf, d_dyn_buf, dl.attn_conv_base, d_conv_buf, act_q,
                cfg.n_embd, n_groups, dyn_stride, int(qkv_fp));

            // Concurrent Q on main, K+V on aux
            CU(cudaEventRecord(ev_main, stream));
            CU(cudaStreamWaitEvent(aux, ev_main, 0));

            dispatch_mm(dl.wq, d_conv_buf, act_q, q_buf, P, B, 0, stream);
            dispatch_mm(dl.wk, d_conv_buf, act_q, k_buf, P, B, 0, aux);
            dispatch_mm(dl.wv, d_conv_buf, act_q, v_buf, P, B, 0, aux);
            CU(cudaEventRecord(ev_aux, aux));
            CU(cudaStreamWaitEvent(stream, ev_aux, 0));

            // QK-norm + RoPE_NEOX -> store noise K/V in scratch
            draft_qk_norm_rope_neox<<<dim3(cfg.d_head + cfg.d_head_kv, B), 32, 0, stream>>>(
                q_buf, k_buf, v_buf, dl.attn_q_norm, dl.attn_k_norm,
                dk_noise, dv_noise, d_pos, cfg.d_head, cfg.d_head_kv, cfg.freq_base, cfg.rms_eps);

            // Non-causal SWA GQA 4:1 attention + direct quant for wo
            bool wo_fp = is_fp_type(dl.wo.type);
            draft_noncausal_swa_attn_quant<<<dim3(cfg.d_head_kv, B), 128, 0, stream>>>(
                q_buf, dk_cache[il], dv_cache[il], dk_noise, dv_noise,
                d_conv_buf, act_q, d_pos, B, cfg.d_head_kv, cfg.d_swa, draft_ring, kq_scale, int(wo_fp));

            // wo projection
            dispatch_mm(dl.wo, d_conv_buf, act_q, o_buf, P, B, 0, stream);

            // Fused post-attn conv (side=1) + residual + ffn_norm + quant
            dflash2_conv_out_res_norm_quant<<<B, 256, 0, stream>>>(
                d_h_buf, o_buf, d_dyn_buf, dl.attn_conv_base, dl.ffn_norm,
                norm_buf, act_q, cfg.n_embd, n_groups, dyn_stride, cfg.rms_eps, 1);

            // Pre-FFN dynamic conv
            dispatch_mm(dl.ffn_conv_proj, norm_buf, act_q, d_dyn_buf, dyn_stride, B, 0, stream);
            bool ffn_fp = is_fp_type(dl.ffn_gate.type) || is_fp_type(dl.ffn_up.type);
            dflash2_conv_in_quant<<<dim3((cfg.n_embd + 255) / 256, 1, B), 256, 0, stream>>>(
                norm_buf, d_dyn_buf, dl.ffn_conv_base, d_conv_buf, act_q,
                cfg.n_embd, n_groups, dyn_stride, int(ffn_fp));

            // Fused dual (ffn_gate, ffn_up) in ONE grid launch!
            dispatch_dual_mm(dl.ffn_gate, dl.ffn_up, d_conv_buf, act_q, gate_buf, up_buf, P, B, 0,
                             stream, aux, ev_main, ev_aux);

            // Fused SwiGLU + quant
            bool fd_fp = is_fp_type(dl.ffn_down.type);
            fused_swiglu_quant<<<dim3((cfg.n_ff + 255) / 256, 1, B), 256, 0, stream>>>(
                gate_buf, up_buf, d_conv_buf, act_q, cfg.n_ff, int(fd_fp));

            // ffn_down
            dispatch_mm(dl.ffn_down, d_conv_buf, act_q, o_buf, P, B, 0, stream);

            // Fused post-FFN conv (side=1) + residual + next layer attn_norm (or final output_norm!)
            const float *next_w = (il + 1 < cfg.d_layers) ? dlayers[il + 1].attn_norm : d_output_norm;
            float *out_norm_fp = (il + 1 < cfg.d_layers) ? norm_buf : d_embd_out;
            dflash2_conv_out_res_norm_quant<<<B, 256, 0, stream>>>(
                d_h_buf, o_buf, d_dyn_buf, dl.ffn_conv_base, next_w,
                out_norm_fp, act_q, cfg.n_embd, n_groups, dyn_stride, cfg.rms_eps, 1);
        }

        // Shared Target LM Head ONLY on rows 1..B-1 (z_off = 1, count = n_draft -> skips anchor row 0!)
        // Writes to logits_buf[0 .. n_draft-1] (so pass logits_buf - cfg.n_vocab so z_off=1 writes at offset 0!)
        // Safer: shift pointers a + Q_STRIDE, d_embd_out + P, and pass z_off = 0!
        CU(cudaEventRecord(ev_main, stream));
        CU(cudaStreamWaitEvent(aux, ev_main, 0));

        // Run shared target lm_head on main stream AND tiny selector_hidden on aux stream simultaneously!
        // With transposed Act[group][token], act_q + 1 skips anchor row 0 across ALL groups!
        W head = output_w;
        if (shortlist) { head.m=short_rows; head.tile_ids=draft_tiles; }
        dispatch_mm(head, d_embd_out + P, act_q + 1, logits_buf, head.m, n_draft, 0, stream);
        dispatch_mm(d_sel_hidden, d_embd_out + P, act_q + 1, gate_buf, P, n_draft, 0, aux);

        // Exact 2-stage GPU Top-16 on draft logits (NO logit_scale or softcap on Muse DFlash2!)
        top16_stage1<<<dim3(256, n_draft), 256, 0, stream>>>(logits_buf, d_top16_s1, head.m);
        top16_stage2<<<dim3(1, n_draft), 256, 0, stream>>>(d_top16_s1, d_cand_ids, d_unary, 256);
        if (shortlist) remap_draft_top16<<<1,16*n_draft,0,stream>>>(d_cand_ids,draft_tiles);

        CU(cudaEventRecord(ev_aux, aux));
        CU(cudaStreamWaitEvent(stream, ev_aux, 0));

        // up_buf is dead after the last draft FFN, before target verification.
        static_assert(MAX_BATCH * P >= 15 * 16 * 256, "selector workspace");
        gather_selector_next<<<n_draft*16,256,0,stream>>>(d_sel_next,d_cand_ids,up_buf);
        dflash2_selector_score<<<dim3(n_draft, 16), 256, 0, stream>>>(
            d_sel_prev, up_buf, gate_buf, d_cand_ids, d_unary, d_anchor, d_scores, n_draft);
    }

    void stage_tokens_and_pos(const int *toks, int n, int cur_pos, const int *anchor = nullptr) {
        // Ensure any prior H2D copy from h_embd_stage / h_pos has finished before overwriting host buffers!
        CU(cudaEventSynchronize(ev_stage));
        size_t rb = tok_embd_cpu.bytes;
        for (int i = 0; i < n; ++i) {
            int tid = toks[i];
            if (tid < 0 || tid >= cfg.n_vocab)
                throw runtime_error("Token ID out of range: " + to_string(tid));
            memcpy(h_embd_stage + size_t(i) * rb, tok_embd_cpu.p + size_t(tid) * rb, rb);
        }
        *h_pos = cur_pos;
        h_pos[1] = int(tree_arm);
        CU(cudaMemcpyAsync(d_embd_stage, h_embd_stage, size_t(n) * rb, cudaMemcpyHostToDevice, stream));
        CU(cudaMemcpyAsync(d_pos, h_pos, 2*sizeof(int), cudaMemcpyHostToDevice, stream));
        if (anchor) {
            *h_anchor = *anchor;
            CU(cudaMemcpyAsync(d_anchor, h_anchor, sizeof(int), cudaMemcpyHostToDevice, stream));
        }
        CU(cudaEventRecord(ev_stage, stream));
    }

    void stage_tokens(const int *toks, int n) {
        stage_tokens_and_pos(toks, n, pos, nullptr);
    }

    template <typename Fn>
    void launch_or_capture(GraphSlot &slot, bool allow_graph, Fn &&emit_fn) {
        if (!allow_graph || spilled_layers > 0) {
            emit_fn();
            return;
        }
        if (!slot.exec) {
            CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            emit_fn();
            CU(cudaStreamEndCapture(stream, &slot.graph));
            CU(cudaGraphInstantiate(&slot.exec, slot.graph, nullptr, nullptr, 0));
        }
        CU(cudaGraphLaunch(slot.exec, stream));
    }

    void reset() {
        tree_arm = defer_best = tree_pending = false;
        tree_pick = -1;
        pos = 0;
        draft_pos = 0;
        for (auto &s : snaps) s.valid = false;
    }

    int snapshot(int slot) {
        if (slot < 0 || slot >= MAX_SNAPS || pos <= 0)
            throw runtime_error("Invalid Muse prefix snapshot request");
        sync_stream();
        PrefixSnap &s = snaps[slot];
        int n_swa_l = 0;
        for (int il = 0; il < cfg.n_layer; ++il) if (cfg.swa_pattern[il]) ++n_swa_l;
        size_t rows = size_t(min(pos, swa_ring));
        size_t elems = rows * size_t(cfg.n_head_kv) * size_t(cfg.head_dim);
        s.swa_kv.resize(size_t(n_swa_l) * 2 * elems);
        size_t off = 0;
        for (int il = 0; il < cfg.n_layer; ++il) {
            if (!cfg.swa_pattern[il]) continue;
            CU(cudaMemcpy(s.swa_kv.data() + off, k_cache[il], elems * sizeof(half), cudaMemcpyDeviceToHost));
            off += elems;
            CU(cudaMemcpy(s.swa_kv.data() + off, v_cache[il], elems * sizeof(half), cudaMemcpyDeviceToHost));
            off += elems;
        }
        if (cfg.has_draft && draft_pos > 0) {
            size_t drows = size_t(min(draft_pos, draft_ring));
            size_t delems = drows * size_t(cfg.d_head_kv) * size_t(cfg.head_dim);
            s.draft_kv.resize(size_t(cfg.d_layers) * 2 * delems);
            size_t doff = 0;
            for (int il = 0; il < cfg.d_layers; ++il) {
                CU(cudaMemcpy(s.draft_kv.data() + doff, dk_cache[il], delems * sizeof(half), cudaMemcpyDeviceToHost));
                doff += delems;
                CU(cudaMemcpy(s.draft_kv.data() + doff, dv_cache[il], delems * sizeof(half), cudaMemcpyDeviceToHost));
                doff += delems;
            }
        } else {
            s.draft_kv.clear();
        }
        s.pos = pos;
        s.draft_pos = draft_pos;
        s.valid = true;
        return pos;
    }

    int restore(int slot) {
        if (slot < 0 || slot >= MAX_SNAPS || !snaps[slot].valid)
            throw runtime_error("Muse prefix snapshot unavailable");
        sync_stream();
        if (io_stream) CU(cudaStreamSynchronize(io_stream));
        tree_arm = tree_pending = defer_best = false;
        tree_pick = -1;
        const PrefixSnap &s = snaps[slot];
        size_t rows = size_t(min(s.pos, swa_ring));
        size_t elems = rows * size_t(cfg.n_head_kv) * size_t(cfg.head_dim);
        size_t off = 0;
        for (int il = 0; il < cfg.n_layer; ++il) {
            if (!cfg.swa_pattern[il]) continue;
            CU(cudaMemcpy(k_cache[il], s.swa_kv.data() + off, elems * sizeof(half), cudaMemcpyHostToDevice));
            off += elems;
            CU(cudaMemcpy(v_cache[il], s.swa_kv.data() + off, elems * sizeof(half), cudaMemcpyHostToDevice));
            off += elems;
        }
        if (cfg.has_draft && s.draft_pos > 0 && !s.draft_kv.empty()) {
            size_t drows = size_t(min(s.draft_pos, draft_ring));
            size_t delems = drows * size_t(cfg.d_head_kv) * size_t(cfg.head_dim);
            size_t doff = 0;
            for (int il = 0; il < cfg.d_layers; ++il) {
                CU(cudaMemcpy(dk_cache[il], s.draft_kv.data() + doff, delems * sizeof(half), cudaMemcpyHostToDevice));
                doff += delems;
                CU(cudaMemcpy(dv_cache[il], s.draft_kv.data() + doff, delems * sizeof(half), cudaMemcpyHostToDevice));
                doff += delems;
            }
        }
        pos = s.pos;
        draft_pos = s.draft_pos;
        for (int k = 0; k < MAX_SNAPS; ++k) {
            if (k != slot && snaps[k].valid && snaps[k].pos > pos)
                snaps[k].valid = false;
        }
        CU(cudaDeviceSynchronize());
        return pos;
    }

    int run_single(int tok_id, int compute_logits) {
        if (pos >= ctx) throw runtime_error("Context limit exceeded");
        ensure_global_pages(pos + 1);
        stage_tokens_and_pos(&tok_id, 1, pos);
        if (compute_logits) {
            launch_or_capture(g_target_logits[1], true, [&] { emit_target_forward(1, true); });
        } else {
            emit_target_forward(1, false);
        }
        if (cfg.has_draft) {
            emit_draft_commit(1);
            draft_pos = pos + 1;
        }
        pos += 1;
        if (!compute_logits) {
            return 0;
        }
        CU(cudaMemcpyAsync(h_best, row_best, sizeof(int), cudaMemcpyDeviceToHost, stream));
        sync_stream();
        return h_best[0];
    }

    // Batched forward:
    //   verify == -1 (early prefill): advances pos += n, SKIPS draft commit (for positions far outside d_swa).
    //   verify == 0  (prefill): advances pos += n AND injects all n taps into draft KV (if draft enabled).
    //   verify == 1  (DFlash2 verify): runs n <= MAX_VERIFY rows with logits, does NOT advance pos yet!
    void run_batch(const int *toks, int n, int verify, int *out_best, float *out_logits) {
        bool do_logits = (verify > 0);
        if (n < 1 || n > (do_logits ? MAX_VERIFY : batch_rows))
            throw runtime_error("Invalid batch size: " + to_string(n));
        if (pos + n > ctx) throw runtime_error("Context limit exceeded in batch");
        ensure_global_pages(pos + n);
        if (tree_arm && (!do_logits || (n!=8 && n!=16) || !cfg.has_draft))
            throw runtime_error("Invalid Muse branch geometry");
        stage_tokens_and_pos(toks, n, pos);
        tree_rows = n; tree_pending = tree_arm; tree_arm = false; tree_pick=-1;
        if (do_logits) {
            bool can_graph = (n == 1 || n == 4 || n == 8 || n == 16);
            launch_or_capture(tree_pending ? g_tree[n==16] : g_target_logits[n], can_graph, [&] { emit_target_forward(n, true); });
        } else if ((n == 64 || n == 128) && spilled_layers == 0) {
            int gi = (verify == 0 && cfg.has_draft) ? 1 : 0;
            launch_or_capture(g_prefill[gi+(n==128 ? 2 : 0)], true, [&] {
                emit_target_forward(n, false);
                if (gi == 1) emit_draft_commit(n);
            });
            if (gi == 1) draft_pos = pos + n;
            pos += n;
            return;
        } else {
            emit_target_forward(n, false);
        }

        if (!do_logits) {
            if (cfg.has_draft && verify == 0) {
                emit_draft_commit(n);
                draft_pos = pos + n;
            }
            pos += n;
            return;
        }
        // GPU sampling immediately consumes logits on this stream. Skip the
        // redundant row-best D2H and first barrier for sampled verification.
        if (defer_best && !out_logits) { defer_best=false; return; }
        defer_best=false;
        if (out_best) {
            CU(cudaMemcpyAsync(h_best, row_best, size_t(n) * sizeof(int), cudaMemcpyDeviceToHost, stream));
        }
        if (out_logits) {
            CU(cudaMemcpyAsync(out_logits, logits_buf, size_t(n) * cfg.n_vocab * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
        }
        sync_stream();
        if (out_best) memcpy(out_best, h_best, size_t(n) * sizeof(int));
    }

    // Commit `n_accepted` rows (`1 .. MAX_VERIFY`) from the most recent verify batch
    void commit(int n_accepted) {
        if (n_accepted < 1 || n_accepted > MAX_VERIFY)
            throw runtime_error("Invalid commit count: " + to_string(n_accepted));
        if (tree_pending) {
            if (n_accepted > 4) throw runtime_error("Branch exceeds trunk");
            if (tree_pick >= 4) {
                if (n_accepted != 1+leaf_depth(tree_pick)) throw runtime_error("Mismatched branch depth");
                accept_leaf(tree_pick,n_accepted-1);
            }
            tree_pending=false; tree_pick=-1;
        }
        if (cfg.has_draft) {
            CU(cudaEventSynchronize(ev_commit));
            *h_commit_pos = pos;
            CU(cudaMemcpyAsync(d_pos, h_commit_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            CU(cudaEventRecord(ev_commit, stream));
            launch_or_capture(g_commit[n_accepted], n_accepted<=4, [&]{emit_draft_commit(n_accepted);});
            draft_pos = pos + n_accepted;
        }
        pos += n_accepted;
    }

    // Propose `n_draft` (1..15) tokens via DFlash2 AND walk selector lattice on GPU!
    void propose_walk(int anchor_tok, int n_draft, float temp, const float *u_rand,
                      int *out_proposed, int *out_cands, float *out_q_probs) {
        if (!cfg.has_draft) throw runtime_error("Draft model not loaded");
        if (n_draft < 1 || n_draft > MAX_DRAFT)
            throw runtime_error("Invalid n_draft: " + to_string(n_draft));
        int B = n_draft + 1;
        int toks[MAX_VERIFY];
        toks[0] = anchor_tok;
        for (int i = 1; i < B; ++i) toks[i] = cfg.d_mask_tok;
        stage_tokens_and_pos(toks, B, pos, &anchor_tok);

        bool can_graph = (B == 4 || B == 8 || B == 16);
        launch_or_capture(shortlist ? g_short[B] : g_propose[B], can_graph, [&] { emit_draft_propose(B); });

        bool sampled_draft = (temp > 0.f);
        if (sampled_draft && u_rand) {
            memcpy(h_u_rand, u_rand, size_t(n_draft) * sizeof(float));
            CU(cudaMemcpyAsync(d_u_rand, h_u_rand, size_t(n_draft) * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
        }
        dflash2_walk_lattice<<<1, 32, 0, stream>>>(
            d_cand_ids, d_scores, n_draft, sampled_draft ? temp : 0.f,
            (sampled_draft && u_rand) ? d_u_rand : nullptr,
            d_proposed, (sampled_draft && out_q_probs) ? d_q_probs : nullptr);

        CU(cudaMemcpyAsync(h_proposed, d_proposed, size_t(n_draft) * sizeof(int),
                           cudaMemcpyDeviceToHost, stream));
        if (sampled_draft && out_cands) {
            CU(cudaMemcpyAsync(h_cand_ids, d_cand_ids, size_t(n_draft) * 16 * sizeof(int),
                               cudaMemcpyDeviceToHost, stream));
        }
        if (sampled_draft && out_q_probs) {
            CU(cudaMemcpyAsync(h_q_probs, d_q_probs, size_t(n_draft) * 16 * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
        }
        sync_stream();
        memcpy(out_proposed, h_proposed, size_t(n_draft) * sizeof(int));
        if (sampled_draft && out_cands)
            memcpy(out_cands, h_cand_ids, size_t(n_draft) * 16 * sizeof(int));
        if (sampled_draft && out_q_probs)
            memcpy(out_q_probs, h_q_probs, size_t(n_draft) * 16 * sizeof(float));
    }

    // Propose `n_draft` (1..15) tokens via DFlash2 starting from `anchor_tok` at current `pos`
    void propose(int anchor_tok, int n_draft, int *out_cands, float *out_scores) {
        if (!cfg.has_draft) throw runtime_error("Draft model not loaded");
        if (n_draft < 1 || n_draft > MAX_DRAFT)
            throw runtime_error("Invalid n_draft: " + to_string(n_draft));
        int B = n_draft + 1;
        int toks[MAX_VERIFY];
        toks[0] = anchor_tok;
        for (int i = 1; i < B; ++i) toks[i] = cfg.d_mask_tok;
        stage_tokens_and_pos(toks, B, pos, &anchor_tok);

        bool can_graph = (B == 4 || B == 8 || B == 16);
        launch_or_capture(shortlist ? g_short[B] : g_propose[B], can_graph, [&] { emit_draft_propose(B); });

        CU(cudaMemcpyAsync(h_cand_ids, d_cand_ids, size_t(n_draft) * 16 * sizeof(int),
                           cudaMemcpyDeviceToHost, stream));
        CU(cudaMemcpyAsync(h_scores, d_scores, size_t(n_draft) * 16 * 16 * sizeof(float),
                           cudaMemcpyDeviceToHost, stream));
        sync_stream();
        memcpy(out_cands, h_cand_ids, size_t(n_draft) * 16 * sizeof(int));
        memcpy(out_scores, h_scores, size_t(n_draft) * 16 * 16 * sizeof(float));
    }

    void sample_filter(int rows, float temp, int top_k, float min_p, int need_sum,
                       int *out_counts, float *out_sums, int *out_ids, float *out_vals) {
        if (rows < 1 || rows > MAX_VERIFY) throw runtime_error("Invalid sample_filter rows");
        if (top_k > 0 && top_k <= 256) {
            CU(cudaMemsetAsync(sf_hist, 0, size_t(rows) * 256 * sizeof(int), stream));
            sf_histogram<<<dim3(128, rows), 256, 0, stream>>>(logits_buf, row_max, sf_hist, cfg.n_vocab);
        }
        sf_find_floor<<<rows, 1, 0, stream>>>(
            sf_hist, row_max, sf_floor, sf_counts, sf_sums, top_k, temp, min_p);
        sf_collect<<<dim3(128, rows), 256, 0, stream>>>(
            logits_buf, row_max, sf_floor, sf_counts, sf_sums, sf_ids, sf_vals,
            cfg.n_vocab, 1.f / fmaxf(temp, 1e-6f), need_sum);
        CU(cudaMemcpyAsync(out_counts, sf_counts, size_t(rows) * sizeof(int), cudaMemcpyDeviceToHost, stream));
        if (need_sum && out_sums)
            CU(cudaMemcpyAsync(out_sums, sf_sums, size_t(rows) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CU(cudaMemcpyAsync(out_ids, sf_ids, size_t(rows) * SF_CAP * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CU(cudaMemcpyAsync(out_vals, sf_vals, size_t(rows) * SF_CAP * sizeof(float), cudaMemcpyDeviceToHost, stream));
        sync_stream();
    }
};

// ============================================================================
// C ABI Exports
// ============================================================================
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

static thread_local string g_last_err;
#define TRY(...)                                     \
    try {                                            \
        __VA_ARGS__;                                 \
    } catch (const exception &ex) {                  \
        g_last_err = ex.what();                      \
        return -1;                                   \
    } catch (...) {                                  \
        g_last_err = "Unknown C++ error";            \
        return -1;                                   \
    }

API int ms_abi() { return 1; }
API int ms_max_draft() { return MAX_DRAFT; }
API int ms_max_batch() { return 64; } // legacy clients
API int ms_dense_batch(Engine *p) { return p && !p->spilled_layers ? p->batch_rows : 64; }
API int ms_has_tc(Engine *p) { return p ? p->has_tc : 0; }
API const char *ms_error() { return g_last_err.c_str(); }

API Engine *ms_open() {
    try {
        return new Engine();
    } catch (const exception &ex) {
        g_last_err = ex.what();
        return nullptr;
    }
}

API void ms_close(Engine *p) { delete p; }

API int ms_configure(Engine *p, int n_layer, int n_embd, int n_ff, int n_head, int n_head_kv,
                     int head_dim, int n_vocab, int n_swa, float freq_base, float rms_eps,
                     float post_eps, float logit_scale, float softcap, const int *swa_pat,
                     int d_layers, int d_head_kv, int d_swa, int d_mask_tok,
                     int n_taps, const int *taps) {
    TRY(
        if (n_layer < 1 || n_layer > MAX_LAYERS || n_taps < 0 || n_taps > MAX_TAPS)
            throw runtime_error("Unsupported Muse layer/tap count");
        p->cfg.n_layer = n_layer;
        p->cfg.n_embd = n_embd;
        p->cfg.n_ff = n_ff;
        p->cfg.n_head = n_head;
        p->cfg.n_head_kv = n_head_kv;
        p->cfg.head_dim = head_dim;
        p->cfg.n_vocab = n_vocab;
        p->cfg.n_swa = n_swa;
        p->cfg.freq_base = freq_base;
        p->cfg.rms_eps = rms_eps;
        p->cfg.post_eps = post_eps;
        p->cfg.logit_scale = logit_scale;
        p->cfg.softcap = softcap;
        if (swa_pat) {
            for (int i = 0; i < n_layer; ++i) p->cfg.swa_pattern[i] = swa_pat[i] ? 1 : 0;
        }
        p->cfg.d_layers = d_layers;
        p->cfg.d_head_kv = d_head_kv;
        p->cfg.d_swa = d_swa;
        p->cfg.d_mask_tok = d_mask_tok;
        p->cfg.n_taps = n_taps;
        if (taps) {
            for (int i = 0; i < n_taps; ++i) p->cfg.taps[i] = taps[i];
        }
        return 0;
    )
}

API int ms_add(Engine *p, const char *name, int ty, int n, int m, const void *src, size_t bytes) {
    TRY(p->add_raw(name, ty, n, m, src, bytes); return 0;)
}

API int ms_init(Engine *p, int ctx) { TRY(p->init(ctx); return 0;) }
API int ms_set_kv_mode(Engine *p, int q8_global) {
    TRY(if (p->initialized) throw runtime_error("Cannot change KV mode after ms_init");
        p->global_kv_q8 = (q8_global != 0); p->kv_mode_explicit = true; return 0;)
}
API int ms_kv_mode(Engine *p) { return p ? (p->global_kv_q8 ? 1 : 0) : -1; }
API int ms_reset(Engine *p) { TRY(p->reset(); return 0;) }
API int ms_pos(Engine *p) { return p ? p->pos : -1; }
API int ms_snapshot(Engine *p, int slot) { TRY(return p->snapshot(slot);) }
API int ms_restore(Engine *p, int slot) { TRY(return p->restore(slot);) }
API int ms_wait_policy(Engine *p, int sleep) { p->sleep_wait = (sleep != 0); return 0; }
API int ms_run(Engine *p, int tok, int head) { TRY(return p->run_single(tok, head);) }

API int ms_batch(Engine *p, const int *toks, int n, int verify, int *best, float *logits) {
    TRY(p->run_batch(toks, n, verify, best, logits); return 0;)
}

API int ms_commit(Engine *p, int n) { TRY(p->commit(n); return 0;) }

API int ms_propose(Engine *p, int anchor, int n_draft, int *cands, float *scores) {
    TRY(p->propose(anchor, n_draft, cands, scores); return n_draft;)
}

API int ms_propose_walk(Engine *p, int anchor, int n_draft, float temp, const float *u_rand,
                        int *out_proposed, int *out_cands, float *out_q_probs) {
    TRY(p->propose_walk(anchor, n_draft, temp, u_rand, out_proposed, out_cands, out_q_probs); return n_draft;)
}

API int ms_logits(Engine *p, float *out) {
    TRY(CU(cudaMemcpyAsync(out, p->logits_buf, size_t(p->cfg.n_vocab) * sizeof(float),
                           cudaMemcpyDeviceToHost, p->stream));
        p->sync_stream(); return 0;)
}

API int ms_logits_row(Engine *p, int row, float *out) {
    TRY(if (row < 0 || row >= MAX_VERIFY) throw runtime_error("Invalid logits row");
        CU(cudaMemcpyAsync(out, p->logits_buf + size_t(row) * p->cfg.n_vocab,
                           size_t(p->cfg.n_vocab) * sizeof(float), cudaMemcpyDeviceToHost, p->stream));
        p->sync_stream(); return 0;)
}

API int ms_sample_filter(Engine *p, int rows, float temp, int top_k, float min_p, int need_sum,
                         int *counts, float *sums, int *ids, float *vals) {
    TRY(p->sample_filter(rows, temp, top_k, min_p, need_sum, counts, sums, ids, vals); return 0;)
}

API int ms_dense_tiles(Engine *p){
    int mask=0;
    for(int j=2;j<=7;j++) if(p->gate_mma[1<<j]) mask |= 1<<j;
    for(int m:{4,8,16}) if(p->fused_head[m]) mask |= m<<16;
    return mask | (p->attn_tile[0]<<8) | (p->attn_tile[1]<<12);
}
API int ms_dense_plan(Engine *p,const int *tiles,int n) {
    TRY(return p->dense_plan(tiles,n);)
}
API int ms_dense_max_tree() {return 16;}
API int ms_dense_verify(Engine *p,int branch,int defer) {
    if (!p || (branch && !p->cfg.has_draft)) return -1;
    p->tree_arm = branch!=0; p->defer_best = defer!=0;
    return 0;
}
API int ms_dense_leaf(Engine *p,int slot) {
    if (!p || !p->tree_pending || slot<4 || slot>=p->tree_rows) return -1;
    p->tree_pick=slot;
    return 0;
}
API int ms_info(Engine *p, int64_t *out6) {
    if (!out6) return -1;
    out6[0] = p->resident_layers;
    out6[1] = p->spilled_layers;
    out6[2] = p->cfg.has_draft;
    out6[3] = int64_t(p->vram_allocated);
    out6[4] = p->pos;
    out6[5] = p->ctx;
    return 0;
}

// ============================================================================
// Verification & Unit-Test Probes (compiled only with -DWIZZA_MUSE_TEST)
// ============================================================================
#ifdef WIZZA_MUSE_TEST

__global__ void probe_decode_blocks(int ty, int bytes, const byte_t *src, float *out) {
    int j = blockIdx.x, i = threadIdx.x, bw = block_width_of(ty);
    if (i < bw) out[j * bw + i] = coefficient(ty, src + size_t(bytes) * j, i, bw);
}

API int ms_decode_probe(int ty, int bytes, const void *data, float *out) {
    TRY(
        Engine e;
        auto src = e.galloc<byte_t>(size_t(bytes) * 32);
        auto dst = e.galloc<float>(256 * 32, 0);
        CU(cudaMemcpy(src, data, size_t(bytes) * 32, cudaMemcpyHostToDevice));
        probe_decode_blocks<<<32, 256>>>(ty, bytes, src, dst);
        CU(cudaMemcpy(out, dst, 256 * 32 * sizeof(float), cudaMemcpyDeviceToHost));
        return 0;
    )
}

API int ms_reference_mm(int ty, int n, int m, const void *w_data, int bytes, const float *x, float *y) {
    TRY(
        Engine e;
        CU(cudaStreamCreate(&e.stream));
        byte_t *gw = e.galloc<byte_t>(bytes);
        CU(cudaMemcpy(gw, w_data, bytes, cudaMemcpyHostToDevice));
        W w; w.p = gw; w.type = ty; w.n = n; w.m = m; w.bytes = bytes / m;
        float *gx = e.galloc<float>(P, 0);
        float *gy = e.galloc<float>(P, 0);
        CU(cudaMemcpy(gx, x, size_t(n) * sizeof(float), cudaMemcpyHostToDevice));
        generic_mm<<<dim3((m + 7) / 8, 1, 1), 256, 0, e.stream>>>(w, gx, P, gy, P, 0);
        CU(cudaMemcpyAsync(y, gy, size_t(m) * sizeof(float), cudaMemcpyDeviceToHost, e.stream));
        CU(cudaStreamSynchronize(e.stream));
        return 0;
    )
}

// Tests BOTH striped fast-path (when eligible) and unstriped DP4A/FP path across `rows` (1..16)!
API int ms_probe_mm(int ty, int n, int m, int rows, const void *w_data, int bytes,
                    const float *x, float *y) {
    TRY(
        if (rows < 1 || rows > 16 || n > P || m > P) throw runtime_error("Invalid probe shape");
        Engine e;
        CU(cudaStreamCreate(&e.stream));
        byte_t *scratch = e.galloc<byte_t>(8ULL << 20);
        RawTensor rt{"p.weight", ty, n, m, static_cast<const byte_t *>(w_data), size_t(bytes)};
        W w = e.upload_weight(rt, true, scratch, 8ULL << 20);
        float *gx = e.galloc<float>(size_t(rows + PAD_ROWS) * P, 0);
        float *gy = e.galloc<float>(size_t(rows) * P, 0);
        Act *ga = e.galloc<Act>(size_t(Q_STRIDE) * ACT_T_STRIDE, 0);
        for (int r = 0; r < rows; ++r)
            CU(cudaMemcpy(gx + size_t(r) * P, x + size_t(r) * n, size_t(n) * sizeof(float), cudaMemcpyHostToDevice));
        if (!is_fp_type(ty)) {
            quant_rows<<<dim3((n + 255) / 256, 1, rows), 256, 0, e.stream>>>(gx, ga, n, P);
        }
        dispatch_mm(w, gx, ga, gy, P, rows, 0, e.stream);
        CU(cudaStreamSynchronize(e.stream));
        for (int r = 0; r < rows; ++r)
            CU(cudaMemcpy(y + size_t(r) * m, gy + size_t(r) * P, size_t(m) * sizeof(float), cudaMemcpyDeviceToHost));
        return w.striped ? 1 : 0;
    )
}

API int ms_top16_probe(int vocab, int rows, const float *logits, int *out_ids, float *out_vals) {
    TRY(
        Engine e;
        CU(cudaStreamCreate(&e.stream));
        float *gl = e.galloc<float>(size_t(rows) * vocab);
        CandPair *s1 = e.galloc<CandPair>(size_t(rows) * 256 * 16);
        int *gids = e.galloc<int>(size_t(rows) * 16);
        float *gvals = e.galloc<float>(size_t(rows) * 16);
        CU(cudaMemcpy(gl, logits, size_t(rows) * vocab * sizeof(float), cudaMemcpyHostToDevice));
        top16_stage1<<<dim3(256, rows), 256, 0, e.stream>>>(gl, s1, vocab);
        top16_stage2<<<dim3(1, rows), 256, 0, e.stream>>>(s1, gids, gvals, 256);
        CU(cudaMemcpyAsync(out_ids, gids, size_t(rows) * 16 * sizeof(int), cudaMemcpyDeviceToHost, e.stream));
        CU(cudaMemcpyAsync(out_vals, gvals, size_t(rows) * 16 * sizeof(float), cudaMemcpyDeviceToHost, e.stream));
        CU(cudaStreamSynchronize(e.stream));
        return 0;
    )
}

API int ms_profile_ops(Engine *p, int rows, float *out8_ms) {
    if(!p || !out8_ms || rows<1 || rows>MAX_VERIFY) return -1;
    TRY(
        // Times [qkvg, attn, wo, ffn_gu, swiglu, ffn_down, output_w, full_step] in ms (layer 4 = typical IQ2_XS layer!)
        cudaEvent_t ev[9];
        for (int i = 0; i < 9; ++i) CU(cudaEventCreate(&ev[i]));
        const int il = min(4, p->cfg.n_layer - 1);
        const auto &L = p->layers[il];
        const float kq_scale = 1.f / sqrtf(float(p->cfg.head_dim));
        int toks[MAX_VERIFY];
        for (int i = 0; i < rows; ++i) toks[i] = 100 + i;
        p->stage_tokens_and_pos(toks, rows, max(0, p->pos));
        // Warmup 1 pass
        p->emit_target_forward(rows, true);
        CU(cudaStreamSynchronize(p->stream));

        const int ITERS = 10;
        float acc[8] = {};
        for (int it = 0; it < ITERS; ++it) {
            CU(cudaEventRecord(ev[0], p->stream));
            dispatch_qkvg(L.wq, L.wgate, L.wk, L.wv, p->norm_buf, p->act_q,
                          p->q_buf, p->gate_buf, p->k_buf, p->v_buf,
                          P, rows, 0, p->stream, p->aux, p->ev_main, p->ev_aux, p->has_tc != 0, p->splitk_buf);
            CU(cudaEventRecord(ev[1], p->stream));

            int is_swa = p->cfg.swa_pattern[il];
            int use_q8 = (!is_swa && p->global_kv_q8) ? 1 : 0;
            int n_splits = is_swa ? ATTN_SPLITS_SWA : ATTN_SPLITS_GLOBAL;
            qk_norm_rope_store_target<<<dim3(p->cfg.n_head + p->cfg.n_head_kv, rows), 32, 0, p->stream>>>(
                p->q_buf, p->k_buf, p->v_buf, L.attn_q_norm, L.attn_k_norm,
                p->k_cache[il], p->v_cache[il], p->k_pages_dev[il], p->v_pages_dev[il],
                p->k_q8_pages_dev[il], p->v_q8_pages_dev[il], p->k_sc_pages_dev[il], p->v_sc_pages_dev[il],
                p->d_pos, p->cfg.n_head, p->cfg.n_head_kv,
                is_swa, is_swa ? p->swa_ring : 0, use_q8, p->cfg.freq_base, p->cfg.rms_eps);
            if (rows >= 32 || (is_swa && rows >= 8)) {
                gqa16_flash_prefill<<<dim3((rows + 7) / 8, p->cfg.n_head_kv * 4, p->cfg.n_head_kv), 256, 0, p->stream>>>(
                    p->q_buf, p->gate_buf, p->k_cache[il], p->v_cache[il], p->k_pages_dev[il], p->v_pages_dev[il],
                    p->k_q8_pages_dev[il], p->v_q8_pages_dev[il], p->k_sc_pages_dev[il], p->v_sc_pages_dev[il],
                    p->norm_buf, p->act_q, p->d_pos, rows, is_swa ? p->cfg.n_swa : 0, is_swa ? p->swa_ring : 0,
                    use_q8, kq_scale, 0);
            } else {
                gqa16_flash_split<<<dim3(n_splits, p->cfg.n_head_kv, rows), 256, 0, p->stream>>>(
                    p->q_buf, p->k_cache[il], p->v_cache[il], p->k_pages_dev[il], p->v_pages_dev[il],
                    p->k_q8_pages_dev[il], p->v_q8_pages_dev[il], p->k_sc_pages_dev[il], p->v_sc_pages_dev[il],
                    p->split_out, p->split_m, p->split_l,
                    p->d_pos, n_splits, is_swa ? p->cfg.n_swa : 0, is_swa ? p->swa_ring : 0, use_q8, kq_scale);
                gqa16_reduce_gate_quant<<<dim3(p->cfg.n_head, rows), 128, 0, p->stream>>>(
                    p->split_out, p->split_m, p->split_l, p->gate_buf, p->norm_buf, p->act_q, n_splits, 0);
            }
            CU(cudaEventRecord(ev[2], p->stream));

            dispatch_mm(L.wo, p->norm_buf, p->act_q, p->o_buf, P, rows, 0, p->stream);
            fused_post_res_pre_quant<<<rows, 256, 0, p->stream>>>(
                p->h_buf, p->o_buf, L.post_attn_norm, L.ffn_norm, p->norm_buf, p->act_q,
                nullptr, -1, 0, p->cfg.n_embd, p->cfg.post_eps, p->cfg.rms_eps, 0);
            CU(cudaEventRecord(ev[3], p->stream));

            dispatch_dual_mm(L.ffn_gate, L.ffn_up, p->norm_buf, p->act_q, p->gate_buf, p->up_buf, P, rows, 0,
                             p->stream, p->aux, p->ev_main, p->ev_aux);
            CU(cudaEventRecord(ev[4], p->stream));

            fused_swiglu_quant<<<dim3((p->cfg.n_ff + 255) / 256, 1, rows), 256, 0, p->stream>>>(
                p->gate_buf, p->up_buf, p->norm_buf, p->act_q, p->cfg.n_ff, 0);
            CU(cudaEventRecord(ev[5], p->stream));

            dispatch_mm(L.ffn_down, p->norm_buf, p->act_q, p->o_buf, P, rows, 0, p->stream);
            fused_post_res_pre_quant<<<rows, 256, 0, p->stream>>>(
                p->h_buf, p->o_buf, L.post_ffn_norm, p->output_norm, p->norm_buf, p->act_q,
                nullptr, -1, 0, p->cfg.n_embd, p->cfg.post_eps, p->cfg.rms_eps, 0);
            CU(cudaEventRecord(ev[6], p->stream));

            dispatch_mm(p->output_w, p->norm_buf, p->act_q, p->logits_buf, p->cfg.n_vocab, rows, 0, p->stream);
            logit_scale_softcap_max<<<dim3(256, rows), 256, 0, p->stream>>>(
                p->logits_buf, p->cfg.n_vocab, p->cfg.logit_scale, p->cfg.softcap, p->part_max, p->part_best);
            reduce_row_max<<<rows, 256, 0, p->stream>>>(p->part_max, p->part_best, p->row_max, p->row_best, 256);
            CU(cudaEventRecord(ev[7], p->stream));
            CU(cudaStreamSynchronize(p->stream));
            for (int k = 0; k < 7; ++k) {
                float ms = 0.f;
                CU(cudaEventElapsedTime(&ms, ev[k], ev[k + 1]));
                acc[k] += ms / float(ITERS);
            }
        }
        CU(cudaEventRecord(ev[0], p->stream));
        for (int it = 0; it < 5; ++it) {
            p->launch_or_capture(p->g_target_logits[rows], (rows == 1 || rows == 4 || rows == 8 || rows == 16),
                                 [&] { p->emit_target_forward(rows, true); });
        }
        CU(cudaEventRecord(ev[1], p->stream));
        CU(cudaStreamSynchronize(p->stream));
        float fms = 0.f;
        CU(cudaEventElapsedTime(&fms, ev[0], ev[1]));
        acc[7] = fms / 5.f;
        for (int i = 0; i < 9; ++i) cudaEventDestroy(ev[i]);
        for (int k = 0; k < 8; ++k) out8_ms[k] = acc[k];
        return 0;
    )
}

#endif // WIZZA_MUSE_TEST

} // namespace muse
