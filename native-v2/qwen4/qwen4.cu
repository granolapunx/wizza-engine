// Wizza Native Qwen4 (40L) & Flash Next (48L) Standalone CUDA Engine (`qwen4.{dll,so}`)
// 100% Wizza-authored on top of Wizza Native Runtime Core (`native-v2/runtime/`).
// Zero Strata, zero llama.cpp. Uses upstream ggml quant formats directly.
//
// Shared Qwen4 and Flash Next execution path. Keep the FP16 context intact
// while reusing idle KV tails for revocable expert slots. GPU unions execute
// independently of the CPU miss list. Draft state is committed by prefix.
#define WIZZA_Q4_REGISTER_LUT 1
#include "../runtime/include/wizza/runtime_abi.h"
#include "../runtime/src/hardware/device_probe.cuh"
#include "../runtime/src/kernels/wizza_quants.cuh"
#include "../runtime/src/loader/gguf_loader.cuh"
#include "../runtime/src/memory/memory_manager.cuh"
#include "../runtime/src/memory/index_loan.hpp"
#include "../runtime/src/runtime/logger.cuh"
#include "../runtime/src/runtime/scheduler.cuh"
#include "../runtime/src/runtime/layer_dispatch.cuh"
#include "../runtime/src/runtime/split_schedule.hpp"
#include "../runtime/src/transport/transport.cuh"
#include "../runtime/src/transport/dma_batch.cuh"
#include "../runtime/src/transport/pinned_ring.cuh"
#include "../runtime/src/runtime/host_graph_launch.hpp"
#include "../runtime/src/runtime/pdl.cuh"
#include "../runtime/src/platform/direct_file.hpp"
#include "qwen4_config.cuh"
#include "qwen4_cpu_moe.hpp"
#include "qwen4_host_plan.hpp"
#include "qwen4_draft.cuh"
#include "qwen4_taps.hpp"
#include "qwen4_geometry.cuh"
#include "../runtime/src/spec/chrono_suffix.hpp"
#include <memory>
#include "qwen4_sampling.cuh"
#include "qwen4_head_trial.cuh"
#include "../runtime/src/kernels/residual_norm.cuh"
#include "../runtime/src/kernels/index_groups.cuh"
#include "../runtime/src/kernels/ordered_experts.cuh"
#include "../runtime/src/inference/prefix_replay.cuh"
#include "qwen4_pack.cuh"
#include "../runtime/src/kernels/hc_gate_mix.cuh"
#include "../runtime/src/loader/hc_upload.cuh"
#include "../runtime/src/transport/route_mailbox.cuh"
#include "../runtime/src/kernels/layer_weights.cuh"
#include "../runtime/src/kernels/route_segments.cuh"
#include "../runtime/src/runtime/expert_fork.cuh"
#include "../runtime/src/telemetry/head_events.cuh"
#include "qwen4_gdn_tiles.cuh"
#include "qwen4_prompt_bins.cuh"
#include "qwen4_qsa_scan.cuh"
#include "../runtime/src/memory/expert_victims.hpp"
#include "../runtime/src/memory/expert_cache_lfu.hpp"
#include "../runtime/src/kernels/fused_hc_gr.cuh"
#include "../runtime/src/kernels/vhead_bitplane.cuh"
#include "../runtime/src/kernels/gdn_wy_tc.cuh"
#include "../runtime/src/kernels/qsa_radix_topk.cuh"
#include "../runtime/src/kernels/prefill_moe_int8_tc.cuh"
#include "../runtime/src/spec/rejection_sampler.hpp"
#include "../runtime/src/spec/draft_policy.hpp"
#include "../runtime/src/ngram/ple_table.hpp"
#include "../runtime/src/runtime/pcie_share.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <chrono>
#include <future>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define Q4_EXPORT extern "C" __declspec(dllexport)
#else
#define Q4_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace wizza {
namespace qwen4 {

struct GroupRotation {
    int d; float theta;
    __device__ void operator()(float* k,int j,int pos) const {
        apply_partial_neox_rope(k,j,d,pos,theta);
    }
};
static thread_local char g_err[512] = "";
static void set_q4_err(const std::string &s) {
    snprintf(g_err, sizeof(g_err), "%s", s.c_str());
}

// GPU top-K selection kernel for QSA micro-block sparse attention (when seq_len > top_k).
__global__ void k_qsa_select_top_groups(
    const float *scores, int n_groups, int group_budget,
    int score_stride, int *out_groups, int out_stride) {
    int m = blockIdx.x;
    const float *row = scores + size_t(m) * score_stride;
    int *dst = out_groups + size_t(m) * out_stride;

    __shared__ float hv[512];
    __shared__ int   hi[512];
    int cap = (group_budget < 512) ? group_budget : 512;
    int sz = 0;

    auto sift_up = [&](int idx) {
        while (idx > 0) {
            int p = (idx - 1) >> 1;
            if (hv[idx] < hv[p]) {
                float tv = hv[idx]; hv[idx] = hv[p]; hv[p] = tv;
                int ti = hi[idx]; hi[idx] = hi[p]; hi[p] = ti;
                idx = p;
            } else break;
        }
    };
    auto sift_down = [&](int idx) {
        while (true) {
            int l = idx * 2 + 1, r = l + 1, sm = idx;
            if (l < sz && hv[l] < hv[sm]) sm = l;
            if (r < sz && hv[r] < hv[sm]) sm = r;
            if (sm != idx) {
                float tv = hv[idx]; hv[idx] = hv[sm]; hv[sm] = tv;
                int ti = hi[idx]; hi[idx] = hi[sm]; hi[sm] = ti;
                idx = sm;
            } else break;
        }
    };

    // A heap minimum only increases after filling. Filter a warp of scores
    // at once, then apply survivors in source order, preserving all ties.
    if (cap <= 0) return;
    int lane=threadIdx.x;
    for (int base=0; base<n_groups; base+=32) {
        const int g=base+lane;
        float sc=g<n_groups ? row[g] : -1e30f;
        float floor=__shfl_sync(0xffffffff,(lane==0 && sz==cap)?hv[0]:-1e20f,0);
        unsigned mask=__ballot_sync(0xffffffff,sc>floor);
        if (!lane) while(mask) {
            int i=base+__ffs(mask)-1;
            mask&=mask-1;
            float v=row[i];
            if(sz<cap) {
                hv[sz]=v;hi[sz]=i;
                sift_up(sz++);
            } else if(v>hv[0]) {
                hv[0]=v;hi[0]=i;
                sift_down(0);
            }
        }
    }
    if (lane) return;
    for (int i = 0; i < cap; ++i) dst[i] = (i < sz) ? hi[i] : -1;
}

__global__ void k_gather_rows(const float *src, const int *rows, float *dst, int H, int cnt) {
    int c = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < cnt && i < H) {
        dst[size_t(c) * H + i] = src[size_t(rows[c]) * H + i];
    }
}

__global__ void k_scatter_add_weighted(const float *src, const int *rows, const float *wts, float *dst, int H, int cnt) {
    int c = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < cnt && i < H) {
        dst[size_t(rows[c]) * H + i] += wts[c] * src[size_t(c) * H + i];
    }
}

// Compute average of C HC streams (`[M, C*H]` -> `[M, H]`) for alternative DFlash2 tap testing.
__global__ void k_hc_mean_streams(const float *H_state, float *dst, int H, int C, int hc_stride, int dst_stride) {
    int m = blockIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;
    const float *hm = H_state + size_t(m) * hc_stride;
    float s = 0.0f;
    for (int c = 0; c < C; ++c) s += hm[c * H + j];
    dst[size_t(m) * dst_stride + j] = s / float(C);
}

struct DevLayerWeights {
    bool is_gdn = true;
    bool has_ple = false;

    // F32 norms & small vectors on GPU
    float *hc_attn_norm = nullptr, *hc_ffn_norm = nullptr;
    float *ple_norm_key = nullptr, *ple_norm_query = nullptr, *ple_norm_conv = nullptr, *ple_conv1d = nullptr;
    float *ssm_a = nullptr, *ssm_dt_bias = nullptr, *ssm_conv1d = nullptr, *ssm_norm = nullptr;
    float *attn_q_norm = nullptr, *attn_k_norm = nullptr;
    float *idx_q_norm = nullptr, *idx_k_norm = nullptr;

    // Quantized / BF16 dense matrices resident in GPU VRAM (with effective GGML type IDs!)
    void *hc_attn_down = nullptr, *hc_attn_up = nullptr, *hc_attn_inject = nullptr;
    void *hc_ffn_down  = nullptr, *hc_ffn_up  = nullptr, *hc_ffn_inject  = nullptr;
    int   ty_hc_attn_down = 0, ty_hc_attn_up = 0, ty_hc_attn_inject = 0;
    int   ty_hc_ffn_down  = 0, ty_hc_ffn_up  = 0, ty_hc_ffn_inject  = 0;

    void *ple_key = nullptr, *ple_value = nullptr;
    int   ty_ple_key = 0, ty_ple_value = 0;

    void *attn_qkv = nullptr, *attn_gate = nullptr, *ssm_beta = nullptr, *ssm_alpha = nullptr, *ssm_out = nullptr;
    int   ty_attn_qkv = 0, ty_attn_gate = 0, ty_ssm_beta = 0, ty_ssm_alpha = 0, ty_ssm_out = 0;

    void *attn_q = nullptr, *attn_k = nullptr, *attn_v = nullptr, *attn_output = nullptr;
    void *idx_q_proj = nullptr, *idx_k_proj = nullptr;
    int   ty_attn_q = 0, ty_attn_k = 0, ty_attn_v = 0, ty_attn_output = 0;
    int   ty_idx_q_proj = 0, ty_idx_k_proj = 0;

    void *ffn_gate_inp = nullptr, *ffn_gate_inp_shexp = nullptr;
    void *ffn_gate_shexp = nullptr, *ffn_up_shexp = nullptr, *ffn_down_shexp = nullptr;
    int   ty_ffn_gate_inp = 0, ty_ffn_gate_inp_shexp = 0;
    int   ty_ffn_gate_shexp = 0, ty_ffn_up_shexp = 0, ty_ffn_down_shexp = 0;

    // Per-expert byte sizes, row strides, and mmap base pointers for O(1) CPU/GPU access!
    int gate_ty = 0, up_ty = 0, down_ty = 0;
    size_t gate_exp_bytes = 0, up_exp_bytes = 0, down_exp_bytes = 0;
    size_t gate_row_b = 0, up_row_b = 0, down_row_b = 0;
    size_t off_u = 0, off_d = 0, total_exp_bytes = 0;
    const uint8_t *host_gate_base = nullptr;
    const uint8_t *host_up_base   = nullptr;
    const uint8_t *host_down_base = nullptr;
    bool dma_ok = false; // true iff host_{gate,up,down}_base reside inside CUDA-registered pinned RAM arena
};

#include "qwen4_route_batch.cuh"
#include "qwen4_peer.cuh"

struct PrefixSnapshot {
    std::vector<uint64_t> expert_map;
    bool valid = false;
    int pos = 0;
    int64_t ple_tok_hist[2] = {248044, 248044};
    std::vector<float> ple_conv_hist;
    std::vector<float> gdn_S;
    std::vector<float> gdn_conv;
    std::vector<uint16_t> qsa_k;
    std::vector<uint16_t> qsa_v;
    std::vector<uint16_t> idx_ck;
    std::vector<float> idx_tail;
    int draft_ctx_len = 0;
    std::vector<uint16_t> draft_k;
    std::vector<uint16_t> draft_v;
};

struct Qwen4Engine {
    static constexpr int MAX_B = 16;
    static constexpr int PREFILL_B = 8;
    static constexpr int N_STAGE = 16;
    static constexpr int N_SPLIT_DEV = 12;

    int device_ord = 0;
    PeerWeights peer;
    bool upload_failed=false;
    size_t peer_begin=0,peer_end=0;
    void record_hit(int flat) {
        if(peer.holds(h_slot_ptr[flat])) ++obs.expert_peer_hits;
        else ++obs.expert_local_hits;
    }
    std::string family_name = "qwen4";
    logging::ModelLogger logger;

    loader::GgufModel gm;
    WizzaPackData pack;
    bool pack_active = false;
    ModelDesc desc;
    geometry::Profile kernel_shape = geometry::Profile::Dynamic;
    int max_ctx = 65536;
    int pos = 0;

    runtime::StreamSet streams;
    runtime::SessionControl ctrl;
    runtime::ObserverCounters obs;

    // Core GPU Resident Weight Arena
    mem::DeviceArena weight_arena;
    uint8_t *d_pack_dense_base = nullptr;
    runtime::HcUpload hc_layout;
    bool hc_fused=!getenv("WIZZA_HC_FUSE") || atoi(getenv("WIZZA_HC_FUSE"));
    std::vector<DevLayerWeights> dev_layers;
    float *d_out_hc_norm = nullptr;
    void  *d_out_hc_down = nullptr, *d_out_hc_up = nullptr, *d_lm_head = nullptr;
    int    ty_out_hc_down = 0, ty_out_hc_up = 0, ty_lm_head = 0;

    // Aging LFU Expert Pool + On-GPU Pointer Table `d_slot_ptr[L * E]`
    mem::DeviceArena exp_pool_arena;
    uint8_t *d_exp_pool_base = nullptr;
    size_t exp_slot_count = 0;
    size_t exp_slot_stride = 0;
    size_t exp_slots_used = 0;
    size_t promo_clock = 0;
    std::vector<uint8_t*> pool_slots;
    std::vector<int> safe_until;
    std::vector<size_t> slot_cap;
    size_t small_slot_stride = 0;
    size_t base_slots = 0;
    size_t free_scan_small = 0;
    size_t free_scan_large = 0;
    unsigned age_rows = 0;
    std::vector<std::pair<int,int>> verify_routes;
    std::vector<int> lookup;
    std::unordered_map<int,cudaGraphExec_t> graphs;
    bool use_graphs = true;
    bool full_graph = false;
    bool layer_graph = false;
    bool inline_routes = false;
    bool compact_prefix=getenv("WIZZA_Q4_COMPACT_PREFIX") && atoi(getenv("WIZZA_Q4_COMPACT_PREFIX"))==1;
    bool sample_vram=getenv("WIZZA_Q4_TRACE_VRAM") && atoi(getenv("WIZZA_Q4_TRACE_VRAM"))==1;
    unsigned seen_width[2][MAX_B+1]{};
    unsigned next_memory_sample=0;
    unsigned memory_samples=0;
    bool fused_residual = !getenv("WIZZA_Q4_RESIDUAL_NORM") || atoi(getenv("WIZZA_Q4_RESIDUAL_NORM"))!=0;
    bool staged_hc[MAX_B+1]={};
    bool fused_hc_down = !getenv("WIZZA_Q4_FUSED_HC_DOWN") || atoi(getenv("WIZZA_Q4_FUSED_HC_DOWN"))!=0;
    bool side_mixer = !getenv("WIZZA_Q4_SIDE_MIXER") || atoi(getenv("WIZZA_Q4_SIDE_MIXER"))!=0;
    bool join_split = !getenv("WIZZA_Q4_JOIN_SPLIT") || atoi(getenv("WIZZA_Q4_JOIN_SPLIT"))!=0;
    ngram::PleTable ple_engine;
    runtime::PcieShareController pcie_share;
    runtime::AsyncGraphLauncher async_launcher;
    std::string learned_profile_path;
    std::vector<uint16_t> loaded_profile_pairs;
    bool promo_pending_host = false;
    bool split_table_dirty = false;
    uint64_t split_bytes=0, split_experts=0, joined_batches=0;
    uint64_t checked_routes=0,resident_routes=0,peer_routes=0;
    void count_route(int flat) {
        ++checked_routes;
        if(h_slot_ptr[flat]) {
            ++resident_routes;
            if(peer.holds(h_slot_ptr[flat])) ++peer_routes;
        }
    }
    runtime::ExpertFork shared_lane;
    runtime::LayerDispatch layers;
    RouteBatch *device_routes=nullptr, *host_routes=nullptr;
    WeightTrial weights[3][MAX_B+1];
    int weight_mode=-1;
    bool graph_auto = false;
    bool expert_panels = getenv("WIZZA_EXPERT_PANELS") && atoi(getenv("WIZZA_EXPERT_PANELS"));
    bool replay_commit = !getenv("WIZZA_COMMIT_GRAPH") || atoi(getenv("WIZZA_COMMIT_GRAPH"));
    runtime::PrefixReplay prefix_graphs;
    CommitWeights *commit_table=nullptr;
    cudaStream_t repair=nullptr;
    cudaEvent_t repaired=nullptr;
    bool repair_pending=false;

    // Draft attention reads only accepted taps and its own KV. The recurrent
    // target state is repaired on a side stream, joined before its next reader.
    bool join_repair() {
        if(!repair_pending) return true;
        if(cudaEventSynchronize(repaired)!=cudaSuccess) return false;
        repair_pending=false;
        return true;
    }
    runtime::DispatchRace dispatch[3][MAX_B+1];
    int *draft_pos_storage=nullptr;
    int selector_rows=0;
    std::unique_ptr<wizza::spec::ChronoSuffix> sample_history;
    wizza::spec::DraftPolicy draft_policy;
    bool inside_trunk = false;
    int *d_graph_pos = nullptr;
    float *initial_gdn = nullptr;
    struct Work {
        Qwen4Engine *engine;
        int layer, batch;
    };
    Work work[MAX_B+1][64]{};
    std::vector<const uint8_t *> h_ram_gate, h_ram_up, h_ram_down;
    std::vector<uint8_t> h_ram_dma_ok;
    bool partial_dma_registered = false;
    double last_commit_hit_rate = 0.70;
    inline void expert_host_ptrs(int l, int e, const uint8_t *&wg, const uint8_t *&wu,
                                 const uint8_t *&wd, bool &dma_ok) const {
        const auto &dl = dev_layers[l];
        const int flat = l * desc.n_experts + e;
        if (!h_ram_gate.empty() && h_ram_gate[flat]) {
            wg = h_ram_gate[flat];
            wu = h_ram_up[flat];
            wd = h_ram_down[flat];
            dma_ok = (h_ram_dma_ok[flat] != 0);
        } else {
            wg = dl.host_gate_base ? (dl.host_gate_base + size_t(e) * dl.gate_exp_bytes) : nullptr;
            wu = dl.host_up_base   ? (dl.host_up_base   + size_t(e) * dl.up_exp_bytes)   : nullptr;
            wd = dl.host_down_base ? (dl.host_down_base + size_t(e) * dl.down_exp_bytes) : nullptr;
            dma_ok = dl.dma_ok;
        }
    }
    inline int ecospec_lookup_cap(int req) const {
        const int cap = (last_commit_hit_rate >= 0.72) ? 15 : (last_commit_hit_rate >= 0.55 ? 11 : 7);
        return std::min(req, cap);
    }
    ExpertRam experts_in_ram;
    bool dma_registered=false;
    runtime::Victims victims;
    core_v3::LayerBudgetLfu layer_lfu;
    core_v3::ForesightSwap foresight_swap;
    core_v3::RouterLookahead router_lookahead;
    bool victim_plan=false;
    unsigned swap_pass=0;
    runtime::RouteMailbox mailbox;
    runtime::RouteMailbox route_sig;
    runtime::RouteMailbox prefix_signal;
    uint64_t signaled_layers=0;
    bool register_gdn = true;
    bool scan_scores=false;
    // Compare both exact QSA paths before any user KV or expert slots exist.
    // Keep the probe off the user's context, request history and counters.
    bool choose_scan() {
        if (desc.idx_top_k!=2048 || desc.idx_compress!=4 || desc.attn_head_d!=256 ||
            !desc.n_qsa_layers || max_ctx<2048 ||
            desc.vocab_size<2080*desc.attn_n_heads) return false;
        if(const char *v=getenv("WIZZA_Q4_SCAN"))return atoi(v)!=0;
        int h=desc.attn_n_heads,k=desc.attn_n_kv;
        auto st=streams.compute;
        if(cudaMemsetAsync(d_qsa_k,0,2048*kv_units*sizeof(half),st)!=cudaSuccess ||
           cudaMemsetAsync(d_qsa_v,0,2048*kv_units*sizeof(half),st)!=cudaSuccess ||
           cudaMemsetAsync(d_qsa_q,0,PREFILL_B*h*256*sizeof(float),st)!=cudaSuccess ||
           cudaMemsetAsync(d_qsa_g,0,PREFILL_B*h*256*sizeof(float),st)!=cudaSuccess) return false;
        cudaEvent_t a=nullptr,b=nullptr;
        if(cudaEventCreate(&a)!=cudaSuccess) return false;
        if(cudaEventCreate(&b)!=cudaSuccess) {cudaEventDestroy(a);return false;}
        float times[2][3]{};
        bool ok=true;
        for(int i=0;i<8 && ok;++i) {
            int arm=(i^(i>>1))&1;
            QsaPosition p(2048-PREFILL_B);
            if(cudaEventRecord(a,st)!=cudaSuccess){ok=false;break;}
            auto run_arm = [&](auto tag) {
                constexpr bool C = decltype(tag)::value;
                if(arm) {
                    panel_dot<C><<<dim3(65,h,PREFILL_B),256,0,st>>>(d_qsa_q,d_qsa_k,nullptr,0,h,k,p,2080,d_logits);
                    qsa_scan<C><<<dim3(h,PREFILL_B),256,0,st>>>(d_logits,d_qsa_g,2080,d_qsa_v,nullptr,0,d_qsa_o,h,k,p);
                } else {
                    k_qsa_flash_attn<C><<<dim3(h,PREFILL_B),256,0,st>>>(d_qsa_q,d_qsa_g,d_qsa_k,d_qsa_v,
                         nullptr,0,512,4,d_qsa_o,h,k,256,p,h*256);
                }
            };
            if (compact_kv) run_arm(std::true_type{}); else run_arm(std::false_type{});
            float dt=0;
            ok=cudaEventRecord(b,st)==cudaSuccess && cudaEventSynchronize(b)==cudaSuccess &&
                cudaEventElapsedTime(&dt,a,b)==cudaSuccess;
            if(i>=2) times[arm][i/2-1]=dt;
        }
        cudaEventDestroy(a);cudaEventDestroy(b);
        if(!ok)return false;
        for(auto &t:times) std::sort(t,t+3);
        bool use=times[1][1]>0 && times[1][1]<times[0][1]*0.93f;
        logger.logf("INFO","AutoTune QSA %s (serial %.3f ms, panels %.3f ms, compact_kv=%d)",use?"panels":"serial",
                    times[0][1],times[1][1],int(compact_kv));
        return use;
    }

    std::atomic<bool> graph_fault{false};
    uint64_t graph_windows = 0, graph_replays = 0, cpu_ns = 0;
    bool timing = false;
    wizza::core_v3::HeadEvents head_events;
    // This callback is ordered on the transfer branch. Never invoke CUDA
    // here. The next layer cannot overwrite the pinned buffers until the
    // CPU contribution has joined the GPU branch.
    static void CUDART_CB dispatch_misses(void *opaque) {
        auto *w = static_cast<Work*>(opaque);
        w->engine->compute_misses(w->layer, w->batch);
    }
    void compute_misses(int l, int M) {
        auto start = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const auto &dl = dev_layers[l];
        CpuMissTask tasks[MAX_B*10];
        int count = 0;
        std::fill(lookup.begin(), lookup.end(), -1);
        for (int i=0; i<M*desc.n_used; ++i) {
            int row=i/desc.n_used, id=h_r_ids[i];
            if ((unsigned)id >= (unsigned)desc.n_experts) { graph_fault=true; continue; }
            int flat = l*desc.n_experts+id;
            if (recording_verify) { count_route(flat); verify_routes.emplace_back(row,flat); }
            else heat(flat);
            if (lookup[id] == -2) continue;
            if (lookup[id] == -1) {
                if ((host_routes->resident[row] >> (i%desc.n_used)) & 1u) {
                    record_hit(flat);
                    lookup[id]=-2;
                    continue;
                }
                ++obs.expert_misses;
                ++obs.expert_cpu_offloads;
                lookup[id] = count;
                auto &job=tasks[count++];
                bool exp_dma_ok = false;
                expert_host_ptrs(l, id, job.wg, job.wu, job.wd, exp_dma_ok);
                (void)exp_dma_ok;
                job.gate_ty=dl.gate_ty; job.up_ty=dl.up_ty; job.down_ty=dl.down_ty;
                job.gate_row_b=dl.gate_row_b; job.up_row_b=dl.up_row_b; job.down_row_b=dl.down_row_b;
                job.cnt=0;
                if (!recording_verify && (exp_slots_used < exp_slot_count || h_exp_freq[flat] >= (M==1 ? 8u : 2u)))
                    pending_promos.push_back(flat);
            }
            auto &job=tasks[lookup[id]];
            if (job.cnt>=MAX_B) { graph_fault=true; continue; }
            job.rows[job.cnt]=row;
            job.wts[job.cnt++]=h_r_wts[i];
        }
        if (count) { ProfileTimer t(timing?&cpu_run_ns:nullptr); cpu_moe.run_misses(h_x_in,M,tasks,count,h_cpu_out); }
        else memset(h_cpu_out,0,size_t(M)*desc.H*sizeof(float));
        if (timing) cpu_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now()-start).count();
    }


    // Only capture work which is invariant at fixed layer and batch width.
    // Pointer-table *contents* and routes are runtime inputs to every replay.
    template<class F> void replay(int key, cudaStream_t stream, F launch, bool *did_capture = nullptr) {
        if (!use_graphs || inside_trunk) { launch(); return; }
        auto it=graphs.find(key);
        if (it!=graphs.end()) {
            if (it->second) {
                if (key>=1000) ++graph_replays;
                if (cudaGraphLaunch(it->second,stream)!=cudaSuccess) graph_fault=true;
            }
            else launch();
            return;
        }
        if (graphs.size()>=(key<900 ? 192 : 244)) { launch(); return; }
        if (did_capture) *did_capture = true;
        auto &exec=graphs[key];
        if (cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal)==cudaSuccess) {
            runtime::PdlScopeGuard pdl_guard(key>=1000 && runtime::pdl_device_supported(device_ord));
            launch();
            cudaGraph_t graph=nullptr;
            if (cudaStreamEndCapture(stream,&graph)==cudaSuccess && graph) {
                cudaGraphExec_t result=nullptr;
                if (cudaGraphInstantiate(&result,graph,nullptr,nullptr,0)==cudaSuccess) exec=result;
                cudaGraphDestroy(graph);
            }
        }
        if (exec) {
            if (cudaGraphLaunch(exec,stream)!=cudaSuccess) graph_fault=true;
        }
        else { cudaGetLastError(); launch(); }
    }

    // Slots are ordered by decreasing first KV row. Shrink before ANY KV
    // write including snapshot restore. Grow lazily after reset/rollback.
    // Routing is immutable between commit and the next target pass.
    // Submit draft graph first so LFU victim selection, host staging and DMA
    // can run under its kernels. A lookup or direct step drains here instead.
    bool overlap_swaps = !getenv("WIZZA_Q4_HIDE_SWAP") || atoi(getenv("WIZZA_Q4_HIDE_SWAP"))!=0;
    // -1 measures actual serial vs owner dispatch. 0 and 1 are explicit overrides.
    int overlap_split=1;
    core_v3::SplitSchedule split_schedule;
    bool enable_fork = !getenv("WIZZA_Q4_EXPERT_FORK") || atoi(getenv("WIZZA_Q4_EXPERT_FORK"))!=0;
    bool deferred_swap=false;
    void drain_swaps() {
        if(!deferred_swap) return;
        deferred_swap=false;
        flush_promotions_vec(commit_promos,swap_max,true);
    }
    bool reserve_rows(int end) {
        drain_swaps();
        if(upload_failed) return false;
        if (end < 0 || end > max_ctx) return false;
        const size_t old_count = exp_slot_count;
        while (exp_slot_count > base_slots && safe_until[exp_slot_count - 1] < end) --exp_slot_count;
        while (exp_slot_count < pool_slots.size() && safe_until[exp_slot_count] >= end) ++exp_slot_count;
        if (exp_slot_count > old_count) {
            free_scan_small = std::min(free_scan_small, old_count);
            free_scan_large = std::min(free_scan_large, old_count);
        }
        bool evicted = false;
        for (size_t s = exp_slot_count; s < old_count; ++s) {
            int owner = h_slot_to_exp[s];
            if (owner >= 0) {
                h_slot_ptr[owner] = nullptr;
                h_exp_to_slot[owner] = -1;
                h_slot_to_exp[s] = -1;
                if (exp_slots_used > 0) --exp_slots_used;
                evicted = true;
            }
        }
        if (!evicted) return true;
        if (promo_pending) {
            cudaStreamSynchronize(streams.transfer);
            promo_pending = false;
        }
        return cudaMemcpyAsync(d_slot_ptr, h_slot_ptr.data(), h_slot_ptr.size() * sizeof(void*), cudaMemcpyHostToDevice, streams.compute) == cudaSuccess
            && cudaStreamSynchronize(streams.compute) == cudaSuccess;
    }

    int acquire_slot_for(size_t need, bool allow_evict, uint32_t cand_freq) {
        const bool is_small = (small_slot_stride > 0 && small_slot_stride < exp_slot_stride && need <= small_slot_stride);
        auto fits = [&](size_t s) -> bool {
            return slot_cap.empty() || slot_cap[s] >= need;
        };
        auto exact_small = [&](size_t s) -> bool {
            return !slot_cap.empty() && slot_cap[s] <= small_slot_stride;
        };
        if (exp_slots_used < exp_slot_count) {
            if (is_small) {
                for (; free_scan_small < exp_slot_count; ++free_scan_small) {
                    if (h_slot_to_exp[free_scan_small] < 0 && exact_small(free_scan_small)) {
                        int s = static_cast<int>(free_scan_small++);
                        ++exp_slots_used;
                        return s;
                    }
                }
            }
            for (; free_scan_large < exp_slot_count; ++free_scan_large) {
                if ((free_scan_large<peer_begin || free_scan_large>=peer_end) && h_slot_to_exp[free_scan_large] < 0 && fits(free_scan_large)) {
                    int s = static_cast<int>(free_scan_large++);
                    ++exp_slots_used;
                    return s;
                }
            }
            // Fallback full scan if a reclaimed slot became free earlier
            for (size_t s = 0; s < exp_slot_count; ++s) {
                if (h_slot_to_exp[s] < 0 && fits(s)) {
                    ++exp_slots_used;
                    return static_cast<int>(s);
                }
            }
        }
        if (!allow_evict || exp_slot_count == 0) return -1;
        if(victim_plan) {
            int slot=victims.admit(cand_freq,is_small);
            if(slot>=0) {
                int prior=h_slot_to_exp[slot];
                h_slot_ptr[prior]=nullptr;
                h_exp_to_slot[prior]=-1;
            }
            return slot;
        }
        int best_slot = -1;
        uint32_t min_f = 0xFFFFFFFFu;
        const size_t trials=exact_lfu ? exp_slot_count : 24;
        for (size_t k=0; k<trials; ++k) {
            size_t cand = exact_lfu ? k : (promo_clock++) % exp_slot_count;
            if (!fits(cand)) continue;
            // Keep large slots reserved for large experts when small experts have plenty of small slots
            if (!exact_lfu && is_small && !exact_small(cand) && best_slot >= 0) continue;
            int owner = h_slot_to_exp[cand];
            uint32_t f = (owner >= 0) ? h_exp_freq[owner] : 0;
            if (f < min_f) { min_f = f; best_slot = static_cast<int>(cand); }
        }
        if (best_slot >= 0 && cand_freq >= min_f + (exact_lfu ? min_f/12 : min_f/4) + 2u) {
            int old_owner = h_slot_to_exp[best_slot];
            if (old_owner >= 0) {
                h_slot_ptr[old_owner] = nullptr;
                h_exp_to_slot[old_owner] = -1;
            } else {
                ++exp_slots_used;
            }
            return best_slot;
        }
        return -1;
    }
    // Only committed rows teach the profile. The owner requests a copy at a
    // quiescent boundary, so the inference loop never opens an output file.
    std::vector<uint32_t> routes;
    bool exact_lfu = !getenv("WIZZA_Q4_LFU") || atoi(getenv("WIZZA_Q4_LFU")) != 0;
    int swap_max = getenv("WIZZA_Q4_SWAP") ? std::clamp(atoi(getenv("WIZZA_Q4_SWAP")), 0, 256) : 192;
    uint64_t cpu_run_ns=0, host_block_ns=0, copies=0, bytes_promoted=0;
    bool cold_profile=false;
    uint64_t gate_ns=0, down_ns=0, route_ns=0, stage_ns=0, merge_ns=0;
    uint64_t split_batches=0, split_pending=0, owner_overlaps=0, cold_tasks=0;
    struct ProfileTimer {
        uint64_t *sum;
        std::chrono::steady_clock::time_point mark;
        explicit ProfileTimer(uint64_t *p):sum(p) {if(p) mark=std::chrono::steady_clock::now();}
        ~ProfileTimer(){ if(sum) *sum+=std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now()-mark).count(); }
    };
    void heat(int flat) {
        if(routes[flat]!=UINT32_MAX) ++routes[flat];
        ++h_exp_freq[flat];
    }
    void age_cache(int n) {
        age_rows+=n;
        if (age_rows>=64) {
            age_rows%=64;
            for(auto &f:h_exp_freq) f=exact_lfu ? (f*23u)/25u : f>>1;
        }
    }
    bool   real_profile_loaded = false;
    std::vector<const uint8_t *> h_slot_ptr; // [n_layers * n_experts]
    const uint8_t **d_slot_ptr = nullptr;    // GPU mirror [n_layers * n_experts]
    std::vector<int> h_exp_to_slot;          // [n_layers * n_experts] -> -1 if cold
    std::vector<int> h_slot_to_exp;          // [exp_slot_count] -> flat id
    std::vector<uint32_t> h_exp_freq;        // [n_layers * n_experts]
    std::vector<int> pending_promos;         // flat expert IDs queued for end-of-step promotion
    std::vector<int> commit_promos;          // coalesced accepted-commit promotions (never cleared by forward_batch!)
    std::vector<int> post_prefill_refill;    // ranked prefill-hot experts for zero-stall async empty-slot refill
    size_t post_prefill_cursor = 0;

    // Persistent Multi-Thread AVX2+FMA CPU Cold-Miss MoE Pool
    runtime::WorkerPlacement placement;
    CpuMoePool cpu_moe;
    bool cpu_overlap_enabled = true;

    // Pinned Host Staging Ring (for boot pre-warm, LFU promotion & non-mmap fallback)
    mem::PinnedHostPool pinned_pool;
    uint8_t *h_stage[N_STAGE] = {};
    cudaEvent_t h_stage_done[N_STAGE] = {};
    static constexpr int PF_RING_SLOTS = 8;
    static constexpr size_t PF_RING_CHUNK = 8u << 20; // 8x8 MiB = 64 MiB pinned ring (deep PCIe 4.0 pipeline!)
    uint8_t *h_pf_ring[PF_RING_SLOTS] = {};
    cudaEvent_t pf_ring_done[PF_RING_SLOTS] = {};
    std::vector<uint8_t> layer_pte_warmed;
    bool ram_all_experts_warm = false;
    bool ensure_pf_ring() {
        if (h_pf_ring[0]) return true;
        // WriteCombined eliminates CPU RFO DRAM reads & L3 eviction on x86-64 (19.57 vs 18.67 GB/s);
        // keep Default on coherent ARM64/DGX Grace-Hopper where CPU snooping is hardware-coherent.
        const unsigned pf_flags =
            cudaHostAllocWriteCombined;
        for (int i = 0; i < PF_RING_SLOTS; ++i) {
            if (cudaHostAlloc(reinterpret_cast<void **>(&h_pf_ring[i]), PF_RING_CHUNK, pf_flags) != cudaSuccess ||
                cudaEventCreateWithFlags(&pf_ring_done[i], cudaEventDisableTiming) != cudaSuccess) {
                for (int j = 0; j <= i; ++j) {
                    if (h_pf_ring[j]) { cudaFreeHost(h_pf_ring[j]); h_pf_ring[j] = nullptr; }
                    if (pf_ring_done[j]) { cudaEventDestroy(pf_ring_done[j]); pf_ring_done[j] = nullptr; }
                }
                return false;
            }
        }
        return true;
    }
    cudaEvent_t router_ready = nullptr;
    cudaEvent_t d2h_done = nullptr;
    cudaEvent_t cpu_out_ready = nullptr;
    cudaEvent_t promo_done = nullptr;
    cudaEvent_t split_h2d_done = nullptr;
    bool promo_pending = false;
    const uint8_t **h_slot_ptr_pin = nullptr;
    GpuHitDesc *h_split_hits = nullptr;
    GpuHitDesc *d_split_hits = nullptr;
    uint8_t *d_stage_fallback[N_SPLIT_DEV] = {};
    size_t max_exp_bytes = 0;
    uint64_t model_fp = 0;

    // Optional Speculative-Verify Recurrent Backup & Replay Arena (allocated lazily on open_draft!)
    mem::DeviceArena verify_arena;
    float *d_bak_ple_conv = nullptr;
    float *d_bak_gdn_S = nullptr;
    float *d_bak_gdn_conv = nullptr;
    float *d_bak_idx_tail = nullptr;
    float *d_rep_ple_gvn = nullptr;
    float *d_rep_gdn_qkv = nullptr;
    float *d_rep_gdn_alpha = nullptr;
    float *d_rep_gdn_beta = nullptr;
    float *d_rep_idx_k = nullptr;
    bool   recording_verify = false;
    bool   verify_pending = false;
    int    verify_pos0 = 0;
    int    verify_M = 0;
    int    verify_tokens[MAX_B] = {};
    int64_t verify_ple_hist0[2] = {248044, 248044};

    // Recurrent & Attention States
    float *d_ple_conv_hist = nullptr;
    int64_t ple_tok_hist[2] = {248044, 248044};
    float *d_gdn_S = nullptr;
    float *d_gdn_conv = nullptr;
    bool compact_kv=false;
    size_t kv_units=0;
    half  *d_qsa_k = nullptr;
    half  *d_qsa_v = nullptr;
    half  *d_idx_ck = nullptr;
    float *d_idx_tail = nullptr;

    // Scratch Activation Buffers
    mem::DeviceArena scratch_arena;
    float *d_emb = nullptr;
    float *d_H = nullptr;
    float *d_hn = nullptr;
    float *d_hc_down = nullptr;
    float *d_hc_up = nullptr;
    float *d_hc_inj = nullptr;
    float *d_h_in = nullptr;
    float *d_sub_out = nullptr;
    float *d_cpu_out = nullptr;     // [MAX_B, H] async H2D target for CPU cold misses!
    float *d_sh_gate_s = nullptr;   // [MAX_B] shared expert sigmoid gate scalar
    float *d_ple_emb = nullptr;
    float *d_ple_k = nullptr;
    float *d_ple_v = nullptr;
    float *d_ple_q = nullptr;
    float *d_ple_gv = nullptr;
    float *d_ple_gvn = nullptr;

    float *d_qkv = nullptr;
    float *d_z = nullptr;
    float *d_alpha = nullptr;
    float *d_beta = nullptr;
    float *d_gdn_o = nullptr;

    float *d_qsa_q = nullptr;
    float *d_qsa_g = nullptr;
    float *d_qsa_k_in = nullptr;
    float *d_qsa_v_in = nullptr;
    float *d_qsa_o = nullptr;
    float *d_idx_q = nullptr;
    float *d_idx_k = nullptr;
    float *d_idx_scores = nullptr;
    int   *d_idx_sel = nullptr;

    float *d_router_logits = nullptr;
    int   *d_router_ids = nullptr;
    float *d_router_wts = nullptr;
    float *d_sh_gate = nullptr;
    float *d_sh_up = nullptr;
    float *d_sh_out = nullptr;
    float *d_exp_x = nullptr;
    float *d_exp_gate = nullptr;    // [max(MAX_B, n_used), moe_ffn]
    float *d_exp_up = nullptr;      // [max(MAX_B, n_used), moe_ffn]
    float *d_exp_out = nullptr;     // [MAX_B, H]
    int *d_counts=nullptr;
    SampleWindow sampling{};
    HeadTrial head_trial;
    int shortlist=0, ready_k=0, ready_rows=0;
    int last_logit_rows=0;
    bool logits_valid=false;
    bool need_full_logits=false;
    core_v3::BitplaneHead bp_head;
    quant::QAct32 *d_lm_acts = nullptr;
    float *d_logits = nullptr;
    int *d_tile_ids=nullptr;
    float *d_tile_scores=nullptr;
    int   *d_argmax = nullptr;
    int   *d_topk_ids = nullptr;    // [MAX_B, 64]
    float *d_topk_vals = nullptr;   // [MAX_B, 64]

    quant::QAct32 *d_act = nullptr;
    quant::QAct32 *d_act_ffn = nullptr; // [MAX_B * (top_k + 1), act_stride], including shared scratch
    GpuHitDesc *d_gpu_hits = nullptr;   // [MAX_B * 10]

    int   *d_gather_rows = nullptr;
    float *d_gather_wts = nullptr;
    int    act_stride = 0;

    // Pinned host bounce buffers
    float *h_emb_buf = nullptr;     // [MAX_B, H]
    float *h_ple_buf = nullptr;     // [MAX_B, H]
    float *h_x_in = nullptr;        // [MAX_B, H] D2H input for CPU cold-miss overlap
    float *h_cpu_out = nullptr;     // [MAX_B, H] H2D output from CPU cold-miss overlap
    int   *h_r_ids = nullptr;       // [MAX_B, n_used]
    float *h_r_wts = nullptr;       // [MAX_B, n_used]
    int   *h_argmax = nullptr;      // [MAX_B]
    int   *h_topk_ids = nullptr;    // [MAX_B, 64]
    float *h_topk_vals = nullptr;   // [MAX_B, 64]
    float *h_sel_h = nullptr;       // [MAX_B, 512]
    std::vector<float> cached_mask_emb;
    int cached_mask_tok = -1;

    // 2-slot Exact Prefix Snapshots in Host RAM
    PrefixSnapshot snaps[2];
    std::vector<uint64_t> lane_seed;

    // Optional DFlash2 Drafter
    DFlash2Drafter drafter;
    bool capture_taps = false;
    int tap_override = DraftTaps::Automatic;
    DraftTaps taps;

    // Helpers for uploading weights (preferring AutoPack `dense.bin` when present!)
    void *upload_raw_gguf(const TensorSlice &ts) {
        void *dst = weight_arena.alloc(static_cast<size_t>(ts.nbytes));
        if (!dst) return nullptr;
        const auto &mf = gm.shards[ts.shard_idx];
        if (mf.mapped) {
            cudaMemcpy(dst, mf.mapped + ts.abs_offset, static_cast<size_t>(ts.nbytes), cudaMemcpyHostToDevice);
        } else {
            std::vector<uint8_t> tmp(static_cast<size_t>(ts.nbytes));
            mf.pread_exact(ts.abs_offset, tmp.data(), tmp.size());
            cudaMemcpy(dst, tmp.data(), tmp.size(), cudaMemcpyHostToDevice);
        }
        return dst;
    }

    void *bind_dense(const std::string &name, const TensorSlice &ts, int &out_ty) {
        if (pack_active && d_pack_dense_base) {
            if (const auto *pe = pack.find_dense(name)) {
                out_ty = pe->ggml_type;
                return d_pack_dense_base + hc_layout.offset(pe->off,&out_ty);
            }
        }
        out_ty = ts.type_id;
        return upload_raw_gguf(ts);
    }

    float *bind_f32(const std::string &name, const TensorSlice &ts) {
        if (pack_active && d_pack_dense_base) {
            if (const auto *pe = pack.find_dense(name)) {
                if (pe->ggml_type == 0) {
                    return reinterpret_cast<float *>(d_pack_dense_base + hc_layout.offset(pe->off));
                }
                // F16/BF16 small norm/conv in dense.bin (e.g. ple_conv1d.weight F16) -> convert to F32 once!
                size_t ne = size_t(ts.cols) * size_t(ts.rows);
                float *dst = static_cast<float *>(weight_arena.alloc(ne * sizeof(float)));
                if (!dst) return nullptr;
                std::vector<float> f32(ne);
                quant::host_dequant_row(pe->ggml_type, pack.dense_file.mapped + pe->off, f32.data(), int(ne));
                cudaMemcpy(dst, f32.data(), ne * sizeof(float), cudaMemcpyHostToDevice);
                return dst;
            }
        }
        size_t ne = size_t(ts.cols) * size_t(ts.rows);
        float *dst = static_cast<float *>(weight_arena.alloc(ne * sizeof(float)));
        if (!dst) return nullptr;
        std::vector<uint8_t> raw(static_cast<size_t>(ts.nbytes));
        gm.shards[ts.shard_idx].pread_exact(ts.abs_offset, raw.data(), raw.size());
        std::vector<float> f32(ne);
        if (ts.type_id == 0) {
            memcpy(f32.data(), raw.data(), ne * sizeof(float));
        } else {
            uint64_t rb = loader::row_bytes(ts.type_id, ts.cols);
            for (int r = 0; r < ts.rows; ++r) {
                quant::host_dequant_row(ts.type_id, raw.data() + r * rb, f32.data() + size_t(r) * ts.cols, ts.cols);
            }
        }
        cudaMemcpy(dst, f32.data(), ne * sizeof(float), cudaMemcpyHostToDevice);
        return dst;
    }

    size_t extra_dense_bytes(const std::string &name, const TensorSlice &ts, bool as_f32) const {
        if (pack_active) {
            if (const auto *pe = pack.find_dense(name)) {
                if (!as_f32 || pe->ggml_type == 0) return 0; // already inside contiguous `dense.bin`!
                return mem::align_up(size_t(ts.cols) * size_t(ts.rows) * 4u);
            }
        }
        if (as_f32) return mem::align_up(size_t(ts.cols) * size_t(ts.rows) * 4u);
        return mem::align_up(static_cast<size_t>(ts.nbytes));
    }

    void stage_expert_async(int l, int e, uint8_t *dst_gpu, int stage_idx) {
        const auto &L = desc.layers[l];
        const auto &DL = dev_layers[l];
        uint8_t *stg = h_stage[stage_idx & (N_STAGE - 1)];
        const auto &mg = gm.shards[L.ffn_gate_exps.shard_idx];
        const auto &mu = gm.shards[L.ffn_up_exps.shard_idx];
        const auto &md = gm.shards[L.ffn_down_exps.shard_idx];

        const uint8_t *wg = nullptr, *wu = nullptr, *wd = nullptr;
        bool exp_dma_ok = false;
        expert_host_ptrs(l, e, wg, wu, wd, exp_dma_ok);
        if(exp_dma_ok && wg && wu && wd && !peer.holds(dst_gpu)) {
            void *dsts[3] = {dst_gpu, dst_gpu + DL.off_u, dst_gpu + DL.off_d};
            const void *srcs[3] = {wg, wu, wd};
            const size_t lens[3] = {DL.gate_exp_bytes, DL.up_exp_bytes, DL.down_exp_bytes};
            if (wizza::transport::copy_blobs_batched(dsts, srcs, lens, 3, streams.transfer) != cudaSuccess)
                upload_failed = true;
            return;
        }
        if (wg && wu && wd) {
            memcpy(stg, wg, DL.gate_exp_bytes);
            memcpy(stg+DL.off_u, wu, DL.up_exp_bytes);
            memcpy(stg+DL.off_d, wd, DL.down_exp_bytes);
        } else {
        mg.pread_exact(L.ffn_gate_exps.abs_offset + uint64_t(e) * DL.gate_exp_bytes, stg,           DL.gate_exp_bytes);
        mu.pread_exact(L.ffn_up_exps.abs_offset   + uint64_t(e) * DL.up_exp_bytes,   stg + DL.off_u, DL.up_exp_bytes);
        md.pread_exact(L.ffn_down_exps.abs_offset + uint64_t(e) * DL.down_exp_bytes, stg + DL.off_d, DL.down_exp_bytes);

        }
        const size_t bytes=DL.off_d+DL.down_exp_bytes;
        if(peer.holds(dst_gpu)) {
            if(cudaMemcpyAsync(peer.stage,stg,bytes,cudaMemcpyHostToDevice,streams.transfer)!=cudaSuccess ||
               cudaMemcpyPeerAsync(dst_gpu,peer.other,peer.stage,peer.home,bytes,streams.transfer)!=cudaSuccess)
                upload_failed=true;
            else obs.peer_bytes_transferred+=bytes;
        } else if(cudaMemcpyAsync(dst_gpu,stg,bytes,cudaMemcpyHostToDevice,streams.transfer)!=cudaSuccess) {
            upload_failed=true;
        }
    }

    // Exact STRP `expert-profile.bin` pre-warmer + persistent auto-learned profile support:
    // Header `<4sIIIII`: magic='STRP', ver=1, n_layers, n_experts, total, total
    // Followed by `pairs[total]` = `(uint16_t layer, uint16_t exp)` sorted HOTTEST -> COLDEST!
    bool load_strp_file(const std::string &path, std::vector<uint16_t> &pairs, bool &is_flat_seed) const {
        if (path.empty()) return false;
        FILE *f = fopen(path.c_str(), "rb");
        if (!f) return false;
        uint32_t hdr[6] = {};
        if (fread(hdr, 4, 6, f) != 6 || hdr[0] != 1347572819u ||
            int(hdr[2]) != desc.n_layers || int(hdr[3]) != desc.n_experts) {
            fclose(f);
            return false;
        }
        uint32_t total = hdr[4];
        if (total != uint32_t(desc.n_layers) * uint32_t(desc.n_experts)) {
            fclose(f);
            return false;
        }
        pairs.resize(size_t(total) * 2u);
        if (fread(pairs.data(), 2, pairs.size(), f) != pairs.size()) {
            pairs.clear();
            fclose(f);
            return false;
        }
        fclose(f);
        is_flat_seed = (total >= 8 &&
            pairs[0] == 0 && pairs[1] == 0 &&
            pairs[2] == 1 && pairs[3] == 0 &&
            pairs[4] == 2 && pairs[5] == 0 &&
            pairs[6] == 3 && pairs[7] == 0);
        return true;
    }

    void save_learned_profile() {
        if (learned_profile_path.empty() || routes.empty()) return;
        uint64_t total_obs = 0;
        for (uint32_t c : routes) total_obs += c;
        // Only persist after real generation (>= 40K expert route observations ~100+ tokens)
        // AND only when we didn't already boot from a rich ranked profile or have substantial new stats.
        if (total_obs < 40000ULL) return;
        if (real_profile_loaded && loaded_profile_pairs.size() == routes.size() * 2u) return;
        const size_t total = routes.size();
        std::vector<uint32_t> order(total);
        for (size_t i = 0; i < total; ++i) order[i] = uint32_t(i);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return routes[a] > routes[b];
        });
        std::vector<uint16_t> out_pairs(total * 2u);
        for (size_t i = 0; i < total; ++i) {
            out_pairs[i * 2 + 0] = uint16_t(order[i] / uint32_t(desc.n_experts));
            out_pairs[i * 2 + 1] = uint16_t(order[i] % uint32_t(desc.n_experts));
        }
        std::string tmp_path = learned_profile_path + ".tmp";
        FILE *f = fopen(tmp_path.c_str(), "wb");
        if (!f) return;
        uint32_t hdr[6] = {1347572819u, 1u, uint32_t(desc.n_layers), uint32_t(desc.n_experts), uint32_t(total), uint32_t(total)};
        bool ok = (fwrite(hdr, 4, 6, f) == 6) && (fwrite(out_pairs.data(), 2, out_pairs.size(), f) == out_pairs.size());
        fclose(f);
        if (ok) {
            remove(learned_profile_path.c_str());
            if (rename(tmp_path.c_str(), learned_profile_path.c_str()) == 0) {
                logger.logf("INFO", "Saved auto-learned STRP expert profile (%llu routes) -> %s",
                            (unsigned long long)total_obs, learned_profile_path.c_str());
            }
        } else {
            remove(tmp_path.c_str());
        }
    }

    void prewarm_expert_profile(const std::string &profile_path) {
        if (exp_slot_count == 0) return;
        std::vector<uint16_t> pairs;
        bool is_flat_seed = true;
        std::string used_path = profile_path;
        bool loaded_ok = load_strp_file(profile_path, pairs, is_flat_seed);
        // If provided profile is missing or a flat seed, prefer auto-learned ranked STRP profile!
        if ((!loaded_ok || is_flat_seed) && !learned_profile_path.empty()) {
            std::vector<uint16_t> lp;
            bool lp_flat = true;
            if (load_strp_file(learned_profile_path, lp, lp_flat) && !lp_flat) {
                pairs = std::move(lp);
                is_flat_seed = false;
                used_path = learned_profile_path;
                loaded_ok = true;
            }
        }
        if (!loaded_ok) return;
        const size_t total = pairs.size() / 2u;
        loaded_profile_pairs = pairs;
        real_profile_loaded = !is_flat_seed;
        size_t warmed = 0;
        for (size_t i = 0; i < total && exp_slots_used < exp_slot_count; ++i) {
            int l = int(pairs[i * 2 + 0]);
            int e = int(pairs[i * 2 + 1]);
            if (l < 0 || l >= desc.n_layers || e < 0 || e >= desc.n_experts) continue;
            int flat = l * desc.n_experts + e;
            if (h_exp_to_slot[flat] >= 0) continue;

            int slot = acquire_slot_for(dev_layers[l].total_exp_bytes, false, 0);
            if (slot < 0) continue;
            uint8_t *dst_gpu = pool_slots[slot];
            int buf = static_cast<int>(warmed & (N_STAGE - 1));
            cudaEventSynchronize(h_stage_done[buf]);
            stage_expert_async(l, e, dst_gpu, buf); ++copies; bytes_promoted+=dev_layers[l].total_exp_bytes;
            cudaEventRecord(h_stage_done[buf], streams.transfer);

            h_slot_ptr[flat] = dst_gpu;
            h_exp_to_slot[flat] = slot;
            h_slot_to_exp[slot] = flat;
            h_exp_freq[flat] = is_flat_seed
                ? 1u
                : static_cast<uint32_t>(1u + 5u * (exp_slot_count - std::min(warmed, exp_slot_count - 1)) / exp_slot_count);
            ++warmed;
        }
        cudaStreamSynchronize(streams.transfer);
        cudaMemcpy(d_slot_ptr, h_slot_ptr.data(), h_slot_ptr.size() * sizeof(const uint8_t *), cudaMemcpyHostToDevice);
        logger.logf("INFO", "Pre-warmed %zu/%zu VRAM expert slots from %s STRP profile %s",
                    warmed, exp_slot_count, is_flat_seed ? "flat-seed" : "ranked", used_path.c_str());
    }

    // End-of-step LFU promotion: fills empty slots immediately on prefill/early tokens,
    // and once full ONLY swaps if candidate frequency strongly beats a sampled resident slot (zero thrashing!).
    void flush_promotions_vec(std::vector<int> &queue, int max_promos, bool async_overlap = false) {
        if (queue.empty() || exp_slot_count == 0 || max_promos <= 0) {
            queue.clear();
            return;
        }
        // Prioritize the hottest eligible miss rather than the first layer.
        if(exact_lfu) {
            std::sort(queue.begin(),queue.end());
            queue.erase(std::unique(queue.begin(),queue.end()),queue.end());
            if(exp_slot_count==exp_slots_used && !slot_cap.empty()) {
                victims.reset();
                victim_plan=true;
                layer_lfu.init(desc.n_layers, desc.n_experts, exp_slot_count);
                for(size_t i=0;i<exp_slot_count;++i) {
                    int id=h_slot_to_exp[i];
                    if(id>=0) layer_lfu.on_insert(id);
                }
                for(size_t i=0;i<exp_slot_count;++i) {
                    int id=h_slot_to_exp[i];
                    if(id<0 || (slot_cap[i]<exp_slot_stride && slot_cap[i]!=small_slot_stride)) {
                        victim_plan=false;
                        break;
                    }
                    victims.add(int(i),foresight_swap.shield_freq(id,layer_lfu.effective_freq(id,h_exp_freq[id])),slot_cap[i]<exp_slot_stride);
                }
                if(victim_plan) victims.ready();
            }
        }
        if (queue.size()>1 && (exp_slots_used==exp_slot_count || max_promos<=32))
            std::stable_sort(queue.begin(),queue.end(),
                [&](int a,int b){return h_exp_freq[a]>h_exp_freq[b];});
        int promoted = 0;
        for (int flat : queue) {
            if (promoted >= max_promos) break;
            if (h_slot_ptr[flat] != nullptr) continue; // already promoted!

            int l = flat / desc.n_experts;
            int e = flat % desc.n_experts;
            int slot = acquire_slot_for(dev_layers[l].total_exp_bytes, true, h_exp_freq[flat]);
            if (slot < 0) continue;
            uint8_t *dst_gpu = pool_slots[slot];
            int buf = promoted & (N_STAGE - 1);
            cudaEventSynchronize(h_stage_done[buf]);
            stage_expert_async(l, e, dst_gpu, buf); ++copies; bytes_promoted+=dev_layers[l].total_exp_bytes;
            cudaEventRecord(h_stage_done[buf], streams.transfer);

            h_slot_ptr[flat] = dst_gpu;
            h_exp_to_slot[flat] = slot;
            h_slot_to_exp[slot] = flat;
            foresight_swap.note_admit(flat);
            obs.staged_host_bytes += dev_layers[l].off_d + dev_layers[l].down_exp_bytes;
            ++promoted;
        }
        victim_plan=false;
        if (promoted > 0) {
            if (async_overlap && h_slot_ptr_pin && promo_done) {
                if (promo_pending) cudaEventSynchronize(promo_done);
                memcpy(h_slot_ptr_pin, h_slot_ptr.data(), h_slot_ptr.size() * sizeof(void *));
                if(cudaMemcpyAsync(d_slot_ptr,h_slot_ptr_pin,h_slot_ptr.size()*sizeof(void *),
                                   cudaMemcpyHostToDevice,streams.transfer)!=cudaSuccess ||
                   cudaEventRecord(promo_done,streams.transfer)!=cudaSuccess) upload_failed=true;
                promo_pending = true;
                promo_pending_host = true;
                split_table_dirty = false;
            } else {
                cudaMemcpyAsync(d_slot_ptr,h_slot_ptr.data(),h_slot_ptr.size()*sizeof(void*),cudaMemcpyHostToDevice,streams.transfer);
                cudaStreamSynchronize(streams.transfer);
                promo_pending = false;
                promo_pending_host = false;
                split_table_dirty = false;
            }
        }
        queue.clear();
    }
    void ensure_full_logits() {
        if (!bp_head.ready || logits_valid || last_logit_rows <= 0 || !d_lm_acts) return;
        bp_head.full_gemv(last_logit_rows, d_lm_acts, act_stride, d_logits, desc.vocab_size, streams.compute);
        logits_valid = true;
    }

    void append_post_prefill_refill(std::vector<int> &dst, int max_add) {
        if (max_add <= 0 || exp_slots_used >= exp_slot_count || post_prefill_cursor >= post_prefill_refill.size()) {
            if (exp_slots_used >= exp_slot_count) { post_prefill_refill.clear(); post_prefill_cursor = 0; }
            return;
        }
        int added = 0;
        const size_t avail = exp_slot_count - exp_slots_used;
        const int cap = std::min(max_add, int(avail));
        while (post_prefill_cursor < post_prefill_refill.size() && added < cap) {
            int flat = post_prefill_refill[post_prefill_cursor++];
            if (flat >= 0 && size_t(flat) < h_slot_ptr.size() && h_slot_ptr[flat] == nullptr) {
                dst.push_back(flat);
                ++added;
            }
        }
        if (post_prefill_cursor >= post_prefill_refill.size()) {
            post_prefill_refill.clear();
            post_prefill_cursor = 0;
        }
    }

    void flush_promotions(int max_promos, bool async_overlap = false) {
        flush_promotions_vec(pending_promos, max_promos, async_overlap);
    }

    bool open(const std::string &pack_dir, const std::string &gguf_path, int req_ctx,
              const std::string &profile_path, const std::string &log_dir, std::string &err) {
        auto t0 = std::chrono::steady_clock::now();
        if (!gm.load(gguf_path, true)) { err = gm.last_error; return false; }
        if (!desc.parse(gm, err)) return false;

        family_name = (desc.n_layers >= 48) ? "flashnext" : "qwen4";
        logger.init(log_dir, family_name.c_str());
        const char *shape_env = std::getenv("WIZZA_Q4_GEOMETRY");
        kernel_shape = geometry::resolve(desc, !shape_env || std::strcmp(shape_env, "0") != 0);
        logger.logf("INFO", "Wizza geometry=%s trunk=%d H=%d experts=%d top=%d nextn=%d",
                    geometry::name(kernel_shape),desc.n_layers,desc.H,desc.n_experts,desc.n_used,desc.n_nextn);

        if (!pack_dir.empty()) {
            std::string perr;
            if (pack.load(pack_dir, perr)) {
                pack_active = true;
            } else {
                logger.logf("WARN", "AutoPack '%s' skipped (%s); falling back to direct GGUF",
                            pack_dir.c_str(), perr.c_str());
            }
        }

        if (const char *ev = getenv("WIZZA_CPU_OVERLAP")) {
            if (ev[0] == '0') cpu_overlap_enabled = false;
        }
        if (const char *ev = getenv("WIZZA_DF2_TAP")) {
            if (ev[0] >= '0' && ev[0] <= '2' && ev[1] == 0) tap_override = ev[0] - '0';
        }

        if (cudaSetDevice(device_ord) != cudaSuccess) { err = "cudaSetDevice failed"; return false; }
        if (streams.init(device_ord) != WIZZA_OK) { err = "StreamSet init failed"; return false; }

        max_ctx = (req_ctx > 0) ? std::min(req_ctx, desc.max_ctx_model) : 65536;
        max_ctx = ((max_ctx + desc.idx_compress - 1) / desc.idx_compress) * desc.idx_compress;

        model_fp = 14695981039346656037ULL;
        for (const auto &s : gm.shards) {
            model_fp ^= s.size;
            model_fp *= 1099511628211ULL;
        }
        {
            char fp_hex[32];
            snprintf(fp_hex, sizeof(fp_hex), "%016llx", (unsigned long long)model_fp);
            std::string ep_dir = log_dir + "/expert-profiles";
#ifdef _WIN32
            CreateDirectoryA(log_dir.c_str(), nullptr);
            CreateDirectoryA(ep_dir.c_str(), nullptr);
#else
            mkdir(log_dir.c_str(), 0755);
            mkdir(ep_dir.c_str(), 0755);
#endif
            learned_profile_path = ep_dir + "/" + family_name + "_" + fp_hex + ".strp";
        }

        // 1. Measure resident dense weight bytes accurately (AutoPack dense.bin + external GGUF views!)
        size_t gpu_dense=pack_active ? hc_layout.layout(pack) : 0;
        size_t dense_bytes=mem::align_up(gpu_dense);
        auto add_dense = [&](const std::string &nm, const TensorSlice &ts, bool as_f32) {
            size_t b = extra_dense_bytes(nm, ts, as_f32);
            if (b > 0) dense_bytes = mem::align_up(dense_bytes) + b;
        };

        add_dense("output_hc_norm.weight", desc.output_hc_norm, true);
        add_dense("output_hc_down.weight", desc.output_hc_down, false);
        add_dense("output_hc_up.weight",   desc.output_hc_up,   false);
        add_dense("output.weight",         desc.output_weight,  false);

        dev_layers.resize(desc.n_layers);
        max_exp_bytes = 0;
        for (int l = 0; l < desc.n_layers; ++l) {
            const auto &L = desc.layers[l];
            auto &DL = dev_layers[l];
            std::string p = "blk." + std::to_string(l) + ".";
            DL.is_gdn = L.is_gdn;
            DL.has_ple = L.has_ple;
            add_dense(p + "hc_attn_norm.weight",   L.hc_attn_norm,   true);
            add_dense(p + "hc_attn_down.weight",   L.hc_attn_down,   false);
            add_dense(p + "hc_attn_up.weight",     L.hc_attn_up,     false);
            add_dense(p + "hc_attn_inject.weight", L.hc_attn_inject, false);
            add_dense(p + "hc_ffn_norm.weight",    L.hc_ffn_norm,    true);
            add_dense(p + "hc_ffn_down.weight",    L.hc_ffn_down,    false);
            add_dense(p + "hc_ffn_up.weight",      L.hc_ffn_up,      false);
            add_dense(p + "hc_ffn_inject.weight",  L.hc_ffn_inject,  false);
            if (L.has_ple) {
                add_dense(p + "ple_key.weight",        L.ple_key,        false);
                add_dense(p + "ple_value.weight",      L.ple_value,      false);
                add_dense(p + "ple_norm_key.weight",   L.ple_norm_key,   true);
                add_dense(p + "ple_norm_query.weight", L.ple_norm_query, true);
                add_dense(p + "ple_norm_conv.weight",  L.ple_norm_conv,  true);
                add_dense(p + "ple_conv1d.weight",     L.ple_conv1d,     true);
            }
            if (L.is_gdn) {
                add_dense(p + "attn_qkv.weight",    L.attn_qkv,    false);
                add_dense(p + "attn_gate.weight",   L.attn_gate,   false);
                add_dense(p + "ssm_beta.weight",    L.ssm_beta,    false);
                add_dense(p + "ssm_alpha.weight",   L.ssm_alpha,   false);
                add_dense(p + "ssm_out.weight",     L.ssm_out,     false);
                add_dense(p + "ssm_a",              L.ssm_a,       true);
                add_dense(p + "ssm_dt.bias",        L.ssm_dt_bias, true);
                add_dense(p + "ssm_conv1d.weight",  L.ssm_conv1d,  true);
                add_dense(p + "ssm_norm.weight",    L.ssm_norm,    true);
            } else {
                add_dense(p + "attn_q.weight",          L.attn_q,      false);
                add_dense(p + "attn_k.weight",          L.attn_k,      false);
                add_dense(p + "attn_v.weight",          L.attn_v,      false);
                add_dense(p + "attn_output.weight",     L.attn_output, false);
                add_dense(p + "attn_q_norm.weight",     L.attn_q_norm, true);
                add_dense(p + "attn_k_norm.weight",     L.attn_k_norm, true);
                add_dense(p + "indexer.q_proj.weight",  L.idx_q_proj,  false);
                add_dense(p + "indexer.k_proj.weight",  L.idx_k_proj,  false);
                add_dense(p + "indexer.q_norm.weight",  L.idx_q_norm,  true);
                add_dense(p + "indexer.k_norm.weight",  L.idx_k_norm,  true);
            }
            add_dense(p + "ffn_gate_inp.weight",       L.ffn_gate_inp,       false);
            add_dense(p + "ffn_gate_inp_shexp.weight", L.ffn_gate_inp_shexp, false);
            add_dense(p + "ffn_gate_shexp.weight",     L.ffn_gate_shexp,     false);
            add_dense(p + "ffn_up_shexp.weight",       L.ffn_up_shexp,       false);
            add_dense(p + "ffn_down_shexp.weight",     L.ffn_down_shexp,     false);

            DL.gate_ty = L.ffn_gate_exps.type_id;
            DL.up_ty   = L.ffn_up_exps.type_id;
            DL.down_ty = L.ffn_down_exps.type_id;
            DL.gate_exp_bytes = static_cast<size_t>(L.ffn_gate_exps.nbytes / uint64_t(desc.n_experts));
            DL.up_exp_bytes   = static_cast<size_t>(L.ffn_up_exps.nbytes   / uint64_t(desc.n_experts));
            DL.down_exp_bytes = static_cast<size_t>(L.ffn_down_exps.nbytes / uint64_t(desc.n_experts));
            DL.gate_row_b     = static_cast<size_t>(loader::row_bytes(DL.gate_ty, desc.H));
            DL.up_row_b       = static_cast<size_t>(loader::row_bytes(DL.up_ty,   desc.H));
            DL.down_row_b     = static_cast<size_t>(loader::row_bytes(DL.down_ty, desc.moe_ffn));
            DL.off_u = mem::align_up(DL.gate_exp_bytes, 64);
            DL.off_d = mem::align_up(DL.off_u + DL.up_exp_bytes, 64);
            DL.total_exp_bytes = mem::align_up(DL.off_d + DL.down_exp_bytes, 64);
            if (DL.total_exp_bytes > max_exp_bytes) max_exp_bytes = DL.total_exp_bytes;

            const auto &mg = gm.shards[L.ffn_gate_exps.shard_idx];
            const auto &mu = gm.shards[L.ffn_up_exps.shard_idx];
            const auto &md = gm.shards[L.ffn_down_exps.shard_idx];
            DL.host_gate_base = mg.mapped ? (mg.mapped + L.ffn_gate_exps.abs_offset) : nullptr;
            DL.host_up_base   = mu.mapped ? (mu.mapped + L.ffn_up_exps.abs_offset)   : nullptr;
            DL.host_down_base = md.mapped ? (md.mapped + L.ffn_down_exps.abs_offset) : nullptr;
        }
        dense_bytes += (4u << 20);

        if (weight_arena.init(device_ord, dense_bytes) != WIZZA_OK) {
            err = "OOM allocating GPU resident weight arena (" + std::to_string(dense_bytes >> 20) + " MiB)";
            return false;
        }

        // Single-shot upload of entire AutoPack `dense.bin` (~40ms at 18 GB/s!)
        if (pack_active && pack.pool_bytes > 0) {
            d_pack_dense_base = static_cast<uint8_t *>(weight_arena.alloc(gpu_dense));
            if (!d_pack_dense_base) { err = "Failed allocating AutoPack dense.bin in weight_arena"; return false; }
            if(!hc_layout.upload(d_pack_dense_base,pack.dense_file.mapped,pack.pool_bytes)) {err="Dense upload failed";return false;}
            if(hc_layout.bytes) logger.logf("INFO","HC Q8_0 active, saved %zu MiB",(size_t(pack.pool_bytes)-gpu_dense)>>20);
        }

        // Bind global & per-layer dense weights
        d_out_hc_norm = bind_f32("output_hc_norm.weight", desc.output_hc_norm);
        d_out_hc_down = bind_dense("output_hc_down.weight", desc.output_hc_down, ty_out_hc_down);
        d_out_hc_up   = bind_dense("output_hc_up.weight",   desc.output_hc_up,   ty_out_hc_up);
        d_lm_head     = bind_dense("output.weight",         desc.output_weight,  ty_lm_head);

        for (int l = 0; l < desc.n_layers; ++l) {
            const auto &L = desc.layers[l];
            auto &DL = dev_layers[l];
            std::string p = "blk." + std::to_string(l) + ".";
            DL.hc_attn_norm   = bind_f32(p + "hc_attn_norm.weight", L.hc_attn_norm);
            DL.hc_attn_down   = bind_dense(p + "hc_attn_down.weight",   L.hc_attn_down,   DL.ty_hc_attn_down);
            DL.hc_attn_up     = bind_dense(p + "hc_attn_up.weight",     L.hc_attn_up,     DL.ty_hc_attn_up);
            DL.hc_attn_inject = bind_dense(p + "hc_attn_inject.weight", L.hc_attn_inject, DL.ty_hc_attn_inject);
            DL.hc_ffn_norm    = bind_f32(p + "hc_ffn_norm.weight", L.hc_ffn_norm);
            DL.hc_ffn_down    = bind_dense(p + "hc_ffn_down.weight",    L.hc_ffn_down,    DL.ty_hc_ffn_down);
            DL.hc_ffn_up      = bind_dense(p + "hc_ffn_up.weight",      L.hc_ffn_up,      DL.ty_hc_ffn_up);
            DL.hc_ffn_inject  = bind_dense(p + "hc_ffn_inject.weight",  L.hc_ffn_inject,  DL.ty_hc_ffn_inject);
            if (L.has_ple) {
                DL.ple_key        = bind_dense(p + "ple_key.weight",   L.ple_key,   DL.ty_ple_key);
                DL.ple_value      = bind_dense(p + "ple_value.weight", L.ple_value, DL.ty_ple_value);
                DL.ple_norm_key   = bind_f32(p + "ple_norm_key.weight",   L.ple_norm_key);
                DL.ple_norm_query = bind_f32(p + "ple_norm_query.weight", L.ple_norm_query);
                DL.ple_norm_conv  = bind_f32(p + "ple_norm_conv.weight",  L.ple_norm_conv);
                DL.ple_conv1d     = bind_f32(p + "ple_conv1d.weight",     L.ple_conv1d);
            }
            if (L.is_gdn) {
                DL.attn_qkv    = bind_dense(p + "attn_qkv.weight",  L.attn_qkv,  DL.ty_attn_qkv);
                DL.attn_gate   = bind_dense(p + "attn_gate.weight", L.attn_gate, DL.ty_attn_gate);
                DL.ssm_beta    = bind_dense(p + "ssm_beta.weight",  L.ssm_beta,  DL.ty_ssm_beta);
                DL.ssm_alpha   = bind_dense(p + "ssm_alpha.weight", L.ssm_alpha, DL.ty_ssm_alpha);
                DL.ssm_out     = bind_dense(p + "ssm_out.weight",   L.ssm_out,   DL.ty_ssm_out);
                DL.ssm_a       = bind_f32(p + "ssm_a",             L.ssm_a);
                DL.ssm_dt_bias = bind_f32(p + "ssm_dt.bias",       L.ssm_dt_bias);
                DL.ssm_conv1d  = bind_f32(p + "ssm_conv1d.weight", L.ssm_conv1d);
                DL.ssm_norm    = bind_f32(p + "ssm_norm.weight",   L.ssm_norm);
            } else {
                DL.attn_q      = bind_dense(p + "attn_q.weight",         L.attn_q,      DL.ty_attn_q);
                DL.attn_k      = bind_dense(p + "attn_k.weight",         L.attn_k,      DL.ty_attn_k);
                DL.attn_v      = bind_dense(p + "attn_v.weight",         L.attn_v,      DL.ty_attn_v);
                DL.attn_output = bind_dense(p + "attn_output.weight",    L.attn_output, DL.ty_attn_output);
                DL.attn_q_norm = bind_f32(p + "attn_q_norm.weight", L.attn_q_norm);
                DL.attn_k_norm = bind_f32(p + "attn_k_norm.weight", L.attn_k_norm);
                DL.idx_q_proj  = bind_dense(p + "indexer.q_proj.weight", L.idx_q_proj,  DL.ty_idx_q_proj);
                DL.idx_k_proj  = bind_dense(p + "indexer.k_proj.weight", L.idx_k_proj,  DL.ty_idx_k_proj);
                DL.idx_q_norm  = bind_f32(p + "indexer.q_norm.weight", L.idx_q_norm);
                DL.idx_k_norm  = bind_f32(p + "indexer.k_norm.weight", L.idx_k_norm);
            }
            DL.ffn_gate_inp       = bind_dense(p + "ffn_gate_inp.weight",       L.ffn_gate_inp,       DL.ty_ffn_gate_inp);
            DL.ffn_gate_inp_shexp = bind_dense(p + "ffn_gate_inp_shexp.weight", L.ffn_gate_inp_shexp, DL.ty_ffn_gate_inp_shexp);
            DL.ffn_gate_shexp     = bind_dense(p + "ffn_gate_shexp.weight",     L.ffn_gate_shexp,     DL.ty_ffn_gate_shexp);
            DL.ffn_up_shexp       = bind_dense(p + "ffn_up_shexp.weight",       L.ffn_up_shexp,       DL.ty_ffn_up_shexp);
            DL.ffn_down_shexp     = bind_dense(p + "ffn_down_shexp.weight",     L.ffn_down_shexp,     DL.ty_ffn_down_shexp);
        }

        // 2. Allocate KV Cache, Recurrent State & Scratch Buffers
        const int HC_DIM = desc.hc_count * desc.H;
        const int conv_dim = 2 * desc.ssm_n_kh * desc.ssm_head_d + desc.ssm_inner;
        const int q_stride = desc.attn_n_heads * desc.attn_head_d;
        const int kv_stride = desc.attn_n_kv * desc.attn_head_d;
        // Wizza Core v4: Automatically enable compact INT8 KV on <= 16 GiB cards (or when FP16 KV
        // exceeds 1/8 of free VRAM) to free 300-400 MiB for permanent expert cache slots!
        // Override with WIZZA_Q4_KV=fp16 or WIZZA_Q4_KV=int8 if explicitly needed.
        const char *kv_policy = getenv("WIZZA_Q4_KV");
        if (desc.attn_head_d % 32 == 0) {
            size_t free_kv = 0, total_kv = 0;
            bool got_mem = (cudaMemGetInfo(&free_kv, &total_kv) == cudaSuccess);
            const size_t full = size_t(4) * desc.n_qsa_layers * max_ctx * kv_stride;
            if (kv_policy) {
                compact_kv = !strcmp(kv_policy, "int8") ||
                    (!strcmp(kv_policy, "auto-int8") && got_mem && full >= free_kv / 8);
            } else {
                compact_kv = got_mem && (total_kv <= (18ULL << 30) || full >= free_kv / 6);
            }
        }
        kv_units=compact_kv?size_t(kv_stride/32)*18:size_t(kv_stride);
        logger.logf("INFO","Target KV %s, %zu MiB at %d tokens",
            compact_kv?"INT8 (auto-compact)":"FP16",size_t(4)*desc.n_qsa_layers*max_ctx*kv_units>>20,max_ctx);

        const int idx_max_g = max_ctx / desc.idx_compress;
        const int exp_slots_buf = MAX_B * std::max(10, desc.n_used); // up to 80 slots for fused M=1..8 batch hits!
        const size_t total_exps = size_t(desc.n_layers) * size_t(desc.n_experts);
        act_stride = std::max({HC_DIM, q_stride, desc.ssm_inner, desc.moe_ffn, desc.sh_ffn}) / 32;

        size_t state_kv_bytes = 0;
        auto add_sz = [&](size_t b) { state_kv_bytes = mem::align_up(state_kv_bytes) + mem::align_up(b); };
        add_sz(size_t(9) * HC_DIM * sizeof(float));
        add_sz(size_t(desc.n_gdn_layers) * desc.ssm_n_vh * desc.ssm_head_d * desc.ssm_head_d * sizeof(float));
        add_sz(size_t(desc.n_gdn_layers) * 3 * conv_dim * sizeof(float));
        add_sz(size_t(desc.n_qsa_layers) * max_ctx * kv_units * sizeof(half));
        add_sz(size_t(desc.n_qsa_layers) * max_ctx * kv_units * sizeof(half));
        add_sz(size_t(desc.n_qsa_layers) * idx_max_g * desc.idx_head_d * sizeof(half));
        add_sz(size_t(desc.n_qsa_layers) * desc.idx_compress * desc.idx_head_d * sizeof(float));

        add_sz(sizeof(RouteBatch));
        add_sz(total_exps * sizeof(const uint8_t *)); // d_slot_ptr
        add_sz(size_t(MAX_B) * desc.H * 4);           // d_emb
        add_sz(size_t(MAX_B) * HC_DIM * 4);           // d_H
        add_sz(size_t(MAX_B) * HC_DIM * 4);           // d_hn
        add_sz(size_t(MAX_B) * desc.hc_lowrank * 4);  // d_hc_down
        add_sz(size_t(MAX_B) * HC_DIM * 4);           // d_hc_up
        add_sz(size_t(MAX_B) * desc.hc_count * 4);    // d_hc_inj
        add_sz(size_t(MAX_B) * desc.H * 4);           // d_h_in
        add_sz(size_t(MAX_B) * desc.H * 4);           // d_sub_out
        add_sz(size_t(MAX_B) * desc.H * 4);           // d_cpu_out
        add_sz(size_t(MAX_B) * 4);                    // d_sh_gate_s
        add_sz(size_t(MAX_B) * desc.H * 4);           // d_ple_emb
        add_sz(size_t(MAX_B) * HC_DIM * 4);           // d_ple_k
        add_sz(size_t(MAX_B) * desc.H * 4);           // d_ple_v
        add_sz(size_t(MAX_B) * HC_DIM * 4);           // d_ple_q
        add_sz(size_t(MAX_B) * HC_DIM * 4);           // d_ple_gv
        add_sz(size_t(MAX_B) * HC_DIM * 4);           // d_ple_gvn
        add_sz(size_t(MAX_B) * std::max(conv_dim, q_stride * 2) * 4);
        add_sz(size_t(MAX_B) * std::max(desc.ssm_inner, q_stride) * 4);
        add_sz(size_t(MAX_B) * desc.ssm_n_vh * 4);
        add_sz(size_t(MAX_B) * desc.ssm_n_vh * 4);
        add_sz(size_t(MAX_B) * desc.ssm_inner * 4);
        add_sz(size_t(MAX_B) * q_stride * 4);
        add_sz(size_t(MAX_B) * q_stride * 4);
        add_sz(size_t(MAX_B) * kv_stride * 4);
        add_sz(size_t(MAX_B) * kv_stride * 4);
        add_sz(size_t(MAX_B) * q_stride * 4);
        add_sz(size_t(MAX_B) * desc.idx_n_heads * desc.idx_head_d * 4);
        add_sz(size_t(MAX_B) * desc.idx_head_d * 4);
        add_sz(size_t(MAX_B) * idx_max_g * 4);
        add_sz(size_t(MAX_B) * 512 * 4);
        add_sz(size_t(MAX_B) * desc.n_experts * 4);
        add_sz(size_t(MAX_B) * desc.n_used * 4);
        add_sz(size_t(MAX_B) * desc.n_used * 4);
        add_sz(size_t(MAX_B) * desc.sh_ffn * 4);
        add_sz(size_t(MAX_B) * desc.sh_ffn * 4);
        add_sz(size_t(MAX_B) * desc.H * 4);
        add_sz(size_t(MAX_B) * desc.H * 4);
        add_sz(size_t(exp_slots_buf) * desc.moe_ffn * 4);
        add_sz(size_t(exp_slots_buf) * desc.moe_ffn * 4);
        add_sz(size_t(MAX_B) * desc.H * 4);
        add_sz(size_t(MAX_B) * desc.vocab_size * 4);
        add_sz(size_t(MAX_B) * 4);
        add_sz(size_t(desc.vocab_size) * sizeof(int));
        add_sz(size_t(MAX_B) * 64 * 4);
        add_sz(size_t(MAX_B) * 64 * 4);
        add_sz(size_t(MAX_B) * act_stride * sizeof(quant::QAct32));
        add_sz(size_t(MAX_B) * act_stride * sizeof(quant::QAct32)); // d_lm_acts (persistent for lazy BitplaneHead full_gemv)
        add_sz(size_t(exp_slots_buf + (enable_fork ? MAX_B : 0)) * act_stride * sizeof(quant::QAct32));
        add_sz(size_t(exp_slots_buf) * sizeof(GpuHitDesc));
        add_sz(size_t(N_SPLIT_DEV) * sizeof(GpuHitDesc));
        add_sz(size_t(MAX_B) * 4);
        add_sz(size_t(MAX_B) * 4);
        for (int b = 0; b < N_SPLIT_DEV; ++b) add_sz(max_exp_bytes);
        state_kv_bytes += (4u << 20);

        if (scratch_arena.init(device_ord, state_kv_bytes) != WIZZA_OK) {
            err = "OOM allocating GPU KV + State + Scratch arena (" + std::to_string(state_kv_bytes >> 20) + " MiB)";
            return false;
        }

        auto alloc_f = [&](size_t cnt) { return static_cast<float *>(scratch_arena.alloc(cnt * sizeof(float))); };
        auto alloc_h = [&](size_t cnt) { return static_cast<half *>(scratch_arena.alloc(cnt * sizeof(half))); };
        auto alloc_i = [&](size_t cnt) { return static_cast<int *>(scratch_arena.alloc(cnt * sizeof(int))); };

        d_ple_conv_hist = alloc_f(size_t(9) * HC_DIM);
        d_gdn_S         = alloc_f(size_t(desc.n_gdn_layers) * desc.ssm_n_vh * desc.ssm_head_d * desc.ssm_head_d);
        d_gdn_conv      = alloc_f(size_t(desc.n_gdn_layers) * 3 * conv_dim);
        d_qsa_k         = alloc_h(size_t(desc.n_qsa_layers) * max_ctx * kv_units);
        d_qsa_v         = alloc_h(size_t(desc.n_qsa_layers) * max_ctx * kv_units);
        d_idx_ck        = alloc_h(size_t(desc.n_qsa_layers) * idx_max_g * desc.idx_head_d);
        d_idx_tail      = alloc_f(size_t(desc.n_qsa_layers) * desc.idx_compress * desc.idx_head_d);

        d_slot_ptr      = static_cast<const uint8_t **>(scratch_arena.alloc(total_exps * sizeof(const uint8_t *)));
        d_emb           = alloc_f(size_t(MAX_B) * desc.H);
        d_H             = alloc_f(size_t(MAX_B) * HC_DIM);
        d_hn            = alloc_f(size_t(MAX_B) * HC_DIM);
        d_hc_down       = alloc_f(size_t(MAX_B) * desc.hc_lowrank);
        d_hc_up         = alloc_f(size_t(MAX_B) * HC_DIM);
        d_hc_inj        = alloc_f(size_t(MAX_B) * desc.hc_count);
        device_routes = static_cast<RouteBatch *>(scratch_arena.alloc(sizeof(RouteBatch)+size_t(MAX_B)*desc.H*sizeof(float)));
        if(!device_routes) { err="No device route staging"; return false; }
        d_h_in=reinterpret_cast<float *>(device_routes+1);
        d_sub_out       = alloc_f(size_t(MAX_B) * desc.H);
        d_cpu_out       = alloc_f(size_t(MAX_B) * desc.H);
        d_sh_gate_s     = alloc_f(MAX_B);
        d_ple_emb       = alloc_f(size_t(MAX_B) * desc.H);
        d_ple_k         = alloc_f(size_t(MAX_B) * HC_DIM);
        d_ple_v         = alloc_f(size_t(MAX_B) * desc.H);
        d_ple_q         = alloc_f(size_t(MAX_B) * HC_DIM);
        d_ple_gv        = alloc_f(size_t(MAX_B) * HC_DIM);
        d_ple_gvn       = alloc_f(size_t(MAX_B) * HC_DIM);
        d_qkv           = alloc_f(size_t(MAX_B) * std::max(conv_dim, q_stride * 2));
        d_z             = alloc_f(size_t(MAX_B) * std::max(desc.ssm_inner, q_stride));
        d_alpha         = alloc_f(size_t(MAX_B) * desc.ssm_n_vh);
        d_beta          = alloc_f(size_t(MAX_B) * desc.ssm_n_vh);
        d_gdn_o         = alloc_f(size_t(MAX_B) * desc.ssm_inner);
        d_qsa_q         = alloc_f(size_t(MAX_B) * q_stride);
        d_qsa_g         = alloc_f(size_t(MAX_B) * q_stride);
        d_qsa_k_in      = alloc_f(size_t(MAX_B) * kv_stride);
        d_qsa_v_in      = alloc_f(size_t(MAX_B) * kv_stride);
        d_qsa_o         = alloc_f(size_t(MAX_B) * q_stride);
        d_idx_q         = alloc_f(size_t(MAX_B) * desc.idx_n_heads * desc.idx_head_d);
        d_idx_k         = alloc_f(size_t(MAX_B) * desc.idx_head_d);
        d_idx_scores    = alloc_f(size_t(MAX_B) * idx_max_g);
        d_idx_sel       = alloc_i(size_t(MAX_B) * 512);
        d_router_logits = alloc_f(size_t(MAX_B) * desc.n_experts);
        d_router_ids=device_routes->ids;
        d_router_wts=device_routes->weights;
        d_sh_gate       = alloc_f(size_t(MAX_B) * desc.sh_ffn);
        d_sh_up         = alloc_f(size_t(MAX_B) * desc.sh_ffn);
        d_sh_out        = alloc_f(size_t(MAX_B) * desc.H);
        d_exp_x         = alloc_f(size_t(MAX_B) * desc.H);
        d_exp_gate      = alloc_f(size_t(exp_slots_buf) * desc.moe_ffn);
        d_exp_up        = alloc_f(size_t(exp_slots_buf) * desc.moe_ffn);
        d_exp_out       = alloc_f(size_t(MAX_B) * desc.H);
        d_logits        = alloc_f(size_t(MAX_B) * desc.vocab_size);
        d_argmax        = alloc_i(MAX_B);
        d_counts = alloc_i(desc.vocab_size);
        d_graph_pos = alloc_i(1);
        draft_pos_storage=alloc_i(1);
        initial_gdn = d_gdn_S;
        const char *local=getenv("WIZZA_Q4_GDN_LOCAL");
        register_gdn=desc.ssm_head_d==128 && (!local || atoi(local)!=0);
        d_topk_ids      = alloc_i(size_t(MAX_B) * 64);
        d_topk_vals     = alloc_f(size_t(MAX_B) * 64);
        d_act           = static_cast<quant::QAct32 *>(scratch_arena.alloc(size_t(MAX_B) * act_stride * sizeof(quant::QAct32)));
        d_lm_acts       = static_cast<quant::QAct32 *>(scratch_arena.alloc(size_t(MAX_B) * act_stride * sizeof(quant::QAct32)));
        d_act_ffn       = static_cast<quant::QAct32 *>(scratch_arena.alloc(size_t(exp_slots_buf + (enable_fork ? MAX_B : 0)) * act_stride * sizeof(quant::QAct32)));
        d_gpu_hits      = static_cast<GpuHitDesc *>(scratch_arena.alloc(size_t(exp_slots_buf) * sizeof(GpuHitDesc)));
        d_split_hits    = static_cast<GpuHitDesc *>(scratch_arena.alloc(size_t(N_SPLIT_DEV) * sizeof(GpuHitDesc)));
        d_gather_rows   = alloc_i(MAX_B);
        d_gather_wts    = alloc_f(MAX_B);
        for (int b = 0; b < N_SPLIT_DEV; ++b) {
            d_stage_fallback[b] = static_cast<uint8_t *>(scratch_arena.alloc(max_exp_bytes));
        }
        for (int b = 0; b < N_STAGE; ++b) {
            cudaEventCreateWithFlags(&h_stage_done[b], cudaEventDisableTiming);
        }
        // Optional scratch after required allocations. Fall back to one CTA
        // if the arena cannot cover all rows with a full top-64.
        d_tile_ids=alloc_i(size_t(MAX_B)*VOCAB_SHARDS*64);
        d_tile_scores=alloc_f(size_t(MAX_B)*VOCAB_SHARDS*64);
        cudaEventCreateWithFlags(&router_ready,  cudaEventDisableTiming);
        cudaEventCreateWithFlags(&d2h_done,      cudaEventDisableTiming);
        cudaEventCreateWithFlags(&cpu_out_ready, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&promo_done,    cudaEventDisableTiming);
        cudaEventCreateWithFlags(&split_h2d_done, cudaEventDisableTiming);

        // 3. Pinned Host Pool
        size_t pin_bytes = mem::align_up(max_exp_bytes, 4096) * size_t(N_STAGE) + mem::align_up(total_exps * sizeof(void *), 4096) + (3u << 20) + size_t(4)*TILE*desc.H*sizeof(float);
        if (pinned_pool.init(pin_bytes) != WIZZA_OK) {
            err = "Failed to allocate pinned host staging pool";
            return false;
        }
        for (int b = 0; b < N_STAGE; ++b) {
            h_stage[b] = static_cast<uint8_t *>(pinned_pool.alloc(max_exp_bytes, 64));
        }
        h_slot_ptr_pin = static_cast<const uint8_t **>(pinned_pool.alloc(total_exps * sizeof(void *), 64));
        h_split_hits   = static_cast<GpuHitDesc *>(pinned_pool.alloc(size_t(N_SPLIT_DEV) * sizeof(GpuHitDesc), 64));
        h_emb_buf   = static_cast<float *>(pinned_pool.alloc(size_t(MAX_B) * desc.H * sizeof(float), 64));
        h_ple_buf   = static_cast<float *>(pinned_pool.alloc(size_t(MAX_B) * desc.H * sizeof(float), 64));
        host_routes=static_cast<RouteBatch *>(pinned_pool.alloc(sizeof(RouteBatch)+size_t(MAX_B)*desc.H*sizeof(float),64));
        if(!host_routes) { err="No pinned route staging"; return false; }
        h_x_in=reinterpret_cast<float *>(host_routes+1);
        h_cpu_out   = static_cast<float *>(pinned_pool.alloc(size_t(MAX_B) * desc.H * sizeof(float), 64));
        h_r_ids=host_routes->ids;
        h_r_wts=host_routes->weights;
        h_argmax    = static_cast<int *>(pinned_pool.alloc(size_t(MAX_B) * sizeof(int), 64));
        h_topk_ids  = static_cast<int *>(pinned_pool.alloc(size_t(MAX_B) * 64 * sizeof(int), 64));
        h_topk_vals = static_cast<float *>(pinned_pool.alloc(size_t(MAX_B) * 64 * sizeof(float), 64));
        if(gm.shards[desc.token_embd.shard_idx].mapped &&
           (!desc.has_ple || gm.shards[desc.ple_table.shard_idx].mapped))
            banks=static_cast<float*>(pinned_pool.alloc(size_t(4)*TILE*desc.H*sizeof(float),64));
        h_sel_h     = static_cast<float *>(pinned_pool.alloc(size_t(MAX_B) * 512 * sizeof(float), 64));


        // 3b. Core v3 In-Place Lossless Split-Plane INT8-TC LM Head (Q8_0 = 0 extra weight VRAM, Q6_K = +28 MiB d_tiled!)
        const char *bp_env = getenv("WIZZA_Q4_BITPLANE");
        const bool want_bp = (!bp_env || atoi(bp_env) != 0);
        if (want_bp && d_lm_head && (ty_lm_head == 8 || ty_lm_head == 14) && (desc.vocab_size & 15) == 0 && (desc.H & 31) == 0) {
            if (bp_head.init(ty_lm_head, d_lm_head, desc.H, desc.vocab_size, /*in_place=*/true)) {
                const char *probe=getenv("WIZZA_Q4_Q8_TRIAL");
                if(ty_lm_head==8 && probe && atoi(probe)) head_trial.init();
                logger.logf("INFO", "Core v3 BitplaneHead active (in-place %s, extra_vram=%.1f MiB)",
                            ty_lm_head == 8 ? "Q8_0" : "Q6_K",
                            double(bp_head.extra_vram_bytes) / (1024.0 * 1024.0));
            }
        }

        // 4. Byte-Exact Remaining VRAM Budget -> Size-Matched Two-Tier Hot VRAM Expert Pool
        size_t free_vram = 0, total_vram = 0;
        const bool have_nvml_vram = hw::query_physical_free_vram(device_ord, &free_vram, &total_vram);
        // Reserve safe headroom for DFlash2 + GPU selector + CUDA Graphs + WDDM desktop spikes so
        // Windows WDDM NEVER demotes weights/KV/draft to system RAM over PCIe!
#ifdef _WIN32
        size_t safety = have_nvml_vram
            ? ((total_vram <= (13ULL << 30)) ? (576ULL << 20) : (768ULL << 20))
            : ((total_vram <= (13ULL << 30)) ? (1024ULL << 20) : (1280ULL << 20));
        if (have_nvml_vram) {
            safety += (desc.H > 2048 ? size_t(640) : size_t(256)) << 20;
        } else {
            safety += (desc.H > 2048 ? size_t(1088) : size_t(512)) << 20;
        }
#else
        size_t safety = have_nvml_vram
            ? ((total_vram <= (13ULL << 30)) ? (384ULL << 20) : (512ULL << 20))
            : ((total_vram <= (13ULL << 30)) ? (768ULL << 20) : (1024ULL << 20));
        if (have_nvml_vram) {
            safety += (desc.H > 2048 ? size_t(512) : size_t(256)) << 20;
        } else {
            safety += (desc.H > 2048 ? size_t(608) : size_t(512)) << 20;
        }
#endif
        if (const char *sm = getenv("WIZZA_Q4_SAFETY_MIB")) {
            long long mib = atoll(sm);
            if (mib >= 256 && mib <= 8192) safety = size_t(mib) << 20;
        }
        size_t cache_budget = (free_vram > safety) ? (free_vram - safety) : 0;
        logger.logf("INFO", "VRAM pool sizing: free=%zuMiB total=%zuMiB safety=%zuMiB budget=%zuMiB (nvml=%d)",
                    free_vram >> 20, total_vram >> 20, safety >> 20, cache_budget >> 20, int(have_nvml_vram));
        exp_slot_stride = mem::align_up(max_exp_bytes, 256);

        // Detect mixed-quant tiers (e.g. Qwen4 30x IQ4_XS 1.62MiB + 10x Q5_K 2.06MiB;
        // Flash Next 14x IQ2_XXS/IQ1_M 1.24MiB + 34x IQ2_S 1.44MiB) to pack ~15-20% more experts!
        size_t small_exp_b = 0;
        int n_small_layers = 0;
        for (const auto &dl : dev_layers) {
            if (dl.total_exp_bytes > 0 && dl.total_exp_bytes * 110 < max_exp_bytes * 100) {
                ++n_small_layers;
                if (dl.total_exp_bytes > small_exp_b) small_exp_b = dl.total_exp_bytes;
            }
        }
        const bool two_tier = (n_small_layers > 0 && n_small_layers < desc.n_layers && small_exp_b > 0);
        small_slot_stride = two_tier ? mem::align_up(small_exp_b, 256) : exp_slot_stride;
        const double small_frac = two_tier ? (double(n_small_layers) / double(desc.n_layers)) : 0.0;
        const size_t small_cap_max = two_tier ? size_t(n_small_layers) * size_t(desc.n_experts) : 0;
        const size_t large_cap_max = total_exps - small_cap_max;

        size_t fixed_bytes = cache_budget & ~size_t(255);
        size_t max_needed_bytes = small_cap_max * small_slot_stride + large_cap_max * exp_slot_stride;
        if (fixed_bytes > max_needed_bytes) fixed_bytes = max_needed_bytes;
        // At short contexts the unused compressed key tail can replace
        // part of the fixed arena without changing logical slot capacities.
        const char *elastic=getenv("WIZZA_Q4_ELASTIC");
        const char *loan=getenv("WIZZA_Q4_INDEX_LOAN");
        // Flash Next changed its ordered long-prompt logits when index loans
        // changed the resident set. Keep its original slot layout even on opt-in.
        const bool request_index = !loan || atoi(loan) != 0;
        const bool use_index=request_index && family_name=="qwen4" && kv_stride>0 && d_idx_ck &&
            !(uintptr_t(d_idx_ck)%256) && (!elastic || atoi(elastic));
        std::vector<core_v3::IndexLoan> loans;
        size_t logical_bytes=0;
        d_exp_pool_base = nullptr;
        while (fixed_bytes >= exp_slot_stride) {
            logical_bytes=fixed_bytes;
            if(use_index) {
                // Keep a contiguous arena for wide prefill and the large tier.
                const size_t original=two_tier ?
                    std::min(small_cap_max,size_t(double(fixed_bytes)*small_frac)/small_slot_stride) :
                    std::min(total_exps,fixed_bytes/exp_slot_stride);
                const size_t limit=std::min(original,(fixed_bytes/8)/small_slot_stride);
                loans=core_v3::index_tail(desc.n_qsa_layers,max_ctx,desc.idx_compress,
                                         size_t(desc.idx_head_d)*sizeof(half),small_slot_stride,limit);
                fixed_bytes-=loans.size()*small_slot_stride;
            }
            if (exp_pool_arena.init(device_ord, fixed_bytes) == WIZZA_OK) {
                d_exp_pool_base = static_cast<uint8_t *>(exp_pool_arena.alloc(fixed_bytes));
                if (d_exp_pool_base) break;
                bp_head.destroy();
        exp_pool_arena.destroy();
            }
            loans.clear();
            fixed_bytes = (logical_bytes * 3 / 4) & ~size_t(255);
        }
        lookup.resize(desc.n_experts);
        if (desc.n_used>10 || desc.n_used<=0 || desc.n_experts>512 || desc.n_used>desc.n_experts) {
            err="Unsupported router dimensions"; return false;
        }
        size_t fixed_small = 0, fixed_large = 0;
        if (d_exp_pool_base && fixed_bytes >= small_slot_stride) {
            fixed_pool_bytes=fixed_bytes;
            if (two_tier) {
                size_t want_small_b = size_t(double(logical_bytes) * small_frac);
                fixed_small = std::min(small_cap_max, want_small_b / small_slot_stride);
                fixed_large = std::min(large_cap_max, (logical_bytes - fixed_small * small_slot_stride) / exp_slot_stride);
                fixed_small-=loans.size();
            } else {
                fixed_large = std::min(total_exps, fixed_bytes / exp_slot_stride);
            }
            uint8_t *cur = d_exp_pool_base;
            for (size_t i = 0; i < fixed_large; ++i) {
                pool_slots.push_back(cur);
                safe_until.push_back(max_ctx);
                slot_cap.push_back(exp_slot_stride);
                cur += exp_slot_stride;
            }
            for (size_t i = 0; i < fixed_small; ++i) {
                pool_slots.push_back(cur);
                safe_until.push_back(max_ctx);
                slot_cap.push_back(small_slot_stride);
                cur += small_slot_stride;
            }
        }
        base_slots = pool_slots.size();
        exp_slot_count = base_slots;
        const char *graph_env=getenv("WIZZA_Q4_GRAPHS");
        use_graphs=!graph_env || atoi(graph_env)!=0;
        const char *trunk_env=getenv("WIZZA_Q4_TRUNK");
        timing = getenv("WIZZA_Q4_TIMING") != nullptr;
        if (const char* flag=getenv("WIZZA_Q4_HEAD_TIMING"))
            if (atoi(flag)) head_events.enable();
        full_graph = use_graphs && cpu_overlap_enabled && d_graph_pos && (!trunk_env || atoi(trunk_env)!=0) &&
                       desc.n_layers<=64 && desc.n_used<=10;
        for(int l=0;l<desc.n_layers;++l) {
            const auto &dl=dev_layers[l];
            full_graph = full_graph && dl.host_gate_base && dl.host_up_base && dl.host_down_base &&
                         dl.gate_ty==dl.up_ty && quant::has_fast_dp4a(dl.gate_ty) &&
                         quant::has_fast_dp4a(dl.down_ty);
        }
        if(full_graph && enable_fork) shared_lane.create();
        scan_scores=choose_scan();
        const char *layer_env=getenv("WIZZA_Q4_LAYER_GRAPH");
        layer_graph=full_graph && layer_env && atoi(layer_env)!=0;
        graph_auto=full_graph && !trunk_env && !layer_env;
        const char *pipe_mode=getenv("WIZZA_Q4_ROUTE_GRAPH");
        inline_routes=full_graph && (!pipe_mode || atoi(pipe_mode)!=0);
        if(const char *v=getenv("WIZZA_Q4_L2")) weight_mode=atoi(v)?1:0;
        if (full_graph) {
            for(int n=1;n<=MAX_B;++n)
                for(int l=0;l<desc.n_layers;++l) work[n][l]={this,l,n};
            pending_promos.reserve(MAX_B*desc.n_layers*desc.n_used);
            verify_routes.reserve(MAX_B*desc.n_layers*desc.n_used);
        }
        const char *mb_env = getenv("WIZZA_Q4_MAILBOX");
        const bool try_mailbox=mb_env ? atoi(mb_env)!=0 : graph_auto;
        if(full_graph && try_mailbox && mailbox.init(device_ord)) {
            if(!async_launcher.init(device_ord) || !probe_mailbox()) {
                async_launcher.destroy();
                mailbox.destroy();
                logger.logf("INFO","Mailbox probe failed; retaining callback and prefix dispatch");
            }
        }
        if (mailbox.host && async_launcher.active()) {
            logger.logf("INFO", "Mapped route mailbox + persistent async graph launcher active");
        }
        const char *sig_env = getenv("WIZZA_Q4_SIGNAL");
        if (sig_env && atoi(sig_env) == 1 && route_sig.init(device_ord)) {
            logger.logf("INFO", "Zero-spin mapped route signal active");
        }
        const char *joined_env=getenv("WIZZA_Q4_PREFIX_HITS");
        if ((!joined_env || atoi(joined_env)!=0) && inline_routes && !route_sig.host &&
            (layer_graph || graph_auto) && prefix_signal.init(device_ord))
            logger.logf("INFO","Joined verification with zero-spin mapped route notification active");
        if(layer_graph) full_graph=false;
        if (exp_slot_stride && kv_stride>0 && (!elastic || atoi(elastic))) {
            const size_t row_bytes = kv_units * sizeof(half);
            const size_t rows_large = (exp_slot_stride + row_bytes - 1) / row_bytes;
            const size_t rows_small = (small_slot_stride + row_bytes - 1) / row_bytes;
            const int total_bufs = desc.n_qsa_layers * 2;
            const int small_bufs = two_tier ? int(double(total_bufs) * small_frac + 0.5) : 0;
            struct ElSlot { int safe; uint8_t *ptr; size_t cap; };
            std::vector<ElSlot> el_slots;
            int buf_idx = 0;
            for (int q = 0; q < desc.n_qsa_layers; ++q) {
                for (half *p : {d_qsa_k, d_qsa_v}) {
                    const bool use_sm = (buf_idx++ < small_bufs);
                    size_t step = use_sm ? rows_small : rows_large;
                    while((step*row_bytes)%256) ++step;
                    const size_t cap  = use_sm ? small_slot_stride : exp_slot_stride;
                    for (int first = max_ctx - int(step); first >= 2048; first -= int(step)) {
                        auto *slot = reinterpret_cast<uint8_t *>(p + (size_t(q) * max_ctx + first) * kv_units);
                        if (reinterpret_cast<uintptr_t>(slot) % 256) continue;
                        el_slots.push_back({first, slot, cap});
                    }
                }
            }
            // Keep safe_until monotonically decreasing so reserve_rows() always reclaims lowest KV rows first!
            std::stable_sort(el_slots.begin(), el_slots.end(), [](const ElSlot &a, const ElSlot &b) {
                return a.safe > b.safe;
            });
            for(const auto &entry:loans) {
                pool_slots.push_back(reinterpret_cast<uint8_t *>(d_idx_ck)+entry.offset);
                safe_until.push_back(entry.safe);
                slot_cap.push_back(small_slot_stride);
            }
            size_t tot_small = fixed_small+(two_tier?loans.size():0);
            size_t tot_large = fixed_large+(two_tier?0:loans.size());
            for (const auto &es : el_slots) {
                if (pool_slots.size() >= total_exps) break;
                if (two_tier && es.cap <= small_slot_stride) {
                    if (tot_small >= small_cap_max) continue;
                    ++tot_small;
                } else if (two_tier) {
                    if (tot_large >= large_cap_max) continue;
                    ++tot_large;
                }
                pool_slots.push_back(es.ptr);
                safe_until.push_back(es.safe);
                slot_cap.push_back(es.cap);
            }
        }
        if(!loans.empty()) {
            core_v3::order_index_loans(base_slots,small_slot_stride,pool_slots,slot_cap,safe_until);
            logger.logf("INFO","QSA index loans=%zu, fixed VRAM saved %.2f MiB, earliest index limit %d tokens",
                        loans.size(),double(loans.size()*small_slot_stride)/1048576.,loans.back().safe);
        }
        // Fixed peers precede reclaimable KV slots in the owner table.
        // Fill local VRAM (including elastic slots) first for the hottest IDs.
        if(pool_slots.size()<total_exps && peer.open(device_ord,exp_slot_stride,
                                              total_exps-pool_slots.size(),streams.transfer)) {
            peer_begin=base_slots; peer_end=peer_begin+peer.capacity/exp_slot_stride;
            pool_slots.insert(pool_slots.begin()+peer_begin,peer_end-peer_begin,nullptr);
            safe_until.insert(safe_until.begin()+peer_begin,peer_end-peer_begin,max_ctx);
            slot_cap.insert(slot_cap.begin()+peer_begin,peer_end-peer_begin,exp_slot_stride);
            for(size_t i=peer_begin;i<peer_end;++i) pool_slots[i]=peer.remote+(i-peer_begin)*exp_slot_stride;
            base_slots=peer_end;
            logger.logf("INFO","Peer expert storage GPU %d: %zu slots, measured %.2f GB/s",peer.other,peer_end-peer_begin,peer.gbps);
        }
        exp_slot_count = pool_slots.size();
        free_scan_small = 0;
        free_scan_large = 0;
        h_slot_ptr.assign(total_exps, nullptr);
        h_exp_to_slot.assign(total_exps, -1);
        h_slot_to_exp.assign(exp_slot_count, -1);
        h_exp_freq.assign(total_exps, 0); routes.assign(total_exps,0);
        foresight_swap.init(total_exps);
        router_lookahead.init(desc.n_layers, desc.n_experts);
        exp_slots_used = 0;
        cudaMemset(d_slot_ptr, 0, total_exps * sizeof(const uint8_t *));

        // 4b. Pre-warm GPU VRAM expert cache BEFORE RAM prefetch so Pin-By-Need skips VRAM-resident experts!
        prewarm_expert_profile(profile_path);
        if(upload_failed) {err="Expert transfer failed"; return false;}

        // 5. Initialize Persistent Multi-Thread AVX2+FMA CPU Cold-Miss Pool & Pin-By-Need Host RAM Prefetch
        int req_threads = 0;
        if (const char *ev = getenv("WIZZA_CPU_THREADS")) req_threads = atoi(ev);
        const char *ram=getenv("WIZZA_Q4_RAM");
        if (cpu_overlap_enabled && (!ram || ram[0]!='0')) {
            uint64_t expert_bytes=0;
            for(const auto &d:dev_layers)
                expert_bytes+=uint64_t(desc.n_experts)*(d.gate_exp_bytes+d.up_exp_bytes+d.down_exp_bytes);
            auto budget=page_budget();
            auto pbudget=phys_budget();
            logger.logf("INFO","RAM budget %zu MiB (phys %zu MiB), all experts %zu MiB",
                        size_t(budget>>20),size_t(pbudget>>20),size_t(expert_bytes>>20));
            const uint64_t eff_budget = std::max(budget, pbudget);
            if (expert_bytes && eff_budget >= (uint64_t(2) << 30)) {
                bool ok=std::all_of(dev_layers.begin(),dev_layers.end(),[](const auto &d) {
                    return d.host_gate_base && d.host_up_base && d.host_down_base;
                });
                const bool want_mmap_only = (ram && !strcmp(ram, "prefetch"));
                int integrated_gpu = 0;
                (void)cudaDeviceGetAttribute(&integrated_gpu, cudaDevAttrIntegrated, device_ord);
                (void)cudaGetLastError();
                const uint64_t copy_budget = std::min(budget, pbudget);
                uint64_t total_phys_ram = 0;
#ifdef _WIN32
                {
                    MEMORYSTATUSEX ms_tot{};
                    ms_tot.dwLength = sizeof(ms_tot);
                    if (GlobalMemoryStatusEx(&ms_tot)) total_phys_ram = uint64_t(ms_tot.ullTotalPhys);
                }
#endif
                // Keep registered anonymous RAM strictly below WDDM's ~50% shared GPU segment cap on Windows
                const uint64_t wddm_dma_cap = (total_phys_ram > 0) ? (total_phys_ram * 45ULL / 100ULL) : ~uint64_t{0};
                const bool force_copy = (ram && !strcmp(ram, "copy"));
                bool contiguous = false;
                bool partial_copy = false;
                size_t offset = 0;
                uint64_t prefetched = 0;
                uint64_t copied_bytes = 0;
                uint64_t hinted_bytes = 0;
                size_t copied_exps = 0;
                int pref_layers = 0;
                bool by_need = false;
                std::vector<uint8_t> want_copy;

                if (ok && !want_mmap_only && copy_budget >= (uint64_t(2) << 30)) {
                    const uint64_t full_need = expert_bytes;
                    const uint64_t safe_full_cap = (copy_budget > (uint64_t(1) << 30)) ? (copy_budget - (uint64_t(1) << 30)) : copy_budget;
                    if (full_need <= safe_full_cap && experts_in_ram.allocate(full_need, /*allow_regular=*/true)) {
                        contiguous = true;
                    } else if (!integrated_gpu) {
                        // Ranked NON-VRAM-only partial anonymous RAM arena (e.g. Flash Next on 64 GiB RAM):
                        // skip experts permanently resident in VRAM (~5.9 GiB), select hottest NON-VRAM
                        // experts across ALL 48/48 layers up to safe commit & WDDM DMA caps for zero-copy
                        // registered PCIe DMA, then `hint_ram` ALL remaining non-VRAM experts across all
                        // layers using fresh physical RAM budget (zero commit cost, zero SSD faults on L36..47!).
                        uint64_t max_part = (copy_budget > (uint64_t(4) << 30)) ? (copy_budget - (uint64_t(4) << 30)) : 0;
                        if (max_part > wddm_dma_cap) max_part = wddm_dma_cap;
                        want_copy.assign(total_exps, 0);
                        uint64_t part_bytes = 0;
                        size_t part_exps = 0;
                        auto try_mark = [&](int l, int e) {
                            int flat = l * desc.n_experts + e;
                            if (h_slot_ptr[flat] != nullptr || want_copy[flat]) return;
                            const auto &d = dev_layers[l];
                            const uint64_t eb = uint64_t(d.total_exp_bytes);
                            if (part_bytes + eb > max_part) return;
                            want_copy[flat] = 1;
                            part_bytes += eb;
                            ++part_exps;
                        };
                        if (real_profile_loaded && loaded_profile_pairs.size() == total_exps * 2u) {
                            for (size_t i = 0; i < total_exps; ++i) {
                                int l = int(loaded_profile_pairs[i * 2 + 0]);
                                int e = int(loaded_profile_pairs[i * 2 + 1]);
                                if (l >= 0 && l < desc.n_layers && e >= 0 && e < desc.n_experts) try_mark(l, e);
                            }
                            for (int e = 0; e < desc.n_experts; ++e) {
                                for (int l = 0; l < desc.n_layers; ++l) try_mark(l, e);
                            }
                        } else {
                            // Evenly stripe across all layers so no tail layers fall onto SSD!
                            for (int e = 0; e < desc.n_experts; ++e) {
                                for (int l = 0; l < desc.n_layers; ++l) try_mark(l, e);
                            }
                        }
                        if (part_exps > 0 && part_bytes >= (uint64_t(2) << 30) &&
                            experts_in_ram.allocate(part_bytes, /*allow_regular=*/true)) {
                            partial_copy = true;
                        } else {
                            want_copy.clear();
                        }
                    }
                    (void)force_copy;
                }

                if (contiguous) {
                    for (int l = 0; l < desc.n_layers; ++l) {
                        auto &d = dev_layers[l];
                        const uint64_t lbytes = uint64_t(desc.n_experts) * (d.gate_exp_bytes + d.up_exp_bytes + d.down_exp_bytes);
                        auto place = [&](const uint8_t *&src, size_t bytes) {
                            size_t n = bytes * desc.n_experts;
                            memcpy(experts_in_ram.data + offset, src, n);
                            src = experts_in_ram.data + offset;
                            offset += n;
                        };
                        place(d.host_gate_base, d.gate_exp_bytes);
                        place(d.host_up_base,   d.up_exp_bytes);
                        place(d.host_down_base, d.down_exp_bytes);
                        prefetched += lbytes;
                        copied_bytes += lbytes;
                        ++pref_layers;
                    }
                    if (pref_layers == desc.n_layers) ram_all_experts_warm = true;
                    const bool disable_dma = (getenv("WIZZA_Q4_LARGE_DMA") && atoi(getenv("WIZZA_Q4_LARGE_DMA")) == 0);
                    const bool dma_fits = (uint64_t(experts_in_ram.size) <= wddm_dma_cap);
                    if (!integrated_gpu && !disable_dma && dma_fits) {
                        dma_registered = experts_in_ram.arena.register_cuda(cudaHostRegisterDefault);
                        if (dma_registered) {
                            (void)wizza::transport::register_arena_alias(experts_in_ram.data, experts_in_ram.size);
                            for (int l = 0; l < desc.n_layers; ++l) dev_layers[l].dma_ok = true;
                        }
                        logger.logf("INFO", "Expert transfer %s (%s, %d/%dL, %.2f GiB)",
                                    dma_registered ? "registered direct DMA" : "pinned staging",
                                    wizza::mem::PinnedArena::backing_name(experts_in_ram.arena.backing),
                                    desc.n_layers, desc.n_layers, double(experts_in_ram.size) / (1024.0 * 1024.0 * 1024.0));
                    }
                } else if (partial_copy) {
                    h_ram_gate.assign(total_exps, nullptr);
                    h_ram_up.assign(total_exps, nullptr);
                    h_ram_down.assign(total_exps, nullptr);
                    h_ram_dma_ok.assign(total_exps, 0);
                    // Pre-assign contiguous per-layer destination offsets, then copy in parallel across
                    // up to 8 threads (cuts cold 25 GiB Flash Next copy from ~72s -> ~10-15s!).
                    // Keeps `d.host_*_base` pointing at mmap so prefill's contiguous slice math stays untouched.
                    std::vector<size_t> layer_dst_off(desc.n_layers, 0);
                    std::vector<uint64_t> layer_copied_bytes(desc.n_layers, 0);
                    std::vector<size_t> layer_copied_cnt(desc.n_layers, 0);
                    for (int l = 0; l < desc.n_layers; ++l) {
                        layer_dst_off[l] = offset;
                        const auto &d = dev_layers[l];
                        const size_t eb = d.total_exp_bytes;
                        for (int e = 0; e < desc.n_experts; ++e) {
                            int flat = l * desc.n_experts + e;
                            if (!want_copy[flat]) continue;
                            offset += eb;
                            layer_copied_bytes[l] += uint64_t(eb);
                            ++layer_copied_cnt[l];
                        }
                        copied_bytes += layer_copied_bytes[l];
                        copied_exps += layer_copied_cnt[l];
                    }
                    const int n_cp = std::max(1, std::min(8, desc.n_layers));
                    std::vector<std::thread> cp_threads;
                    cp_threads.reserve(n_cp);
                    for (int t = 0; t < n_cp; ++t) {
                        cp_threads.emplace_back([&, t]() {
                            const int l0 = (t * desc.n_layers) / n_cp;
                            const int l1 = ((t + 1) * desc.n_layers) / n_cp;
                            for (int l = l0; l < l1; ++l) {
                                const auto &d = dev_layers[l];
                                size_t loff = layer_dst_off[l];
                                for (int e = 0; e < desc.n_experts; ++e) {
                                    int flat = l * desc.n_experts + e;
                                    if (!want_copy[flat]) continue;
                                    // Match exact GPU slot layout (0, off_u, off_d) so 1 single DMA transfers G+U+D!
                                    uint8_t *base_dst = experts_in_ram.data + loff;
                                    memcpy(base_dst,           d.host_gate_base + size_t(e) * d.gate_exp_bytes, d.gate_exp_bytes);
                                    memcpy(base_dst + d.off_u, d.host_up_base   + size_t(e) * d.up_exp_bytes,   d.up_exp_bytes);
                                    memcpy(base_dst + d.off_d, d.host_down_base + size_t(e) * d.down_exp_bytes, d.down_exp_bytes);
                                    h_ram_gate[flat] = base_dst;
                                    h_ram_up[flat]   = base_dst + d.off_u;
                                    h_ram_down[flat] = base_dst + d.off_d;
                                    loff += d.total_exp_bytes;
                                }
                            }
                        });
                    }
                    for (auto &th : cp_threads) th.join();
                    const bool disable_dma = (getenv("WIZZA_Q4_LARGE_DMA") && atoi(getenv("WIZZA_Q4_LARGE_DMA")) == 0);
                    const bool dma_fits = (uint64_t(experts_in_ram.size) <= wddm_dma_cap);
                    if (!integrated_gpu && !disable_dma && dma_fits) {
                        dma_registered = experts_in_ram.arena.register_cuda(cudaHostRegisterDefault);
                        if (dma_registered) {
                            (void)wizza::transport::register_arena_alias(experts_in_ram.data, experts_in_ram.size);
                            partial_dma_registered = true;
                            for (size_t flat = 0; flat < total_exps; ++flat) {
                                if (h_ram_gate[flat]) h_ram_dma_ok[flat] = 1;
                            }
                        }
                    }
                    // Re-query physical RAM AFTER allocating & filling the anonymous copy arena:
                    // file-backed `hint_ram` uses 0 Windows pagefile commit charge!
                    uint64_t fresh_pbudget = phys_budget();
#ifdef _WIN32
                    if (fresh_pbudget < (uint64_t(4) << 30)) {
                        MEMORYSTATUSEX ms_now{};
                        ms_now.dwLength = sizeof(ms_now);
                        if (GlobalMemoryStatusEx(&ms_now) && ms_now.ullAvailPhys > (uint64_t(6) << 30)) {
                            fresh_pbudget = uint64_t(ms_now.ullAvailPhys) - (uint64_t(5) << 30);
                        }
                    }
#endif
                    uint64_t rem_used = 0;
                    for (int l = 0; l < desc.n_layers; ++l) {
                        const auto &d = dev_layers[l];
                        bool layer_covered = true;
                        auto hint_unmarked = [&](const uint8_t *base, size_t eb) -> uint64_t {
                            uint64_t got = 0;
                            int e = 0;
                            while (e < desc.n_experts) {
                                int flat = l * desc.n_experts + e;
                                if (h_slot_ptr[flat] != nullptr || want_copy[flat]) { ++e; continue; }
                                int start = e;
                                while (e < desc.n_experts) {
                                    int f2 = l * desc.n_experts + e;
                                    if (h_slot_ptr[f2] != nullptr || want_copy[f2]) break;
                                    ++e;
                                }
                                size_t span = size_t(e - start) * eb;
                                if (rem_used + span <= fresh_pbudget) {
                                    if (hint_ram(base + size_t(start) * eb, span)) {
                                        got += span;
                                        rem_used += span;
                                    } else {
                                        layer_covered = false;
                                    }
                                } else {
                                    layer_covered = false;
                                }
                            }
                            return got;
                        };
                        hinted_bytes += hint_unmarked(d.host_gate_base, d.gate_exp_bytes);
                        hinted_bytes += hint_unmarked(d.host_up_base,   d.up_exp_bytes);
                        hinted_bytes += hint_unmarked(d.host_down_base, d.down_exp_bytes);
                        if (layer_covered) ++pref_layers;
                    }
                    prefetched = copied_bytes + hinted_bytes;
                    if (pref_layers == desc.n_layers) ram_all_experts_warm = true;
                    logger.logf("INFO", "Expert transfer %s (ranked non-VRAM %s, %zu exps, %.2f GiB copied + %.2f GiB hinted across %d/%dL)",
                                dma_registered ? "registered direct DMA" : "pinned staging",
                                wizza::mem::PinnedArena::backing_name(experts_in_ram.arena.backing),
                                copied_exps, double(copied_bytes) / (1024.0 * 1024.0 * 1024.0),
                                double(hinted_bytes) / (1024.0 * 1024.0 * 1024.0),
                                pref_layers, desc.n_layers);
                } else if (ok && expert_bytes > eff_budget && exp_slots_used > 0) {
                    // Wizza Core v4 Ranked Pin-By-Need RAM Prefetch:
                    // First select the hottest non-VRAM experts across ALL layers (from STRP profile!)
                    // up to `eff_budget`, then issue coalesced per-layer `hint_ram` spans so ALL 48/48 layers
                    // keep their hottest CPU/PCIe cold misses 100% resident in RAM (zero SSD faults on L41..47!).
                    by_need = true;
                    std::vector<uint8_t> want_ram(total_exps, 0);
                    uint64_t planned = 0;
                    if (loaded_profile_pairs.size() == total_exps * 2u) {
                        for (size_t i = 0; i < total_exps; ++i) {
                            int l = int(loaded_profile_pairs[i * 2 + 0]);
                            int e = int(loaded_profile_pairs[i * 2 + 1]);
                            if (l < 0 || l >= desc.n_layers || e < 0 || e >= desc.n_experts) continue;
                            int flat = l * desc.n_experts + e;
                            if (h_slot_ptr[flat] != nullptr || want_ram[flat]) continue;
                            const auto &d = dev_layers[l];
                            uint64_t eb = uint64_t(d.gate_exp_bytes + d.up_exp_bytes + d.down_exp_bytes);
                            if (planned + eb > eff_budget) break;
                            want_ram[flat] = 1;
                            planned += eb;
                        }
                    } else {
                        for (int l = 0; l < desc.n_layers; ++l) {
                            const auto &d = dev_layers[l];
                            uint64_t eb = uint64_t(d.gate_exp_bytes + d.up_exp_bytes + d.down_exp_bytes);
                            for (int e = 0; e < desc.n_experts; ++e) {
                                int flat = l * desc.n_experts + e;
                                if (h_slot_ptr[flat] != nullptr) continue;
                                if (planned + eb > eff_budget) break;
                                want_ram[flat] = 1;
                                planned += eb;
                            }
                        }
                    }
                    auto prefetch_marked_plane = [&](int l, const uint8_t *base, size_t exp_b) -> uint64_t {
                        uint64_t got = 0;
                        int e = 0;
                        while (e < desc.n_experts) {
                            if (!want_ram[l * desc.n_experts + e]) { ++e; continue; }
                            int start = e;
                            while (e < desc.n_experts && want_ram[l * desc.n_experts + e]) ++e;
                            size_t span = size_t(e - start) * exp_b;
                            if (hint_ram(base + size_t(start) * exp_b, span)) got += span;
                        }
                        return got;
                    };
                    for (int l = 0; l < desc.n_layers; ++l) {
                        const auto &d = dev_layers[l];
                        uint64_t got = 0;
                        got += prefetch_marked_plane(l, d.host_gate_base, d.gate_exp_bytes);
                        got += prefetch_marked_plane(l, d.host_up_base,   d.up_exp_bytes);
                        got += prefetch_marked_plane(l, d.host_down_base, d.down_exp_bytes);
                        if (got > 0) { prefetched += got; ++pref_layers; }
                    }
                } else {
                    for(auto &d:dev_layers) {
                        if(!ok) break;
                        const uint64_t lbytes = uint64_t(desc.n_experts)*(d.gate_exp_bytes+d.up_exp_bytes+d.down_exp_bytes);
                        if (prefetched + lbytes > eff_budget) break;
                        ok = hint_ram(d.host_gate_base, size_t(d.gate_exp_bytes) * desc.n_experts) &&
                             hint_ram(d.host_up_base,   size_t(d.up_exp_bytes)   * desc.n_experts) &&
                             hint_ram(d.host_down_base, size_t(d.down_exp_bytes) * desc.n_experts);
                        if (ok) { prefetched += lbytes; ++pref_layers; }
                    }
                    if (ok && pref_layers == desc.n_layers) ram_all_experts_warm = true;
                }
                const auto &table=desc.ple_table;
                bool ple_fit_ram = ok && desc.has_ple && table.valid() && prefetched + table.nbytes <= eff_budget;
                // Wizza Core v4 PLE N-gram Table Engine:
                // When experts + PLE exceed physical RAM (e.g. Flash Next 33.8 GiB + 28.8 GiB PLE),
                // close the PLE-only shard mmap and open Direct Async Unbuffered SSD I/O + 1M-row clock cache!
                // This prevents 28.8 GiB of PLE pages from polluting OS file cache and evicting experts from RAM!
                bool ple_direct = false;
                if (desc.has_ple && table.valid()) {
                    const int pshard = table.shard_idx;
                    bool ple_shard_exclusive = (desc.token_embd.shard_idx != pshard &&
                                                desc.output_weight.shard_idx != pshard);
                    for (int l = 0; l < desc.n_layers && ple_shard_exclusive; ++l) {
                        const auto &L = desc.layers[l];
                        if (L.ffn_gate_exps.shard_idx == pshard ||
                            L.ffn_up_exps.shard_idx == pshard ||
                            L.ffn_down_exps.shard_idx == pshard) {
                            ple_shard_exclusive = false;
                        }
                    }
                    const char *ple_env = getenv("WIZZA_PLE_IO");
                    // Whenever experts + PLE exceed host RAM (`!ple_fit_ram`), bypass OS page cache via
                    // Direct Async Unbuffered SSD I/O + 1M-row clock cache so PLE NEVER evicts experts from DDR5!
                    bool want_direct = ple_env ? !strcmp(ple_env, "direct") : !ple_fit_ram;
                    ngram::PleTableConfig pcfg;
                    pcfg.shard_path = gm.shards[pshard].path;
                    pcfg.abs_offset = table.abs_offset;
                    pcfg.n_rows = uint64_t(table.rows);
                    pcfg.type_id = table.type_id;
                    pcfg.head_dim = desc.ple_head_dim;
                    pcfg.ngram_size = desc.ple_ngram_size;
                    pcfg.heads_per_ngram = desc.ple_heads_per_ngram;
                    pcfg.eos_id = desc.ple_eos_id;
                    pcfg.multipliers = desc.ple_multipliers;
                    pcfg.head_offsets = desc.ple_head_offsets;
                    pcfg.head_vocab_sizes = desc.ple_head_vocab_sizes;
                    if (want_direct && ple_shard_exclusive) {
                        // Drop mmap BEFORE opening FILE_FLAG_NO_BUFFERING so Windows doesn't serialize I/O!
                        gm.shards[pshard].close();
                        pcfg.mmap_base = nullptr;
                    } else {
                        pcfg.mmap_base = gm.shards[pshard].mapped;
                        if (ple_fit_ram && pcfg.mmap_base) {
                            hint_ram(pcfg.mmap_base + table.abs_offset, table.nbytes);
                        }
                    }
                    std::string perr;
                    if (ple_engine.open(pcfg, want_direct && ple_shard_exclusive,
                                        /*cache_rows=*/1ull << 20, /*max_inflight=*/256u, perr)) {
                        ple_direct = ple_engine.is_direct();
                    } else {
                        logger.logf("WARN", "PLE engine init fallback (%s)", perr.c_str());
                    }
                }
                logger.logf("INFO","RAM experts=%s (%d/%dL, %zu MiB) PLE=%s",
                    contiguous?(experts_in_ram.large?"large-pages":"copy"):(partial_copy?"partial-copy":(by_need?"pin-by-need":(pref_layers>0?"prefetch":"mmap"))),
                    pref_layers, desc.n_layers, size_t(prefetched>>20),
                    ple_direct?"direct-async-1M-cache":(ple_fit_ram?"prefetch":"mmap"));
            }
        }
        if(!tune_norm_pack() || !tune_hc_pair()) return false;
        bool pin_workers=false;
        const char *mode=getenv("WIZZA_Q4_CPU_TILES");
        const bool tune_tiles = !mode || !strcmp(mode,"auto");
        int chosen_tiles=7;
        if (req_threads<=0 && desc.n_experts>=4 && cpu_overlap_enabled)
            req_threads=choose_workers(dev_layers,desc.H,desc.moe_ffn,placement,pin_workers,desc.n_experts,
                                      tune_tiles?&chosen_tiles:nullptr);
        if(const char *pin=getenv("WIZZA_Q4_PIN_WORKERS")) pin_workers=atoi(pin)!=0;
        if(pin_workers && !placement.cores.empty())
            logger.logf("INFO","Worker topology domains=%zu host=%u",cache_domains(placement.cores).size(),placement.cores.back());
        cpu_moe.init(desc.H, desc.moe_ffn, req_threads, pin_workers?&placement:nullptr);
        if(tune_tiles) cpu_moe.tile_mode=chosen_tiles;
        if(cpu_overlap_enabled) choose_iq_unpack(cpu_moe,dev_layers,desc.n_experts);
        overlap_split = getenv("WIZZA_Q4_OVERLAP_SPLIT")
            ? core_v3::SplitSchedule::setting(getenv("WIZZA_Q4_OVERLAP_SPLIT")) : 1;
        const char *cp=getenv("WIZZA_Q4_COLD_TIMING");
        cold_profile=cp && atoi(cp) && timing && !full_graph;
        cpu_moe.profile_phases=cold_profile;
        logger.logf("INFO","CPU IQ unpack IQ2_S=%s IQ2_XXS=%s IQ4_XS=%s",
            (cpu_moe.iq_pack&1)?"PDEP":"plain",(cpu_moe.iq_pack&2)?"PDEP":"plain",
            (cpu_moe.iq_pack&4)?"vector":"plain");
        logger.logf("INFO","CPU tile mode %d, split overlap %s",cpu_moe.tile_mode,
                    cpu_moe.n_threads<4 || !overlap_split ? "off" : overlap_split<0 ? "auto":"enabled");
        logger.logf("INFO","Expert workers: %d threads, %zu visible cores, placement %s",
                    cpu_moe.n_threads,placement.cores.size(),cpu_moe.pinned?"physical-pinned (isolated host)":"OS");

        // Probe real PCIe H2D bandwidth & enable physics-based PCIe-GPU cold-miss split + ADAPT_FETCH=2!
        const char *split_env = getenv("WIZZA_Q4_SPLIT");
        bool allow_pcie_split = cpu_overlap_enabled && (!split_env || atoi(split_env) != 0);
        const double init_cpu_gbps = (desc.H <= 2048) ? 48.0 : 28.0;
        if (pcie_share.init(device_ord, total_vram, allow_pcie_split, init_cpu_gbps)) {
            if (!split_env) split_min = 1; // physics-gated per-layer split (0 overhead on warm 256E, 1.46x on 512E!)
            logger.logf("INFO", "PCIe Share active: link=%.1f GB/s, init_cpu=%.1f GB/s, pcie_frac=%.2f, max_split=%d, adapt_fetch2=%d",
                        pcie_share.link_gbps, pcie_share.cpu_gbps, pcie_share.pcie_frac, N_SPLIT_DEV, int(pcie_share.adapt_fetch2));
        } else if (!split_env) {
            split_min = (desc.n_layers >= 48 && desc.n_experts >= 512) ? 3 : 0;
        }
        reset();

        ctrl.context_requested = static_cast<uint32_t>(req_ctx > 0 ? req_ctx : max_ctx);
        ctrl.context_allocated = static_cast<uint32_t>(max_ctx);

        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        logger.logf("INFO",
                    "Loaded %s (%s): %dL H=%d %dE/top-%d ctx=%d pack=%s dense=%zuMiB kv+state=%zuMiB "
                    "expert_slots=%zu/%zu fixed=%zu elastic=%zu (%.2fGiB) cpu_threads=%d avx2=%d vnni=%d in %.2fs",
                    family_name.c_str(), desc.name.c_str(), desc.n_layers, desc.H, desc.n_experts, desc.n_used,
                    max_ctx, pack_active ? "AutoPack" : "GGUF", dense_bytes >> 20, state_kv_bytes >> 20,
                    exp_slots_used, exp_slot_count, base_slots, exp_slot_count-base_slots,
                    double(exp_slot_count) * double(exp_slot_stride) / (1024.0 * 1024.0 * 1024.0),
                    cpu_moe.n_threads, WIZZA_CPU_AVX2, int(cpu_moe.use_vnni), load_s);
        return true;
    }

    // Exercise the device/host handshake outside model state, with a
    // short device timeout. Only a qualified exchange can join AutoTune.
    bool probe_mailbox() {
        auto st=streams.compute;
        if(cudaStreamSynchronize(st)!=cudaSuccess) return false;
        cudaGraph_t graph=nullptr;
        cudaGraphExec_t exec=nullptr;
        const auto limit=mailbox.clocks;
        mailbox.clocks=limit/40;
        if(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal)==cudaSuccess) {
            for(int i=1;i<=8;++i) mailbox.submit(st,i);
            if(cudaStreamEndCapture(st,&graph)==cudaSuccess && graph)
                cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0);
        }
        bool ok=exec!=nullptr;
        for(int r=0;r<3 && ok;r++) {
            int seen=0;
            mailbox.start();
            async_launcher.launch(exec,st);
            ok=mailbox.serve(st,8,[&](int i){ if(i==seen) ++seen; },
                              [&](){return async_launcher.pending();});
            if(!ok) mailbox.abort();
            auto launched=async_launcher.wait();
            auto finished=cudaStreamSynchronize(st);
            ok=ok && seen==8 && launched==cudaSuccess && finished==cudaSuccess && !mailbox.host->failed;
        }
        if(exec) cudaGraphExecDestroy(exec);
        if(graph) cudaGraphDestroy(graph);
        mailbox.clocks=limit;
        if(!ok) cudaGetLastError();
        return ok;
    }

    bool norm_packed[MAX_B+1]{};
    bool tune_norm_pack() {
        const char *en=getenv("WIZZA_Q4_NORM_PACK");
        if((en && !atoi(en)) || kernel_shape==geometry::Profile::Dynamic) return true;
        const auto &l=dev_layers.front();
        const int K=4*desc.H, blocks=K/32;
        if((!quant::has_fast_dp4a(l.ty_hc_attn_down) && !quant::has_fast_dp4a(l.ty_hc_attn_inject))
           || act_stride<blocks) return true;
        auto st=streams.compute;
        std::vector<float> in(MAX_B*K);
        for(size_t i=0;i<in.size();++i) in[i]=float(int((i*73)%503)-251)/64.f;
        if(cudaMemcpyAsync(d_H,in.data(),in.size()*sizeof(float),cudaMemcpyHostToDevice,st)!=cudaSuccess) return false;
        cudaEvent_t a=nullptr,b=nullptr;
        if(cudaEventCreate(&a)!=cudaSuccess || cudaEventCreate(&b)!=cudaSuccess) {
            if(a) cudaEventDestroy(a);
            cudaGetLastError(); return cudaStreamSynchronize(st)==cudaSuccess;
        }
        bool ok=true;
        unsigned mask=0;
        for(int m=1;ok && m<=8;m++) {
            float times[2][5]{};
            const size_t fbytes=m*K*sizeof(float),pitch=blocks*sizeof(quant::QAct32);
            std::vector<uint8_t> ref(fbytes+m*pitch),candidate(ref.size());
            for(int i=0;ok && i<10;++i) {
                const int arm=(i&1)^((i>>1)&1);
                auto &data=arm?candidate:ref;
                ok=cudaEventRecord(a,st)==cudaSuccess;
                for(int rep=0;rep<12;rep++) {
                    if(arm) geometry::norm_pack(kernel_shape,m,st,d_H,l.hc_attn_norm,d_hn,desc.rms_eps,d_act,act_stride);
                    else {
                        geometry::norm(kernel_shape,m,st,d_H,l.hc_attn_norm,d_hn,4,desc.H,K,desc.rms_eps);
                        quant::k_quantize_acts<<<dim3((K+255)/256,m),256,0,st>>>(d_hn,d_act,K,K,act_stride);
                    }
                }
                ok=ok && cudaEventRecord(b,st)==cudaSuccess;
                if(i<2) ok=ok &&
                    cudaMemcpyAsync(data.data(),d_hn,fbytes,cudaMemcpyDeviceToHost,st)==cudaSuccess &&
                    cudaMemcpy2DAsync(data.data()+fbytes,pitch,d_act,act_stride*sizeof(quant::QAct32),
                                      pitch,m,cudaMemcpyDeviceToHost,st)==cudaSuccess;
                ok=ok && cudaStreamSynchronize(st)==cudaSuccess &&
                   cudaEventElapsedTime(&times[arm][i/2],a,b)==cudaSuccess;
            }
            for(auto &series:times) std::sort(series,series+5);
            norm_packed[m]=ok && ref==candidate && times[1][2]<.97f*times[0][2];
            if(norm_packed[m]) mask|=1u<<(m-1);
        }
        for (int m = 9; m <= MAX_B; ++m) norm_packed[m] = norm_packed[8];
        cudaEventDestroy(a); cudaEventDestroy(b);
        logger.logf("INFO","AutoTune fused RMS+activation widths mask=0x%x",mask);
        return ok;
    }

    bool tune_hc_pair() {
        const char *mode=getenv("WIZZA_Q4_HC_PAIR");
        int major=0;
        if(!fused_hc_down || (mode && !atoi(mode)) ||
           cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device_ord)!=cudaSuccess ||
           major<8 || (reinterpret_cast<uintptr_t>(d_act)&7u)) return true;
        const int C=desc.hc_count, K=desc.H*C, R=desc.hc_lowrank;
        const auto &l=dev_layers.front();
        if(l.ty_hc_attn_down!=8 || (l.ty_hc_attn_inject!=8 && l.ty_hc_attn_inject!=30) || (K&31) || act_stride<K/32) return true;
        std::vector<float> input(size_t(K)*8);
        for(size_t i=0;i<input.size();i++) input[i]=float(int(i*17%101)-50)/51.f;
        auto st=streams.compute;
        if(cudaMemcpyAsync(d_hn,input.data(),input.size()*4,cudaMemcpyHostToDevice,st)!=cudaSuccess) return false;
        quant::k_quantize_acts<<<dim3((K+255)/256,8),256,0,st>>>(d_hn,d_act,K,K,act_stride);
        cudaEvent_t a=nullptr,b=nullptr;
        if(cudaEventCreate(&a)!=cudaSuccess || cudaEventCreate(&b)!=cudaSuccess) {
            if(a) cudaEventDestroy(a);
            cudaGetLastError(); return cudaStreamSynchronize(st)==cudaSuccess;
        }
        unsigned mask=0;
        for(int m=1;m<=8;m++) {
            std::vector<float> baseline(m*(R+C)), candidate(baseline.size());
            float times[2][5]={};
            for(int pass=0;pass<5;pass++) for(int arm=0;arm<2;arm++) {
                const int staged=arm^(pass&1);
                auto &out=staged?candidate:baseline;
                cudaEventRecord(a,st);
                for(int rep=0;rep<8;rep++)
                    core_v3::launch_hc_down_silu_inject(8,l.hc_attn_down,l.ty_hc_attn_inject,l.hc_attn_inject,
                        R,C,K,m,d_hn,d_act,act_stride,d_hc_down,d_hc_inj,st,staged!=0);
                cudaEventRecord(b,st);
                if(!pass) {
                    cudaMemcpyAsync(out.data(),d_hc_down,m*R*4,cudaMemcpyDeviceToHost,st);
                    cudaMemcpyAsync(out.data()+m*R,d_hc_inj,m*C*4,cudaMemcpyDeviceToHost,st);
                }
                if(cudaStreamSynchronize(st)!=cudaSuccess ||
                   cudaEventElapsedTime(&times[staged][pass],a,b)!=cudaSuccess) {
                    cudaEventDestroy(a); cudaEventDestroy(b); return false;
                }
            }
            for(auto &t:times) std::sort(t,t+5);
            staged_hc[m]=memcmp(baseline.data(),candidate.data(),baseline.size()*4)==0 &&
                times[1][2]<.97f*times[0][2];
            if(staged_hc[m]) mask|=1u<<m;
        }
        cudaEventDestroy(a); cudaEventDestroy(b);
        logger.logf("INFO","HC Q8 staged width mask=%x",mask);
        return true;
    }

    void reset() {
        if(!join_repair()) graph_fault=true;
        drain_swaps();
        ready_rows=ready_k=shortlist=0;
        last_logit_rows=0;
        logits_valid=false;
        need_full_logits=false;
        post_prefill_refill.clear();
        post_prefill_cursor=0;
        pos = 0;
        ctrl.context_used = 0;
        ctrl.prefix_reused_tokens = 0;
        verify_pending = recording_verify = false;
        selector_rows = 0;
        draft_policy.reset_prompt();
        graph_fault = false;
        ctrl.reset_cancel();
        swap_pass=0;
        commit_promos.clear();
        ple_tok_hist[0] = desc.ple_eos_id;
        ple_tok_hist[1] = desc.ple_eos_id;
        const int HC_DIM = desc.hc_count * desc.H;
        const int conv_dim = 2 * desc.ssm_n_kh * desc.ssm_head_d + desc.ssm_inner;
        cudaMemsetAsync(d_ple_conv_hist, 0, size_t(9) * HC_DIM * sizeof(float), streams.compute);
        cudaMemsetAsync(d_gdn_S, 0, size_t(desc.n_gdn_layers) * desc.ssm_n_vh * desc.ssm_head_d * desc.ssm_head_d * sizeof(float), streams.compute);
        cudaMemsetAsync(d_gdn_conv, 0, size_t(desc.n_gdn_layers) * 3 * conv_dim * sizeof(float), streams.compute);
        cudaMemsetAsync(d_idx_tail, 0, size_t(desc.n_qsa_layers) * desc.idx_compress * desc.idx_head_d * sizeof(float), streams.compute);
        if (drafter.loaded) drafter.reset();
        if (promo_pending) {
            cudaStreamSynchronize(streams.transfer);
            promo_pending = false;
        }
        cudaStreamSynchronize(streams.compute);
    }

    bool open_draft(const std::string &pack_path, const std::string &vocab_path, std::string &err) {
        if (drafter.loaded || verify_pending) { err="A draft is already active"; return false; }
        if (!drafter.load(pack_path, vocab_path, err)) {
            drafter.destroy();
            cudaGetLastError();
            return false;
        }
        if (drafter.H != desc.H || drafter.vocab_size != desc.vocab_size || drafter.block_size < 2 || drafter.block_size > MAX_B) {
            drafter.destroy();
            err = "DFlash2 incompatible hidden size or block size";
            return false;
        }
        if (!taps.configure(desc.n_layers, desc.H, drafter.tap_layers, tap_override)) {
            drafter.destroy();
            err = "Invalid DFlash2 tap layout for target";
            return false;
        }
        logger.logf("INFO", "DFlash2 feature capture %s, first layer %d, last layer %d",
                    taps.kind == DraftTaps::BlockInput ? "next-block input" :
                    taps.kind == DraftTaps::PostMean ? "post-layer mean" : "pre-layer mean",
                    drafter.tap_layers.front() + (taps.kind == DraftTaps::BlockInput),
                    drafter.tap_layers.back() + (taps.kind == DraftTaps::BlockInput));
        const int HC_DIM = desc.hc_count * desc.H;
        const int conv_dim = 2 * desc.ssm_n_kh * desc.ssm_head_d + desc.ssm_inner;
        size_t vb = 0;
        auto add_v = [&](size_t b) { vb = mem::align_up(vb) + mem::align_up(b); };
        add_v(size_t(9) * HC_DIM * 4);
        add_v(size_t(desc.n_gdn_layers) * desc.ssm_n_vh * desc.ssm_head_d * desc.ssm_head_d * 4);
        add_v(size_t(desc.n_gdn_layers) * 3 * conv_dim * 4);
        add_v(size_t(desc.n_qsa_layers) * desc.idx_compress * desc.idx_head_d * 4);
        add_v(size_t(MAX_B) * HC_DIM * 4);
        add_v(size_t(desc.n_gdn_layers) * MAX_B * conv_dim * 4);
        add_v(size_t(desc.n_gdn_layers) * MAX_B * desc.ssm_n_vh * 4);
        add_v(size_t(desc.n_gdn_layers) * MAX_B * desc.ssm_n_vh * 4);
        add_v(size_t(desc.n_qsa_layers) * MAX_B * desc.idx_head_d * 4);
        vb += (1u << 20);
        if (verify_arena.init(device_ord, vb) == WIZZA_OK) {
            auto af = [&](size_t cnt) { return static_cast<float *>(verify_arena.alloc(cnt * 4)); };
            d_bak_ple_conv  = af(size_t(9) * HC_DIM);
            d_bak_gdn_S     = af(size_t(desc.n_gdn_layers) * desc.ssm_n_vh * desc.ssm_head_d * desc.ssm_head_d);
            d_bak_gdn_conv  = af(size_t(desc.n_gdn_layers) * 3 * conv_dim);
            d_bak_idx_tail  = af(size_t(desc.n_qsa_layers) * desc.idx_compress * desc.idx_head_d);
            d_rep_ple_gvn   = af(size_t(MAX_B) * HC_DIM);
            d_rep_gdn_qkv   = af(size_t(desc.n_gdn_layers) * MAX_B * conv_dim);
            d_rep_gdn_alpha = af(size_t(desc.n_gdn_layers) * MAX_B * desc.ssm_n_vh);
            d_rep_gdn_beta  = af(size_t(desc.n_gdn_layers) * MAX_B * desc.ssm_n_vh);
            d_rep_idx_k     = af(size_t(desc.n_qsa_layers) * MAX_B * desc.idx_head_d);
        }
        if (!d_bak_ple_conv || !d_bak_gdn_S || !d_bak_gdn_conv || !d_bak_idx_tail ||
            !d_rep_ple_gvn || !d_rep_gdn_qkv || !d_rep_gdn_alpha || !d_rep_gdn_beta || !d_rep_idx_k) {
            d_bak_gdn_S = nullptr;
            drafter.destroy();
            verify_arena.destroy();
            cudaGetLastError();
            err="DFlash2 verification storage unavailable, using target only";
            return false;
        }
        static_assert(MAX_B==16,"commit scratch stride");
        const char *batch=getenv("WIZZA_Q4_BATCH_COMMIT");
        if(!commit_table && desc.n_gdn_layers>0 && desc.n_qsa_layers>0 && (!batch || atoi(batch))) {
            std::vector<CommitWeights> table(std::max(desc.n_gdn_layers,desc.n_qsa_layers));
            for(int l=0;l<desc.n_layers;++l) {
                const auto &a=dev_layers[l];
                if(a.is_gdn) {
                    auto &g=table[desc.layer_to_gdn[l]];
                    g.conv=a.ssm_conv1d; g.a=a.ssm_a; g.bias=a.ssm_dt_bias; g.norm=a.ssm_norm;
                } else table[desc.layer_to_qsa[l]].index=a.idx_k_norm;
            }
            size_t bytes=table.size()*sizeof(CommitWeights);
            if(cudaMalloc(&commit_table,bytes)!=cudaSuccess ||
               cudaMemcpy(commit_table,table.data(),bytes,cudaMemcpyHostToDevice)!=cudaSuccess) {
                if(commit_table) cudaFree(commit_table);
                commit_table=nullptr; cudaGetLastError();
            }
        }
        const char *early=getenv("WIZZA_Q4_EARLY_DRAFT");
        if(!repair && commit_table && (!early || atoi(early))) {
            if(cudaStreamCreateWithFlags(&repair,cudaStreamNonBlocking)!=cudaSuccess ||
               cudaEventCreateWithFlags(&repaired,cudaEventDisableTiming)!=cudaSuccess) {
                if(repair) cudaStreamDestroy(repair);
                repair=nullptr; cudaGetLastError();
            }
        }
        logger.logf("INFO","Verified prefix replay: grouped=%d overlap=%d",int(commit_table!=nullptr),int(repair!=nullptr));
        // Pre-cache mask token embedding
        cached_mask_emb.resize(desc.H);
        cached_mask_tok = drafter.mask_token;
        {
            const uint64_t emb_rb = loader::row_bytes(desc.token_embd.type_id, desc.H);
            const auto &emb_mf = gm.shards[desc.token_embd.shard_idx];
            std::vector<uint8_t> raw(static_cast<size_t>(emb_rb));
            int mt = (cached_mask_tok >= 0 && cached_mask_tok < desc.vocab_size) ? cached_mask_tok : 0;
            emb_mf.pread_exact(desc.token_embd.abs_offset + uint64_t(mt) * emb_rb, raw.data(), raw.size());
            quant::host_dequant_row(desc.token_embd.type_id, raw.data(), cached_mask_emb.data(), desc.H);
        }

        size_t df_free=0,df_total=0;
        cudaMemGetInfo(&df_free,&df_total);
        logger.logf("INFO","DFlash2 headroom before selector %zu MiB",df_free>>20);
        drafter.prepare_gpu_selector();
        ctrl.draft_window_active = static_cast<uint32_t>(drafter.block_size - 1);
        logger.logf("INFO", "Loaded DFlash2 drafter (%s): %dL block=%d causal=%d sel=%s taps=%zu draft_vocab=%zu",
                    pack_path.c_str(), drafter.n_layers, drafter.block_size, drafter.is_causal,
                    drafter.gpu_selector_ready() ? "cuda" : (drafter.has_candidate_selector() ? "host-mmap" : "off"),
                    drafter.tap_layers.size(), drafter.h_draft_vocab.size());
        return true;
    }

    static constexpr int TILE=64;
    float *banks=nullptr;
    bool embed_rows(const int *tokens,int M,int64_t *hist,float *emb,float *ple) {
        const int H=desc.H;
        const uint64_t emb_rb = loader::row_bytes(desc.token_embd.type_id, H);
        const auto &emb_mf = gm.shards[desc.token_embd.shard_idx];
        uint8_t raw_emb_stack[10240];
        if(emb_rb>sizeof(raw_emb_stack)) return false; // fits up to H=2560*4
        if (desc.has_ple && ple_engine.is_open()) {
            std::string perr;
            if (!ple_engine.gather_batch(tokens, M, hist, ple, perr)) {
                set_q4_err(perr);
                return false;
            }
            for (int m = 0; m < M; ++m) {
                int tok = tokens[m];
                if (tok < 0 || tok >= desc.vocab_size) tok = 0;
                const uint8_t *src = emb_mf.mapped
                    ? (emb_mf.mapped + desc.token_embd.abs_offset + uint64_t(tok) * emb_rb)
                    : (emb_mf.pread_exact(desc.token_embd.abs_offset + uint64_t(tok) * emb_rb, raw_emb_stack, size_t(emb_rb)), raw_emb_stack);
                quant::host_dequant_row(desc.token_embd.type_id, src, emb + size_t(m) * H, H);
            }
            return true;
        }
        for (int m = 0; m < M; ++m) {
            int tok = tokens[m];
            if (tok < 0 || tok >= desc.vocab_size) tok = 0;
            const uint8_t *src = emb_mf.mapped
                ? (emb_mf.mapped + desc.token_embd.abs_offset + uint64_t(tok) * emb_rb)
                : (emb_mf.pread_exact(desc.token_embd.abs_offset + uint64_t(tok) * emb_rb, raw_emb_stack, size_t(emb_rb)), raw_emb_stack);
            quant::host_dequant_row(desc.token_embd.type_id, src, emb + size_t(m) * H, H);
            if (desc.has_ple) {
                desc.ple_lookup_one(gm, tok, hist, ple + size_t(m) * H);
            }
        }
        return true;
    }
    // Core batched forward pass for `M` tokens (`1 <= M <= MAX_B`) starting at `pos`.
    size_t fixed_pool_bytes=0;
    bool column_gdn=getenv("WIZZA_Q4_COLUMN_GDN") && atoi(getenv("WIZZA_Q4_COLUMN_GDN"));
    int split_min=getenv("WIZZA_Q4_SPLIT") ? atoi(getenv("WIZZA_Q4_SPLIT")) : 0;
#include "qwen4_layer.inl"
#include "qwen4_prefill.inl"

    bool forward_batch(const int *tokens, int M, bool compute_all_logits, int *out_greedy, bool is_prefill = false, bool skip_head = false, const float *prepared=nullptr) {
        if(!join_repair()) return false;
        if (M <= 0 || M > MAX_B || !reserve_rows(pos+M)) return false;
        if (recording_verify) verify_routes.clear();
        else age_cache(M);
        const int H = desc.H;
        const int C = desc.hc_count;
        const int HC_DIM = C * H;
        cudaStream_t st = streams.compute;
        cudaStream_t tx = streams.transfer;

        if(!prepared && !embed_rows(tokens,M,ple_tok_hist,h_emb_buf,h_ple_buf)) return false;
        if(prepared && desc.has_ple) {
            for(int i=0;i<M;++i) {
                ple_tok_hist[0]=ple_tok_hist[1];
                ple_tok_hist[1]=unsigned(tokens[i])<unsigned(desc.vocab_size)?tokens[i]:0;
            }
        }
        if(upload_failed) {set_q4_err("Expert transfer failed"); return false;}
        if (promo_pending) {
            cudaStreamWaitEvent(st, promo_done, 0);
            promo_pending = false;
        }
        cudaMemcpyAsync(d_emb, prepared?prepared:h_emb_buf, size_t(M) * H * sizeof(float), cudaMemcpyHostToDevice, st);
        if (desc.has_ple) {
            cudaMemcpyAsync(d_ple_emb, prepared?prepared+size_t(TILE)*H:h_ple_buf, size_t(M) * H * sizeof(float), cudaMemcpyHostToDevice, st);
        }
        k_expand_streams<<<dim3((HC_DIM + 255) / 256, M), 256, 0, st>>>(d_emb, d_H, H, C, H, HC_DIM);

        auto quant_acts = [&](const float *x, int width, int stride) {
            quant::k_quantize_acts<<<dim3((width + 255) / 256, M), 256, 0, st>>>(x, d_act, width, stride, act_stride);
        };
        const quant::QAct32 *act_ptr = d_act;
        pending_promos.clear();
        split_table_dirty = false;
        uint64_t win_cpu_bytes = 0;
        double win_cpu_sec = 0.0;

        // Width and phase determine both target work and callback overhead.
        // Cold and mixed fallback kernels never enter the graph competition.
        using Race=runtime::DispatchRace;
        auto &race=dispatch[is_prefill?0:recording_verify?1:2][M];
        // Trunk graph (`cudaLaunchHostFunc`) cannot use PCIe-GPU cold-miss split; keep
        // high-miss speculative verify batches (M >= 4 with split enabled) on Prefix/Partial!
        // The mailbox only signals CPU work. It does not implement the
        // on-demand PCIe split, so compare trunk only outside the split path.
        const bool can_trunk = !(recording_verify && M >= 4 && split_min > 0);
        race.set_allow_trunk(can_trunk);
        if(graph_auto) race.advance(recording_verify,pos,unsigned(exp_slots_used),unsigned(exp_slot_count));
        const bool trial=graph_auto && race.measuring();
        if(graph_auto) {
            layer_graph=race.choice()==Race::Prefix;
            full_graph=race.choice()==Race::Trunk;
        }
        auto &wt=weights[is_prefill?0:recording_verify?1:2][M];
        const bool testing_weights=weight_mode<0 && graph_auto && race.settled() && wt.active();
        const bool warm=weight_mode>=0 ? weight_mode!=0 : (graph_auto && race.settled() && wt.arm());
        auto graph_clock=(trial || testing_weights) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        bool any_capture=false;
        graph_fault=false;
        // Sparse grids grow by buckets. The tail is masked by the exact
        // per-query position, including when a window crosses top_k.
        const int stride_groups=max_ctx/desc.idx_compress;
        const int count_groups=(pos+M)/desc.idx_compress;
        const int bucket = pos+M<=desc.idx_top_k ? 0 :
            std::min(stride_groups, ((count_groups+255)/256)*256);
        const bool captured=full_graph || layer_graph;
        // A short prompt remainder or a single rejected width does not
        // justify 40-48 new graph instances. Keep graph positional addressing
        // on the direct path and give repeated widths normal admission.
        unsigned &width_visits=seen_width[recording_verify?1:0][M];
        if(width_visits<3) ++width_visits;
        const bool cold_width=compact_prefix && layer_graph && M!=PREFILL_B && M!=MAX_B && width_visits<3;
        const QsaPosition origin(pos,captured ? d_graph_pos : nullptr);
        if (captured) {
            if(full_graph) ++graph_windows;
            if(cudaMemcpyAsync(d_graph_pos,&pos,sizeof(pos),cudaMemcpyHostToDevice,st)!=cudaSuccess) return false;
        }
        // On small verify batches capture the dependency chain across
        // the layer boundary. Pinned output belongs to the CPU until
        // this launch. Its next writer runs only after d2h_done.
        const bool joined=inline_routes && layer_graph && !route_sig.host &&
            M>1 && (join_split || (!split_min && !(capture_taps && taps.kind==DraftTaps::PostMean)));
        if(joined) ++joined_batches;
        // A PostMean tap observes the completed layer, including CPU and split
        // experts. In the joined graph it belongs to the following prefix,
        // before project_layer mutates d_H. The last layer drains explicitly.
        auto post_mean=[&](int l) {
            if(capture_taps && taps.kind==DraftTaps::PostMean && drafter.loaded && l<64 && taps.slot[l]>=0) {
                int stride=int(drafter.tap_layers.size())*H;
                k_hc_mean_streams<<<dim3((H+255)/256,M),256,0,st>>>(
                    d_H,drafter.d_ctx_feat+size_t(taps.slot[l])*H,H,C,HC_DIM,stride);
            }
        };
        const size_t output_bytes=size_t(M)*H*sizeof(float);
        auto merge_cpu=[&]() {
            if(cudaMemcpyAsync(d_cpu_out,h_cpu_out,output_bytes,cudaMemcpyHostToDevice,st)!=cudaSuccess)
                graph_fault=true;
            k_hc_write_inject_add_cpu<<<dim3((HC_DIM+255)/256,M),256,0,st>>>(
                d_H,d_sub_out,d_cpu_out,d_hc_inj,H,C,HC_DIM,H,C);
        };
        auto trunk = [&]() {
        inside_trunk=full_graph;
        // 2. Trunk Layers `0 .. n_layers - 1`
        for (int l = 0; l < desc.n_layers; ++l) {
            const auto &DL = dev_layers[l];

            const bool can_cpu_overlap = cpu_overlap_enabled &&
                DL.host_gate_base && DL.host_up_base && DL.host_down_base;
            const size_t route_bytes=sizeof(RouteBatch)+(can_cpu_overlap?output_bytes:0);
            // Joined verify only. Pointers are stable across graph replay. After
            // the D2H copy, publish readiness before launching resident experts.
            // No GPU wait on the CPU and no separate event per layer.
            const bool notify_hits=joined && recording_verify && prefix_signal.host && can_cpu_overlap &&
                DL.gate_ty==DL.up_ty && quant::has_fast_dp4a(DL.gate_ty) &&
                quant::has_fast_dp4a(DL.down_ty);
            if(notify_hits) {
                // Single outstanding notification. The previous wait observed
                // the only GPU store before this host thread can arm it again.
                volatile runtime::Exchange *x=prefix_signal.host;
                x->ready=0;
                std::atomic_thread_fence(std::memory_order_seq_cst);
            }
            auto device_layer = [&]() {
                if(joined && l) { merge_cpu(); post_mean(l-1); }
                project_layer(l,M,captured,bucket,count_groups,origin,st,d_H,d_ple_emb,
                              drafter.d_ctx_feat,d_slot_ptr+size_t(l)*desc.n_experts,pos);
                if(joined && cudaMemcpyAsync(host_routes,device_routes,route_bytes,
                                            cudaMemcpyDeviceToHost,st)!=cudaSuccess) graph_fault=true;
                if(notify_hits) {
                    runtime::route_signal<<<1,1,0,st>>>(prefix_signal.device,1u);
                    routed_hits(l,M,H,st,d_slot_ptr+size_t(l)*desc.n_experts);
                }
            };
            if (!layer_graph || cold_width) device_layer();
            else {
                const auto key=runtime::LayerDispatch::key(l,M,DL.is_gdn ? 0 : bucket,
                    capture_taps,recording_verify,(!compact_prefix || DL.is_gdn) && d_gdn_S!=initial_gdn) | (uint64_t(joined)<<7) | (uint64_t(notify_hits)<<6);
                if (!layers.submit(key,st,device_layer,&any_capture)) { graph_fault=true; break; }
            }
            if(!joined && (cudaEventRecord(router_ready,st)!=cudaSuccess ||
               cudaStreamWaitEvent(tx,router_ready,0)!=cudaSuccess ||
               cudaMemcpyAsync(host_routes,device_routes,route_bytes,cudaMemcpyDeviceToHost,tx)!=cudaSuccess))
                graph_fault=true;
            unsigned sig_tag = 0;
            if (full_graph) {
                if(mailbox.host) mailbox.submit(tx,l+1);
                else if (cudaLaunchHostFunc(tx,dispatch_misses,&work[M][l]) != cudaSuccess) graph_fault=true;
                cudaMemcpyAsync(d_cpu_out,h_cpu_out,size_t(M)*H*sizeof(float),cudaMemcpyHostToDevice,tx);
                if (cudaEventRecord(cpu_out_ready,tx) != cudaSuccess) graph_fault=true;
            } else if (notify_hits) {
                ++signaled_layers;
                // Flush WDDM batching without blocking on resident experts.
                auto rc=cudaStreamQuery(st);
                if(rc!=cudaSuccess && rc!=cudaErrorNotReady) {graph_fault=true; break;}
            } else if (route_sig.host) {
                sig_tag = route_sig.signal_ready(tx);
            } else if (cudaEventRecord(d2h_done, joined ? st : tx)!=cudaSuccess) graph_fault=true;

            auto shared = [&]() {
                shared_expert(l,M,H,st);
            };
            auto warm_next=[&](){
                if(!warm || l+1>=desc.n_layers) return;
                const auto &next=dev_layers[l+1];
                const size_t bytes=std::min<size_t>(size_t(1)<<20,
                    size_t(loader::row_bytes(next.ty_hc_attn_down, HC_DIM))*desc.hc_lowrank);
                if(next.hc_attn_down && bytes)
                    warm_projection<<<unsigned((bytes+32767)/32768),256,0,st>>>(
                        reinterpret_cast<const unsigned char *>(next.hc_attn_down),bytes);
            };
            const bool can_fused_m1 = (M == 1 && can_cpu_overlap && DL.gate_ty == DL.up_ty &&
                                       quant::has_fast_dp4a(DL.gate_ty) && quant::has_fast_dp4a(DL.down_ty));
            const uint8_t *const *layer_d_slots = d_slot_ptr + size_t(l) * desc.n_experts;

            if (can_fused_m1) {
                replay(l*MAX_B+M,st,[&]() {
                shared();
                // M=1 path: Queue ALL VRAM-hit routed experts + Shared Expert onto GPU
                // BEFORE CPU even waits for `d2h_done`! Only 4 kernel launches total for the ENTIRE MoE block!
                k_compute_shexp_gate_scalar<<<1, 256, 0, st>>>(
                    d_h_in, DL.ffn_gate_inp_shexp, d_sh_gate_s, H, H, DL.ty_ffn_gate_inp_shexp);
                launch_moe_hits_gate_up_swiglu(
                    DL.gate_ty, layer_d_slots, d_router_ids, DL.off_u,
                    d_act, d_exp_gate, desc.moe_ffn, H, desc.n_used, st);
                k_moe_hits_quant_mid<<<dim3((desc.moe_ffn + 255) / 256, desc.n_used), 256, 0, st>>>(
                    layer_d_slots, d_router_ids, d_exp_gate, d_act_ffn, desc.moe_ffn, act_stride, desc.n_used);
                launch_moe_hits_down_add_shexp(
                    DL.down_ty, layer_d_slots, d_router_ids, d_router_wts, DL.off_d,
                    d_act_ffn, act_stride, d_sh_out, d_sh_gate_s, d_sub_out, H, desc.moe_ffn, desc.n_used, st);

                }, &any_capture);
                if (!full_graph) {
                // Meanwhile on CPU: wait ONLY for tiny 8 KB `d2h_done`, compute ONLY cold misses on 12 AVX2 cores!
                warm_next();
                { ProfileTimer t(timing?&host_block_ns:nullptr);
                  if (sig_tag) { if (!route_sig.wait_ready(tx, sig_tag)) graph_fault=true; }
                  else if (cudaEventSynchronize(d2h_done) != cudaSuccess) graph_fault=true; }
                CpuMissTask cpu_tasks[16];
                int n_cpu = 0;
                for (int k = 0; k < desc.n_used; ++k) {
                    int e = h_r_ids[k];
                    float w = h_r_wts[k];
                    int flat = l * desc.n_experts + e;
                    if(recording_verify) { count_route(flat); verify_routes.emplace_back(0,flat); }
                    else heat(flat);
                    if (h_slot_ptr[flat] != nullptr) {
                        record_hit(flat);
                    } else {
                        ++obs.expert_misses;
                        ++obs.expert_cpu_offloads;
                        CpuMissTask &tk = cpu_tasks[n_cpu++];
                        bool exp_dma_ok = false;
                        expert_host_ptrs(l, e, tk.wg, tk.wu, tk.wd, exp_dma_ok);
                        (void)exp_dma_ok;
                        tk.gate_ty = DL.gate_ty; tk.up_ty = DL.up_ty; tk.down_ty = DL.down_ty;
                        tk.gate_row_b = DL.gate_row_b; tk.up_row_b = DL.up_row_b; tk.down_row_b = DL.down_row_b;
                        tk.rows[0] = 0; tk.wts[0] = w; tk.cnt = 1;
                        if (exp_slots_used < exp_slot_count || h_exp_freq[flat] >= 8u) {
                            pending_promos.push_back(flat);
                        }
                    }
                }
                if (n_cpu > 0) {
                    { ProfileTimer t(timing?&cpu_run_ns:nullptr); cpu_moe.run_misses(h_x_in, 1, cpu_tasks, n_cpu, h_cpu_out); }
                    cudaMemcpyAsync(d_cpu_out, h_cpu_out, size_t(H) * sizeof(float), cudaMemcpyHostToDevice, tx);
                    if (cudaEventRecord(cpu_out_ready, tx) != cudaSuccess) graph_fault=true;
                    if (cudaStreamWaitEvent(st, cpu_out_ready, 0) != cudaSuccess) graph_fault=true;
                    k_hc_write_inject_add_cpu<<<dim3((HC_DIM + 255) / 256, 1), 256, 0, st>>>(
                        d_H, d_sub_out, d_cpu_out, d_hc_inj, H, C, HC_DIM, H, C);
                } else {
                    k_hc_write_inject<<<dim3((HC_DIM + 255) / 256, 1), 256, 0, st>>>(
                        d_H, d_sub_out, d_hc_inj, H, C, HC_DIM, H, C);
                }
                }
            } else {
                // BATCHED M=2..8 (Prefill / DFlash2 Verify) & Mixed-Quant Universal Path:
                // Fused 3-launch on-GPU multi-hit kernel (ZERO pageable H2D, ZERO gather/scatter!)
                // overlapped in parallel with 12-core AVX2 CPU cold misses!
                const bool can_fused_batch = (can_cpu_overlap && DL.gate_ty == DL.up_ty &&
                                              quant::has_fast_dp4a(DL.gate_ty) && quant::has_fast_dp4a(DL.down_ty));
                if (can_fused_batch) {
                    if(!notify_hits && cold_width) routed_hits(l,M,H,st,layer_d_slots);
                    else if(!notify_hits) replay(l*MAX_B+M,st,[&]() {
                        routed_hits(l,M,H,st,layer_d_slots);
                    }, &any_capture);
                } else {
                    shared();
                    cudaMemsetAsync(d_sub_out, 0, size_t(M) * H * sizeof(float), st);
                    k_add_shared_expert<<<M, 256, 0, st>>>(
                        d_h_in, static_cast<const float *>(DL.ffn_gate_inp_shexp), d_sh_out, d_sub_out,
                        H, H, DL.ty_ffn_gate_inp_shexp);
                }

                if (!full_graph) {
                warm_next();
                { ProfileTimer t(timing?&host_block_ns:nullptr);
                  if (notify_hits) {
                      if(!prefix_signal.wait_ready(st,1u)) { graph_fault=true; break; }
                  } else if (sig_tag) { if (!route_sig.wait_ready(tx, sig_tag)) graph_fault=true; }
                  else if (cudaEventSynchronize(d2h_done) != cudaSuccess) graph_fault=true; }

                struct ExpTask {
                    int exp_id;
                    int rows[MAX_B];
                    float wts[MAX_B];
                    int cnt = 0;
                };
                ExpTask tasks[MAX_B * 10];
                int n_tasks = 0;
                std::fill(lookup.begin(),lookup.end(),-1);
                for (int m = 0; m < M; ++m) {
                    for (int k = 0; k < desc.n_used; ++k) {
                        int e = h_r_ids[m * desc.n_used + k];
                        float w = h_r_wts[m * desc.n_used + k];
                        int flat = l * desc.n_experts + e;
                        if(recording_verify) { count_route(flat); verify_routes.emplace_back(m,flat); }
                        else heat(flat);
                        // Resident routes were already grouped on the device.
                        // Preserve LFU and per-route counters but construct host
                        // tasks only for the remaining CPU/PCIe candidates.
                        if(can_fused_batch && (host_routes->resident[m] & (1u<<k))) {
                            if(lookup[e]!=-2) { record_hit(flat); lookup[e]=-2; }
                            continue;
                        }
                        int found=lookup[e];
                        if (found < 0) {
                            found = lookup[e] = n_tasks++;
                            tasks[found].exp_id = e;
                            tasks[found].cnt = 0;
                        }
                        int ci = tasks[found].cnt++;
                        tasks[found].rows[ci] = m;
                        tasks[found].wts[ci] = w;
                    }
                }

                CpuMissTask cpu_tasks[MAX_B * 10];
                int n_cpu = 0;
                int gpu_miss_idx[MAX_B * 10];
                int n_gpu_miss = 0;

                auto run_gpu_expert = [&](const ExpTask &tk, const uint8_t *w_base) {
                    const uint8_t *wg = w_base;
                    const uint8_t *wu = w_base + DL.off_u;
                    const uint8_t *wd = w_base + DL.off_d;
                    if (tk.cnt == 1) {
                        int m = tk.rows[0];
                        float w = tk.wts[0];
                        const float *xm = d_h_in + size_t(m) * H;
                        const quant::QAct32 *am = d_act + size_t(m) * act_stride;
                        if (DL.gate_ty == DL.up_ty &&
                            quant::launch_gemv_dual_swiglu_m<1>(DL.gate_ty, wg, wu, desc.moe_ffn, H, am, act_stride, d_exp_gate, desc.moe_ffn, st)) {
                        } else {
                            quant::launch_gemv_m<1>(DL.gate_ty, wg, desc.moe_ffn, H, xm, H, am, act_stride, d_exp_gate, desc.moe_ffn, false, 1.0f, st);
                            quant::launch_gemv_m<1>(DL.up_ty,   wu, desc.moe_ffn, H, xm, H, am, act_stride, d_exp_up,   desc.moe_ffn, false, 1.0f, st);
                            k_swiglu_mul<<<dim3((desc.moe_ffn + 255) / 256, 1), 256, 0, st>>>(d_exp_gate, d_exp_up, d_exp_gate, desc.moe_ffn, desc.moe_ffn);
                        }
                        quant::k_quantize_acts<<<dim3((desc.moe_ffn + 255) / 256, 1), 256, 0, st>>>(d_exp_gate, d_act_ffn, desc.moe_ffn, desc.moe_ffn, act_stride);
                        quant::launch_gemv_m<1>(DL.down_ty, wd, H, desc.moe_ffn, d_exp_gate, desc.moe_ffn, d_act_ffn, act_stride,
                                                d_sub_out + size_t(m) * H, H, true, w, st);
                    } else {
                        int cnt = tk.cnt;
                        cudaMemcpyAsync(d_gather_rows, tk.rows, size_t(cnt) * sizeof(int), cudaMemcpyHostToDevice, st);
                        cudaMemcpyAsync(d_gather_wts,  tk.wts,  size_t(cnt) * sizeof(float), cudaMemcpyHostToDevice, st);
                        k_gather_rows<<<dim3((H + 255) / 256, cnt), 256, 0, st>>>(d_h_in, d_gather_rows, d_exp_x, H, cnt);
                        quant::k_quantize_acts<<<dim3((H + 255) / 256, cnt), 256, 0, st>>>(d_exp_x, d_act_ffn, H, H, act_stride);
                        if (DL.gate_ty == DL.up_ty &&
                            quant::launch_gemv_dual_swiglu(DL.gate_ty, wg, wu, desc.moe_ffn, H, cnt, d_act_ffn, act_stride, d_exp_gate, desc.moe_ffn, st)) {
                        } else {
                            quant::launch_gemv(DL.gate_ty, wg, desc.moe_ffn, H, cnt, d_exp_x, H, d_act_ffn, act_stride, d_exp_gate, desc.moe_ffn, false, 1.0f, st);
                            quant::launch_gemv(DL.up_ty,   wu, desc.moe_ffn, H, cnt, d_exp_x, H, d_act_ffn, act_stride, d_exp_up,   desc.moe_ffn, false, 1.0f, st);
                            k_swiglu_mul<<<dim3((desc.moe_ffn + 255) / 256, cnt), 256, 0, st>>>(d_exp_gate, d_exp_up, d_exp_gate, desc.moe_ffn, desc.moe_ffn);
                        }
                        quant::k_quantize_acts<<<dim3((desc.moe_ffn + 255) / 256, cnt), 256, 0, st>>>(d_exp_gate, d_act_ffn, desc.moe_ffn, desc.moe_ffn, act_stride);
                        quant::launch_gemv(DL.down_ty, wd, H, desc.moe_ffn, cnt, d_exp_gate, desc.moe_ffn, d_act_ffn, act_stride, d_exp_out, H, false, 1.0f, st);
                        k_scatter_add_weighted<<<dim3((H + 255) / 256, cnt), 256, 0, st>>>(d_exp_out, d_gather_rows, d_gather_wts, d_sub_out, H, cnt);
                    }
                };
                if (can_fused_batch) {
                    // Dynamic PCIe-GPU cold-miss split (Wizza Core v4): balances cold misses between
                    // parallel PCIe->GPU compute and physical-core-pinned CPU workers!
                    // Multi-token misses (cnt >= 2) are prioritized first for maximum GPU compute reuse,
                    // followed by highest-frequency misses for zero-copy ADAPT_FETCH=2 cache admission.
                    int cand_idx[MAX_B * 10];
                    int n_cand = 0;
                    int n_multi = 0;
                    int n_dma_cand = 0;
                    if (!full_graph && h_split_hits && d_split_hits && (pcie_share.enabled || split_min > 0)) {
                        for (int t = 0; t < n_tasks; ++t) {
                            int flat = l * desc.n_experts + tasks[t].exp_id;
                            if (h_slot_ptr[flat] == nullptr) {
                                if (pcie_share.enabled || tasks[t].cnt >= split_min) {
                                    cand_idx[n_cand++] = t;
                                    if (tasks[t].cnt >= 2) ++n_multi;
                                    if (DL.dma_ok || (!h_ram_dma_ok.empty() && h_ram_dma_ok[flat])) ++n_dma_cand;
                                }
                            }
                        }
                        const bool eff_dma = DL.dma_ok || (partial_dma_registered && n_cand > 0 && n_dma_cand * 2 >= n_cand);
                        int want_gpu = pcie_share.enabled
                            ? pcie_share.pick_gpu_count(n_cand, N_SPLIT_DEV, n_multi, M, DL.total_exp_bytes, eff_dma)
                            : std::min(n_cand, N_SPLIT_DEV);
                        if (want_gpu > 0) {
                            if (n_cand > want_gpu) {
                                std::partial_sort(cand_idx, cand_idx + want_gpu, cand_idx + n_cand,
                                    [&](int a, int b) {
                                        if (tasks[a].cnt != tasks[b].cnt) return tasks[a].cnt > tasks[b].cnt;
                                        return h_exp_freq[l * desc.n_experts + tasks[a].exp_id] >
                                               h_exp_freq[l * desc.n_experts + tasks[b].exp_id];
                                    });
                            }
                            for (int ci = 0; ci < want_gpu; ++ci) gpu_miss_idx[n_gpu_miss++] = cand_idx[ci];
                        }
                    }
                    for (int t = 0; t < n_tasks; ++t) {
                        int e = tasks[t].exp_id;
                        int flat = l * desc.n_experts + e;
                        const uint8_t *ptr = h_slot_ptr[flat];
                        if (ptr != nullptr) {
                            record_hit(flat);
                        } else {
                            ++obs.expert_misses;
                            bool is_gpu_split = false;
                            for (int gi = 0; gi < n_gpu_miss; ++gi) {
                                if (gpu_miss_idx[gi] == t) { is_gpu_split = true; break; }
                            }
                            if ((is_prefill && exp_slots_used < exp_slot_count) ||
                                (!recording_verify && h_exp_freq[flat] >= 2u)) {
                                pending_promos.push_back(flat);
                            }
                            if (is_gpu_split) continue;
                            ++obs.expert_cpu_offloads;
                            CpuMissTask &ct = cpu_tasks[n_cpu++];
                            bool exp_dma_ok = false;
                            expert_host_ptrs(l, e, ct.wg, ct.wu, ct.wd, exp_dma_ok);
                            (void)exp_dma_ok;
                            ct.gate_ty = DL.gate_ty; ct.up_ty = DL.up_ty; ct.down_ty = DL.down_ty;
                            ct.gate_row_b = DL.gate_row_b; ct.up_row_b = DL.up_row_b; ct.down_row_b = DL.down_row_b;
                            ct.cnt = tasks[t].cnt;
                            for (int c = 0; c < ct.cnt; ++c) { ct.rows[c] = tasks[t].rows[c]; ct.wts[c] = tasks[t].wts[c]; }
                        }
                    }
                } else {
                    for (int t = 0; t < n_tasks; ++t) {
                        int e = tasks[t].exp_id;
                        int flat = l * desc.n_experts + e;
                        const uint8_t *ptr = h_slot_ptr[flat];
                        if (ptr != nullptr) {
                            record_hit(flat);
                            run_gpu_expert(tasks[t], ptr);
                        } else {
                            ++obs.expert_misses;
                            if (can_cpu_overlap) {
                                ++obs.expert_cpu_offloads;
                                CpuMissTask &ct = cpu_tasks[n_cpu++];
                                bool exp_dma_ok = false;
                                expert_host_ptrs(l, e, ct.wg, ct.wu, ct.wd, exp_dma_ok);
                                (void)exp_dma_ok;
                                ct.gate_ty = DL.gate_ty; ct.up_ty = DL.up_ty; ct.down_ty = DL.down_ty;
                                ct.gate_row_b = DL.gate_row_b; ct.up_row_b = DL.up_row_b; ct.down_row_b = DL.down_row_b;
                                ct.cnt = tasks[t].cnt;
                                for (int c = 0; c < ct.cnt; ++c) { ct.rows[c] = tasks[t].rows[c]; ct.wts[c] = tasks[t].wts[c]; }
                                if ((is_prefill && exp_slots_used < exp_slot_count) || (!recording_verify && h_exp_freq[flat] >= 2u)) {
                                    pending_promos.push_back(flat);
                                }
                            } else {
                                gpu_miss_idx[n_gpu_miss++] = t;
                            }
                        }
                    }
                }
                const bool trace=cold_profile && recording_verify;
                if(trace) cold_tasks+=n_cpu;
                auto submit_split = [&]() {
                        ProfileTimer span(trace?&stage_ns:nullptr);
                        if (promo_pending_host) {
                            cudaEventSynchronize(promo_done);
                            promo_pending_host = false;
                        }
                        if (can_fused_batch && n_gpu_miss <= N_SPLIT_DEV && h_split_hits && d_split_hits) {
                            // Stage all `n_gpu_miss` experts + 1 pinned descriptor onto `tx`, chain 3 fused GPU
                            // kernels on `st`, and IMMEDIATELY start CPU `run_misses`!
                            // ADAPT_FETCH=2: stage directly into a free or completed-layer (< l) victim VRAM
                            // cache slot for ZERO-COPY permanent admission!
                            int mid_off = 0;
                            void *batch_dsts[N_SPLIT_DEV * 3];
                            const void *batch_srcs[N_SPLIT_DEV * 3];
                            size_t batch_lens[N_SPLIT_DEV * 3];
                            size_t batch_n = 0;
                            for (int mi = 0; mi < n_gpu_miss; ++mi) {
                                int t = gpu_miss_idx[mi];
                                int exp_id = tasks[t].exp_id;
                                int flat = l * desc.n_experts + exp_id;
                                uint8_t *dst_gpu = d_stage_fallback[mi];
                                if (pcie_share.adapt_fetch2 && h_slot_ptr[flat] == nullptr && exp_slot_count > 0) {
                                    int admit_slot = -1;
                                    if (exp_slots_used < exp_slot_count) {
                                        admit_slot = acquire_slot_for(DL.total_exp_bytes, false, 0);
                                    } else if (l > 0) {
                                        // Race-free victim scan: ONLY evict slots owned by ALREADY-COMPLETED layers `< l`!
                                        uint32_t min_f = 0xFFFFFFFFu;
                                        int best_s = -1;
                                        const uint32_t cand_f = h_exp_freq[flat] + uint32_t(tasks[t].cnt);
                                        for (int tr = 0; tr < 32; ++tr) {
                                            size_t s = (promo_clock++) % exp_slot_count;
                                            if (s >= peer_begin && s < peer_end) continue;
                                            if (!slot_cap.empty() && slot_cap[s] < DL.total_exp_bytes) continue;
                                            int owner = h_slot_to_exp[s];
                                            if (owner < 0 || (owner / desc.n_experts) >= l) continue;
                                            uint32_t f = h_exp_freq[owner];
                                            if (f < min_f) { min_f = f; best_s = int(s); }
                                        }
                                        if (best_s >= 0 && cand_f >= min_f + 2u) {
                                            int old_owner = h_slot_to_exp[best_s];
                                            if (old_owner >= 0) {
                                                h_slot_ptr[old_owner] = nullptr;
                                                h_exp_to_slot[old_owner] = -1;
                                            }
                                            admit_slot = best_s;
                                        }
                                    }
                                    if (admit_slot >= 0) {
                                        dst_gpu = pool_slots[admit_slot];
                                        h_slot_ptr[flat] = dst_gpu;
                                        h_exp_to_slot[flat] = admit_slot;
                                        h_slot_to_exp[admit_slot] = flat;
                                        split_table_dirty = true;
                                        ++pcie_share.direct_admits;
                                    }
                                }
                                const uint8_t *ewg = nullptr, *ewu = nullptr, *ewd = nullptr;
                                bool exp_dma_ok = false;
                                expert_host_ptrs(l, exp_id, ewg, ewu, ewd, exp_dma_ok);
                                if (exp_dma_ok && ewg && ewu && ewd && !peer.holds(dst_gpu) && batch_n + 3 <= N_SPLIT_DEV * 3) {
                                    if (ewu == ewg + DL.off_u && ewd == ewg + DL.off_d) {
                                        // Packed slot layout (partial_copy): 1 single contiguous DMA for Gate+Up+Down (3x fewer submits!)
                                        batch_dsts[batch_n] = dst_gpu;
                                        batch_srcs[batch_n] = ewg;
                                        batch_lens[batch_n] = DL.off_d + DL.down_exp_bytes;
                                        ++batch_n;
                                    } else {
                                        batch_dsts[batch_n] = dst_gpu;            batch_srcs[batch_n] = ewg; batch_lens[batch_n] = DL.gate_exp_bytes; ++batch_n;
                                        batch_dsts[batch_n] = dst_gpu + DL.off_u; batch_srcs[batch_n] = ewu; batch_lens[batch_n] = DL.up_exp_bytes;   ++batch_n;
                                        batch_dsts[batch_n] = dst_gpu + DL.off_d; batch_srcs[batch_n] = ewd; batch_lens[batch_n] = DL.down_exp_bytes; ++batch_n;
                                    }
                                } else {
                                    stage_expert_async(l, exp_id, dst_gpu, mi);
                                }
                                GpuHitDesc &hd = h_split_hits[mi];
                                hd.base = dst_gpu;
                                hd.cnt = tasks[t].cnt;
                                hd.total = 0;
                                hd.mid_off = mid_off;
                                for (int c = 0; c < hd.cnt; ++c) {
                                    hd.rows[c] = tasks[t].rows[c];
                                    hd.wts[c] = tasks[t].wts[c];
                                }
                                mid_off += hd.cnt;
                                obs.staged_host_bytes += DL.off_d + DL.down_exp_bytes;
                                split_bytes+=DL.off_d+DL.down_exp_bytes;
                                ++split_experts;
                                ++pcie_share.split_count;
                            }
                            if (batch_n > 0) {
                                if (wizza::transport::copy_blobs_batched(batch_dsts, batch_srcs, batch_lens, batch_n, tx) != cudaSuccess)
                                    upload_failed = true;
                            }
                            h_split_hits[0].total = mid_off;
                            cudaMemcpyAsync(d_split_hits, h_split_hits, size_t(n_gpu_miss) * sizeof(GpuHitDesc), cudaMemcpyHostToDevice, tx);
                            cudaEventRecord(split_h2d_done, tx);
                            cudaStreamWaitEvent(st, split_h2d_done, 0);
                            launch_moe_batch_hits_gate_up_swiglu(DL.gate_ty, d_split_hits, n_gpu_miss, DL.off_u,
                                d_act, act_stride, d_exp_gate, desc.moe_ffn, H, st);
                            k_moe_batch_hits_quant_mid<<<dim3((desc.moe_ffn + 255) / 256, mid_off), 256, 0, st>>>(
                                d_exp_gate, d_act_ffn, desc.moe_ffn, act_stride, mid_off, d_split_hits);
                            launch_moe_batch_hits_down_add_shexp(DL.down_ty, d_split_hits, n_gpu_miss, DL.off_d,
                                d_act_ffn, act_stride, nullptr, nullptr, d_sub_out, H, desc.moe_ffn, M, st);
                        } else {
                            for (int mi = 0; mi < n_gpu_miss; ++mi) {
                                int t = gpu_miss_idx[mi];
                                int buf = mi & (N_STAGE - 1);
                                cudaEventSynchronize(h_stage_done[buf]);
                                stage_expert_async(l, tasks[t].exp_id, d_stage_fallback[buf], buf);
                                cudaEventRecord(h_stage_done[buf], tx);
                                cudaStreamWaitEvent(st, h_stage_done[buf], 0);
                                run_gpu_expert(tasks[t], d_stage_fallback[buf]);
                                cudaEventRecord(streams.compute_done, st);
                                cudaStreamWaitEvent(tx, streams.compute_done, 0);
                                obs.staged_host_bytes += DL.off_d + DL.down_exp_bytes;
                                split_bytes+=DL.off_d+DL.down_exp_bytes;
                                ++split_experts;
                            }
                        }
                };
                bool measure=false;
                const bool eligible=can_fused_batch && n_gpu_miss>0 && n_gpu_miss<=N_SPLIT_DEV &&
                    n_cpu>0 && cpu_moe.n_threads>=4 && h_split_hits && d_split_hits;
                const bool overlap=eligible && (overlap_split<0 ?
                    (recording_verify && split_schedule.pick(l,n_gpu_miss,n_cpu,measure)) : overlap_split!=0);
                if(trace && overlap) ++owner_overlaps;
                using SplitClock=std::chrono::steady_clock;
                const auto start_split=measure?SplitClock::now():SplitClock::time_point{};
                if (n_gpu_miss>0 && !overlap) submit_split();

                if (n_cpu > 0) {
                    {
                        ProfileTimer timer(timing?&cpu_run_ns:nullptr);
                        // Only measure PURE CPU throughput (never include overlapped `submit_split()` DMA wait!).
                        const bool track_cpu = pcie_share.enabled && !full_graph && M > 1 && !overlap;
                        auto t_cpu0 = track_cpu ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        // No GPU API on worker threads. All pointers remain live
                        // through both phases, including the final output barrier.
                        void (*launch)(void*) = nullptr;
                        if (overlap)
                            launch = [](void *p){ (*static_cast<decltype(submit_split)*>(p))(); };
                        cpu_moe.run_misses(h_x_in,M,cpu_tasks,n_cpu,h_cpu_out,launch,&submit_split);
                        if (track_cpu) {
                            win_cpu_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cpu0).count();
                            win_cpu_bytes += uint64_t(n_cpu) * uint64_t(DL.gate_exp_bytes + DL.up_exp_bytes + DL.down_exp_bytes);
                        }
                    }
                    if(measure) {
                        uint64_t ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
                            SplitClock::now()-start_split).count();
                        split_schedule.record(l,n_gpu_miss,n_cpu,ns);
                    }
                    if(trace && eligible) {
                        // Observe transfer readiness without introducing a fence.
                        ++split_batches;
                        const auto state=cudaEventQuery(split_h2d_done);
                        if(state==cudaErrorNotReady) ++split_pending;
                        else if(state!=cudaSuccess) graph_fault=true;
                    }
                    if(!joined) {
                    ProfileTimer span(trace?&merge_ns:nullptr);
                    cudaMemcpyAsync(d_cpu_out, h_cpu_out, size_t(M) * H * sizeof(float), cudaMemcpyHostToDevice, tx);
                    if (cudaEventRecord(cpu_out_ready, tx) != cudaSuccess) graph_fault=true;
                    if (cudaStreamWaitEvent(st, cpu_out_ready, 0) != cudaSuccess) graph_fault=true;
                    k_hc_write_inject_add_cpu<<<dim3((HC_DIM + 255) / 256, M), 256, 0, st>>>(
                        d_H, d_sub_out, d_cpu_out, d_hc_inj, H, C, HC_DIM, H, C);
                    }
                } else if(joined) {
                    memset(h_cpu_out,0,output_bytes);
                } else {
                    k_hc_write_inject<<<dim3((HC_DIM + 255) / 256, M), 256, 0, st>>>(
                        d_H, d_sub_out, d_hc_inj, H, C, HC_DIM, H, C);
                }
                }
            }
            if (full_graph) {
                warm_next();
                if (cudaStreamWaitEvent(st,cpu_out_ready,0) != cudaSuccess) graph_fault=true;
                k_hc_write_inject_add_cpu<<<dim3((HC_DIM+255)/256,M),256,0,st>>>(
                    d_H,d_sub_out,d_cpu_out,d_hc_inj,H,C,HC_DIM,H,C);

            }
            if(joined && l+1==desc.n_layers) merge_cpu();
            if(!joined || l+1==desc.n_layers) post_mean(l);
        }

        inside_trunk=false;
        };
        if (full_graph) {
            const int key = (warm ? 0x20000000 : 0) + 1000 + (bucket/256 + (bucket%256!=0))*128 +
                (capture_taps ? 64 : 0) + (recording_verify ? 32 : 0) +
                (initial_gdn!=d_gdn_S ? 16 : 0) + M;
            if (mailbox.host && async_launcher.active()) {
                cudaGraphExec_t exec = nullptr;
                auto it = graphs.find(key);
                if (it != graphs.end()) {
                    exec = it->second;
                    if (exec) ++graph_replays;
                } else if (graphs.size() < 244) {
                    any_capture = true;
                    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        trunk();
                        cudaGraph_t graph = nullptr;
                        if (cudaStreamEndCapture(st, &graph) == cudaSuccess && graph) {
                            cudaGraphExec_t res = nullptr;
                            if (cudaGraphInstantiate(&res, graph, nullptr, nullptr, 0) == cudaSuccess) exec = res;
                            cudaGraphDestroy(graph);
                        }
                    }
                    if (!exec) cudaGetLastError();
                    graphs[key] = exec;
                }
                if (exec) {
                    mailbox.start();
                    async_launcher.launch(exec, st);
                    bool served = mailbox.serve(st, desc.n_layers,
                                                [&](int i) { compute_misses(i, M); },
                                                [&]() { return async_launcher.pending(); });
                    if (!served) {
                        mailbox.abort();
                        graph_fault = true;
                        logger.logf("ERROR", "Timed out waiting for routed experts");
                    }
                    if (async_launcher.wait() != cudaSuccess) graph_fault = true;
                } else {
                    // Capture failed: fall back safely without mailbox barrier
                    auto *saved = mailbox.host;
                    mailbox.host = nullptr;
                    trunk();
                    mailbox.host = saved;
                }
            } else {
                if(mailbox.host) mailbox.start();
                replay(key,st,trunk,&any_capture);
                if(mailbox.host && !graph_fault && !mailbox.serve(st,desc.n_layers,[&](int i){compute_misses(i,M);})) {
                    graph_fault=true; logger.logf("ERROR","Timed out waiting for routed experts");
                }
            }
        } else trunk();

        int logit_rows = skip_head ? 0 : (compute_all_logits ? M : 1);
        if (!skip_head) {
            // 3. Output Hyper-Connection Collapse + LM Head
            geometry::norm(kernel_shape, M, st, d_H, d_out_hc_norm, d_hn, C, H, HC_DIM, desc.rms_eps);
            if (quant::has_fast_dp4a(ty_out_hc_down)) quant_acts(d_hn, HC_DIM, HC_DIM);
            quant::launch_gemv(ty_out_hc_down, d_out_hc_down, desc.hc_lowrank, HC_DIM, M,
                               d_hn, HC_DIM, act_ptr, act_stride, d_hc_down, desc.hc_lowrank, false, 1.0f, st);
            k_scale_silu<<<dim3((desc.hc_lowrank + 255) / 256, M), 256, 0, st>>>(
                d_hc_down, desc.hc_lowrank, desc.hc_lowrank, 1.0f / float(C));
            if (quant::has_fast_dp4a(ty_out_hc_up)) quant_acts(d_hc_down, desc.hc_lowrank, desc.hc_lowrank);
            bool out_mixed = false;
            if (hc_fused && C == 4) {
                if (ty_out_hc_up == 30) out_mixed = runtime::hc_mix(M, d_out_hc_up, d_hc_down, d_hn, d_h_in, H, desc.hc_lowrank, st);
                else if (ty_out_hc_up == 8) out_mixed = runtime::hc_mix_q8(M, d_out_hc_up, act_ptr, act_stride, d_hn, d_h_in, H, desc.hc_lowrank, st);
            }
            if (!out_mixed) {
                quant::launch_gemv(ty_out_hc_up, d_out_hc_up, HC_DIM, desc.hc_lowrank, M,
                                   d_hc_down, desc.hc_lowrank, act_ptr, act_stride, d_hc_up, HC_DIM, false, 1.0f, st);
                k_hc_read_mix<<<dim3((H + 255) / 256, M), 256, 0, st>>>(d_hn, d_hc_up, d_h_in, H, C, HC_DIM, H);
            }

            const float *lm_x = compute_all_logits ? d_h_in : (d_h_in + size_t(M - 1) * H);
            quant::QAct32 *lm_act_dst = bp_head.ready ? d_lm_acts : d_act;
            if (quant::has_fast_dp4a(ty_lm_head)) {
                quant::k_quantize_acts<<<dim3((H + 255) / 256, logit_rows), 256, 0, st>>>(lm_x, lm_act_dst, H, H, act_stride);
            }
            last_logit_rows = logit_rows;
            ready_k = ready_rows = 0;
            const bool compare=bp_head.ready && head_trial.ids && !need_full_logits &&
                shortlist>0 && shortlist<=64 && logit_rows<=8 && recording_verify;
            const bool probe=compare && head_trial.arm(logit_rows,shortlist).count<5;
            const bool compact=compare && head_trial.arm(logit_rows,shortlist).enabled;
            if(probe && cudaEventRecord(head_trial.a,st)!=cudaSuccess) return false;
            if (bp_head.ready && !need_full_logits && (shortlist == 0 || ty_lm_head == 14 || compact)) {
                head_events.begin(st);
                if (shortlist > 0) {
                    bp_head.topk(d_lm_acts, act_stride, logit_rows, shortlist, d_topk_ids, d_topk_vals, shortlist, st);
                    head_events.finish(st);
                    ready_k = shortlist;
                    ready_rows = logit_rows;
                } else {
                    bp_head.argmax(d_lm_acts, act_stride, logit_rows, d_argmax, st);
                    head_events.finish(st);
                    cudaMemcpyAsync(h_argmax, d_argmax, size_t(logit_rows) * sizeof(int), cudaMemcpyDeviceToHost, st);
                }
                logits_valid = false;
            } else {
                head_events.begin(st);
                if (bp_head.ready) {
                    bp_head.full_gemv(logit_rows, d_lm_acts, act_stride, d_logits, desc.vocab_size, st);
                } else {
                    quant::launch_gemv(ty_lm_head, d_lm_head, desc.vocab_size, H, logit_rows,
                                       lm_x, H, lm_act_dst, act_stride, d_logits, desc.vocab_size, false, 1.0f, st);
                }
                head_events.finish(st);
                logits_valid = true;
                if (shortlist) {
                    select_vocab(st,d_logits,logit_rows,desc.vocab_size,shortlist,d_topk_ids,d_topk_vals,
                                 shortlist,d_tile_ids,d_tile_scores);
                    ready_k=shortlist;
                    ready_rows=logit_rows;
                } else {
                    select_vocab(st,d_logits,logit_rows,desc.vocab_size,1,d_argmax,nullptr,1,d_tile_ids,d_tile_scores);
                    cudaMemcpyAsync(h_argmax, d_argmax, size_t(logit_rows) * sizeof(int), cudaMemcpyDeviceToHost, st);
                }
            }
            if(probe && !head_trial.check(bp_head,d_lm_acts,act_stride,logit_rows,shortlist,
                                          d_topk_ids,d_topk_vals,st,logger)) return false;
            bool sampled_on_gpu = false;
            if (ready_k && sampling.n && recording_verify) {
                if (ready_rows!=sampling.n+1) return false;
                decide_window<<<1,512,0,st>>>(sampling,ready_k,d_topk_ids,d_topk_vals,d_argmax);
                if(cudaMemcpyAsync(h_argmax,d_argmax,2*sizeof(int),cudaMemcpyDeviceToHost,st)!=cudaSuccess)
                    return false;
                ready_k=ready_rows=0;
                sampled_on_gpu = true;
            } else if(ready_k) {
                const size_t length=size_t(logit_rows)*ready_k;
                if(cudaMemcpyAsync(h_topk_ids,d_topk_ids,length*sizeof(int),cudaMemcpyDeviceToHost,st)!=cudaSuccess ||
                   cudaMemcpyAsync(h_topk_vals,d_topk_vals,length*sizeof(float),cudaMemcpyDeviceToHost,st)!=cudaSuccess)
                    return false;
            }
            if (sampled_on_gpu) {
                if (cudaStreamSynchronize(st) != cudaSuccess) return false;
                // Exact full-vocab GPU fallback on the rare (<0.5%) row where top_k == 0
                // and top-64 is not provably exact under min_p (zero 8 MB D2H!).
                if (h_argmax[1] == -3 && h_argmax[0] >= 0 && h_argmax[0] <= sampling.n) {
                    ensure_full_logits();
                    k_decide_window_full_vocab<<<1, 256, 0, st>>>(
                        sampling, h_argmax[0], desc.vocab_size, d_logits, d_argmax);
                    if (cudaMemcpyAsync(h_argmax, d_argmax, 2 * sizeof(int), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                        cudaStreamSynchronize(st) != cudaSuccess) return false;
                }
            }
        }
        if (cudaStreamSynchronize(st)!=cudaSuccess) return false;
        if (logit_rows) head_events.collect(logit_rows);
        if(sample_vram && memory_samples<64 && unsigned(pos)>=next_memory_sample) {
            size_t available=0,total=0;
            if(cudaMemGetInfo(&available,&total)==cudaSuccess)
                logger.logf("INFO","Graph memory pos=%d width=%d verify=%d prefix=%zu other=%zu free=%zu MiB",
                    pos,M,int(recording_verify),layers.resident(),graphs.size(),available>>20);
            ++memory_samples;
            next_memory_sample=unsigned(pos)+(pos<256?32u:512u);
        }
        if (graph_fault) { streams.sync_all(); set_q4_err("Target graph dispatch failed"); return false; }
        if(!any_capture && testing_weights && wt.submit(std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-graph_clock).count()))
            logger.logf("INFO","AutoTune %s M=%d projection L2 %s (median off %.2f on %.2f ms)",
                        is_prefill?"prefill":recording_verify?"verify":"direct",M,
                        wt.enabled?"on":"off",wt.latency[0][3],wt.latency[1][3]);
        if(!any_capture && trial && race.record(std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-graph_clock).count())) {
            logger.logf("INFO","AutoTune %s M=%d dispatch %s (median ms: prefix %.2f partial %.2f trunk %.2f)",
                        is_prefill?"prefill":recording_verify?"verify":"direct",M,
                        Race::name(race.choice()),race.median(Race::Prefix),
                        race.median(Race::Partial),race.median(Race::Trunk));
        }
        if (ready_k && logit_rows)
            for(int m=0;m<logit_rows;++m) h_argmax[m]=h_topk_ids[m*ready_k];

        // Verify promotes only after commit. Other calls use a bounded transfer budget
        // and opportunistically fill any empty post-prefill VRAM slots in the background.
        if (!recording_verify && !is_prefill && exp_slots_used < exp_slot_count && post_prefill_cursor < post_prefill_refill.size()) {
            append_post_prefill_refill(pending_promos, 64);
        }
        if (pcie_share.enabled && win_cpu_bytes > 0) {
            pcie_share.observe_cpu_window(win_cpu_bytes, win_cpu_sec);
        }
        if (!pending_promos.empty() && !(recording_verify && exact_lfu)) {
            int budget = is_prefill ? (exp_slots_used<exp_slot_count ? 384 : M*6)
                                    : (recording_verify ? 0 : (exp_slots_used < exp_slot_count ? 64 : 4));
            flush_promotions(budget, true);
        }
        if (split_table_dirty && h_slot_ptr_pin && promo_done) {
            if (promo_pending) cudaEventSynchronize(promo_done);
            memcpy(h_slot_ptr_pin, h_slot_ptr.data(), h_slot_ptr.size() * sizeof(void *));
            if (cudaMemcpyAsync(d_slot_ptr, h_slot_ptr_pin, h_slot_ptr.size() * sizeof(void *),
                                cudaMemcpyHostToDevice, streams.transfer) != cudaSuccess ||
                cudaEventRecord(promo_done, streams.transfer) != cudaSuccess) upload_failed = true;
            promo_pending = true;
            promo_pending_host = true;
            split_table_dirty = false;
        }

        cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            set_q4_err(std::string("CUDA error in forward_batch: ") + cudaGetErrorString(ce));
            return false;
        }
        pos += M;
        ctrl.context_used = static_cast<uint32_t>(pos);
        if (out_greedy && !sampling.n) {
            for (int i = 0; i < logit_rows; ++i) out_greedy[i] = h_argmax[i];
        }
        return true;
    }

    bool verify_step(const int *tokens, int M, int *out_greedy) {
        if(!join_repair()) return false;
        if (!drafter.loaded || verify_pending || !d_bak_gdn_S || M <= 0 || M > MAX_B || pos + M > max_ctx) return false;
        const int HC_DIM = desc.hc_count * desc.H;
        const int conv_dim = 2 * desc.ssm_n_kh * desc.ssm_head_d + desc.ssm_inner;
        cudaStream_t st = streams.compute;

        verify_pos0 = pos;
        verify_M = M;
        for (int i = 0; i < M; ++i) verify_tokens[i] = tokens[i];
        verify_ple_hist0[0] = ple_tok_hist[0];
        verify_ple_hist0[1] = ple_tok_hist[1];

        cudaMemcpyAsync(d_bak_ple_conv, d_ple_conv_hist, size_t(9) * HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(d_bak_gdn_conv, d_gdn_conv, size_t(desc.n_gdn_layers) * 3 * conv_dim * sizeof(float), cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(d_bak_idx_tail, d_idx_tail, size_t(desc.n_qsa_layers) * desc.idx_compress * desc.idx_head_d * sizeof(float), cudaMemcpyDeviceToDevice, st);

        capture_taps = drafter.loaded;
        const auto p1=cpu_moe.prof_p1_ns, p3=cpu_moe.prof_p3_ns, wait_before=host_block_ns;
        recording_verify = true;
        bool ok = forward_batch(tokens, M, true, out_greedy, false);
        if(cold_profile) {
            gate_ns+=cpu_moe.prof_p1_ns-p1;
            down_ns+=cpu_moe.prof_p3_ns-p3;
            route_ns+=host_block_ns-wait_before;
        }
        recording_verify = false;
        verify_pending = ok;
        return ok;
    }

    bool verify_commit(int n_accept) {
        if (!verify_pending || n_accept < 0 || n_accept > verify_M) return false;
        const int HC_DIM = desc.hc_count * desc.H;
        const int conv_dim = 2 * desc.ssm_n_kh * desc.ssm_head_d + desc.ssm_inner;
        cudaStream_t st = streams.compute;

        if (n_accept < verify_M) {
            if(repair && n_accept>0) st=repair;
            cudaMemcpyAsync(d_ple_conv_hist, d_bak_ple_conv, size_t(9) * HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(d_gdn_conv, d_bak_gdn_conv, size_t(desc.n_gdn_layers) * 3 * conv_dim * sizeof(float), cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(d_idx_tail, d_bak_idx_tail, size_t(desc.n_qsa_layers) * desc.idx_compress * desc.idx_head_d * sizeof(float), cudaMemcpyDeviceToDevice, st);

            if (n_accept > 0) {
                const bool capture = replay_commit && use_graphs && d_graph_pos;
                if(capture && cudaMemcpyAsync(d_graph_pos,&verify_pos0,sizeof(int),cudaMemcpyHostToDevice,st)!=cudaSuccess) return false;
                auto commit_body=[&](){
                if (desc.has_ple && desc.ple_layer >= 0 && desc.ple_layer < desc.n_layers) {
                    k_ple_dilated_conv_add<<<(HC_DIM + 255) / 256, 256, 0, st>>>(
                        nullptr, nullptr, d_rep_ple_gvn, dev_layers[desc.ple_layer].ple_conv1d,
                        d_ple_conv_hist, HC_DIM, n_accept, HC_DIM);
                }
                if(commit_table) {
                    const int G=desc.n_gdn_layers, V=desc.ssm_n_vh, D=desc.ssm_head_d;
                    k_gdn_conv1d_silu<true><<<dim3((conv_dim+255)/256,G),256,0,st>>>(
                        d_rep_gdn_qkv,nullptr,d_gdn_conv,conv_dim,n_accept,conv_dim,commit_table);
                    auto update=[&](auto resident) {
                        k_gdn_recurrence_fused<decltype(resident)::value,true><<<dim3(V,G),D,0,st>>>(
                            d_rep_gdn_qkv,nullptr,d_rep_gdn_alpha,d_rep_gdn_beta,nullptr,nullptr,nullptr,
                            d_gdn_S,nullptr,desc.ssm_n_kh,V,D,n_accept,conv_dim,0,V,0,desc.rms_eps,nullptr,commit_table);
                    };
                    if(register_gdn) update(std::true_type{}); else update(std::false_type{});
                    k_qsa_idx_k_compress<true><<<desc.n_qsa_layers,desc.idx_head_d,0,st>>>(
                        d_rep_idx_k,nullptr,d_idx_tail,d_idx_ck,desc.idx_head_d,desc.rope_dim,
                        desc.idx_compress,QsaPosition(verify_pos0,capture?d_graph_pos:nullptr),
                        n_accept,desc.rope_theta,desc.rms_eps,desc.idx_head_d,commit_table,max_ctx/desc.idx_compress);
                } else
                for (int l = 0; l < desc.n_layers; ++l) {
                    const auto &DL = dev_layers[l];
                    if (DL.is_gdn) {
                        int gi = desc.layer_to_gdn[l];
                        float *rqkv = d_rep_gdn_qkv + size_t(gi) * MAX_B * conv_dim;
                        const float *ralpha = d_rep_gdn_alpha + size_t(gi) * MAX_B * desc.ssm_n_vh;
                        const float *rbeta  = d_rep_gdn_beta  + size_t(gi) * MAX_B * desc.ssm_n_vh;
                        float *conv_hist = d_gdn_conv + size_t(gi) * 3 * conv_dim;
                        float *S_ptr = d_gdn_S + size_t(gi) * desc.ssm_n_vh * desc.ssm_head_d * desc.ssm_head_d;
                        k_gdn_conv1d_silu<<<(conv_dim + 255) / 256, 256, 0, st>>>(
                            rqkv, DL.ssm_conv1d, conv_hist, conv_dim, n_accept, conv_dim);
                        if (register_gdn) k_gdn_recurrence_fused<true><<<desc.ssm_n_vh, desc.ssm_head_d, 0, st>>>(
                            rqkv, nullptr, ralpha, rbeta, DL.ssm_a, DL.ssm_dt_bias, DL.ssm_norm,
                            S_ptr, nullptr, desc.ssm_n_kh, desc.ssm_n_vh, desc.ssm_head_d, n_accept,
                            conv_dim, 0, desc.ssm_n_vh, 0, desc.rms_eps);
                        else k_gdn_recurrence_fused<false><<<desc.ssm_n_vh, desc.ssm_head_d, 0, st>>>(
                            rqkv, nullptr, ralpha, rbeta, DL.ssm_a, DL.ssm_dt_bias, DL.ssm_norm,
                            S_ptr, nullptr, desc.ssm_n_kh, desc.ssm_n_vh, desc.ssm_head_d, n_accept,
                            conv_dim, 0, desc.ssm_n_vh, 0, desc.rms_eps);
                    } else {
                        int qi = desc.layer_to_qsa[l];
                        const float *rik = d_rep_idx_k + size_t(qi) * MAX_B * desc.idx_head_d;
                        half *ck = d_idx_ck + size_t(qi) * (max_ctx / desc.idx_compress) * desc.idx_head_d;
                        float *tl = d_idx_tail + size_t(qi) * desc.idx_compress * desc.idx_head_d;
                        k_qsa_idx_k_compress<<<1, desc.idx_head_d, 0, st>>>(
                            rik, DL.idx_k_norm, tl, ck, desc.idx_head_d, desc.rope_dim,
                            desc.idx_compress, QsaPosition(verify_pos0,capture?d_graph_pos:nullptr), n_accept, desc.rope_theta, desc.rms_eps, desc.idx_head_d);
                    }
                }
                };
                if(capture) {
                    if(!prefix_graphs.run(st,initial_gdn!=d_gdn_S,n_accept,commit_body)) return false;
                } else commit_body();
            }
            ple_tok_hist[0] = verify_ple_hist0[0];
            ple_tok_hist[1] = verify_ple_hist0[1];
            for (int i = 0; i < n_accept; ++i) {
                ple_tok_hist[0] = ple_tok_hist[1];
                ple_tok_hist[1] = verify_tokens[i];
            }
            pos = verify_pos0 + n_accept;
            ctrl.context_used = static_cast<uint32_t>(pos);
        }

        if(repair && st==repair) {
            if(cudaEventRecord(repaired,repair)!=cudaSuccess) return false;
            repair_pending=true;
            st=streams.compute;
        }
        if (n_accept == verify_M) std::swap(d_gdn_S,d_bak_gdn_S);
        if (drafter.loaded && n_accept > 0) {
            drafter.append_context(n_accept, st);
            for(int i=0;i<n_accept;i++) drafter.gpu_selector.bank.note(verify_tokens[i]);
        }
        if (n_accept > 1) obs.draft_accepted += static_cast<uint64_t>(n_accept - 1);
        // Verification completed before this commit. Recurrent rollback and
        // draft append do not read expert buffers. Stage only committed routes
        // while these kernels run, then keep the original completion fence.
        age_cache(n_accept);
        uint64_t commit_hits = 0, commit_misses = 0;
        int prev_layer_exp[64];
        std::fill_n(prev_layer_exp, 64, -1);
        int lookahead_added = 0;
        for (auto route:verify_routes) if (route.first<n_accept) {
            int flat=route.second;
            heat(flat);
            if (h_slot_ptr[flat]) {
                ++commit_hits;
            } else {
                ++commit_misses;
                if (exp_slots_used<exp_slot_count || h_exp_freq[flat]>=3)
                    commit_promos.push_back(flat);
            }
            // Core v5 RouterLookahead: track primary (row 0) layer-to-layer transitions and
            // opportunistically pre-queue high-confidence cold layer-(l+1) companions.
            if (route.first == 0 && desc.n_experts > 0) {
                const int rl = flat / desc.n_experts;
                const int re = flat % desc.n_experts;
                if (rl >= 0 && rl < 64 && prev_layer_exp[rl] < 0) {
                    prev_layer_exp[rl] = re;
                    if (rl > 0 && prev_layer_exp[rl - 1] >= 0) {
                        router_lookahead.observe_pair(rl - 1, prev_layer_exp[rl - 1], re);
                    }
                    if (lookahead_added < 4) {
                        const int pred = router_lookahead.predict_next_flat(flat, 4);
                        if (pred >= 0 && size_t(pred) < h_slot_ptr.size() &&
                            !h_slot_ptr[pred] && h_exp_freq[pred] >= 2) {
                            commit_promos.push_back(pred);
                            ++lookahead_added;
                        }
                    }
                }
            }
        }
        if (commit_hits + commit_misses > 0) {
            const double cur_hr = double(commit_hits) / double(commit_hits + commit_misses);
            last_commit_hit_rate = 0.75 * last_commit_hit_rate + 0.25 * cur_hr;
        }
        foresight_swap.advance_step(commit_hits, commit_misses);
        int promo_budget = (exp_slots_used < exp_slot_count) ? 192 : std::min(16, 2 * n_accept);
        if (exp_slots_used < exp_slot_count && post_prefill_cursor < post_prefill_refill.size()) {
            int rem_fill = promo_budget - int(commit_promos.size());
            if (rem_fill > 0) append_post_prefill_refill(commit_promos, rem_fill);
        }
        if(exact_lfu && exp_slots_used>=exp_slot_count) {
            // Coalesce accepted routes across two commits without forward_batch clearing them!
            if((++swap_pass & 1u)==0 || swap_max==0) {
                deferred_swap=true;
                if(!overlap_swaps || !swap_max || !use_graphs || !drafter.gpu_selector.packed)
                    drain_swaps();
            }
        } else flush_promotions_vec(commit_promos, promo_budget, true);
        // No host sync required: subsequent draft_propose / step / snap_save run FIFO on `st` (or explicitly sync `st`)!
        if(cudaGetLastError()!=cudaSuccess || upload_failed) return false;
        verify_pending = false;
        return true;
    }

    void size_snapshot(PrefixSnapshot &S,int pos) {
        const int HC_DIM = desc.hc_count * desc.H;
        const int conv_dim = 2 * desc.ssm_n_kh * desc.ssm_head_d + desc.ssm_inner;
        const size_t kv_stride = kv_units;

        S.ple_conv_hist.resize(size_t(9) * HC_DIM);
        S.gdn_S.resize(size_t(desc.n_gdn_layers) * desc.ssm_n_vh * desc.ssm_head_d * desc.ssm_head_d);
        S.gdn_conv.resize(size_t(desc.n_gdn_layers) * 3 * conv_dim);
        S.qsa_k.resize(size_t(desc.n_qsa_layers) * pos * kv_stride);
        S.qsa_v.resize(size_t(desc.n_qsa_layers) * pos * kv_stride);
        int n_grp = pos / desc.idx_compress;
        S.idx_ck.resize(size_t(desc.n_qsa_layers) * n_grp * desc.idx_head_d);
        S.idx_tail.resize(size_t(desc.n_qsa_layers) * desc.idx_compress * desc.idx_head_d);

    }

    bool save_snapshot(int slot) {
        if(!join_repair()) return false;
        if (slot < 0 || slot > 1) return false;
        auto &S = snaps[slot];
        S.valid=false;
        S.pos = pos;
        S.ple_tok_hist[0] = ple_tok_hist[0];
        S.ple_tok_hist[1] = ple_tok_hist[1];
        size_snapshot(S,pos);
        const size_t kv_stride = kv_units;
        int n_grp = pos / desc.idx_compress;
        if(streams.compute && cudaStreamSynchronize(streams.compute)!=cudaSuccess) return false;
        if(cudaMemcpy(S.ple_conv_hist.data(), d_ple_conv_hist, S.ple_conv_hist.size() * 4, cudaMemcpyDeviceToHost)!=cudaSuccess) return false;
        if(cudaMemcpy(S.gdn_S.data(), d_gdn_S, S.gdn_S.size() * 4, cudaMemcpyDeviceToHost)!=cudaSuccess) return false;
        if(cudaMemcpy(S.gdn_conv.data(), d_gdn_conv, S.gdn_conv.size() * 4, cudaMemcpyDeviceToHost)!=cudaSuccess) return false;
        if(cudaMemcpy(S.idx_tail.data(), d_idx_tail, S.idx_tail.size() * 4, cudaMemcpyDeviceToHost)!=cudaSuccess) return false;
        for (int qi = 0; qi < desc.n_qsa_layers; ++qi) {
            if (pos > 0) {
                if(cudaMemcpy(S.qsa_k.data() + size_t(qi) * pos * kv_stride,
                           d_qsa_k + size_t(qi) * max_ctx * kv_units,
                           size_t(pos) * kv_stride * 2, cudaMemcpyDeviceToHost)!=cudaSuccess) return false;
                if(cudaMemcpy(S.qsa_v.data() + size_t(qi) * pos * kv_stride,
                           d_qsa_v + size_t(qi) * max_ctx * kv_units,
                           size_t(pos) * kv_stride * 2, cudaMemcpyDeviceToHost)!=cudaSuccess) return false;
            }
            if (n_grp > 0) {
                if(cudaMemcpy(S.idx_ck.data() + size_t(qi) * n_grp * desc.idx_head_d,
                           d_idx_ck + size_t(qi) * (max_ctx / desc.idx_compress) * desc.idx_head_d,
                           size_t(n_grp) * desc.idx_head_d * 2, cudaMemcpyDeviceToHost)!=cudaSuccess) return false;
            }
        }
        S.draft_ctx_len = drafter.loaded ? drafter.ctx_len : 0;
        if (drafter.loaded && S.draft_ctx_len > 0) {
            int save_w = std::min(S.draft_ctx_len, drafter.window);
            size_t layer_elems = size_t(save_w) * drafter.kv_heads * drafter.head_dim;
            S.draft_k.resize(size_t(drafter.n_layers) * layer_elems);
            S.draft_v.resize(size_t(drafter.n_layers) * layer_elems);
            for (int dl = 0; dl < drafter.n_layers; ++dl) {
                if(cudaMemcpy(S.draft_k.data() + size_t(dl) * layer_elems, drafter.d_k_cache[dl], layer_elems * 2, cudaMemcpyDeviceToHost)!=cudaSuccess) return false;
                if(cudaMemcpy(S.draft_v.data() + size_t(dl) * layer_elems, drafter.d_v_cache[dl], layer_elems * 2, cudaMemcpyDeviceToHost)!=cudaSuccess) return false;
            }
        } else {
            S.draft_k.clear();
            S.draft_v.clear();
        }
        S.valid = true;
        return true;
    }

    bool restore_snapshot(int slot) {
        if(!join_repair()) return false;
        if (slot < 0 || slot > 1 || !snaps[slot].valid) return false;
        const auto &S = snaps[slot];
        ready_rows=ready_k=shortlist=0;
        last_logit_rows=0;
        logits_valid=false;
        need_full_logits=false;
        post_prefill_refill.clear();
        post_prefill_cursor=0;
        if (!reserve_rows(S.pos)) return false;
        pos = S.pos;
        verify_pending = false;
        ctrl.context_used = static_cast<uint32_t>(pos);
        ctrl.prefix_reused_tokens = static_cast<uint32_t>(pos);
        ple_tok_hist[0] = S.ple_tok_hist[0];
        ple_tok_hist[1] = S.ple_tok_hist[1];
        const size_t kv_stride = kv_units;
        int n_grp = pos / desc.idx_compress;

        if(streams.compute && cudaStreamSynchronize(streams.compute)!=cudaSuccess) return false;
        if(cudaMemcpy(d_ple_conv_hist, S.ple_conv_hist.data(), S.ple_conv_hist.size() * 4, cudaMemcpyHostToDevice)!=cudaSuccess) return false;
        if(cudaMemcpy(d_gdn_S, S.gdn_S.data(), S.gdn_S.size() * 4, cudaMemcpyHostToDevice)!=cudaSuccess) return false;
        if(cudaMemcpy(d_gdn_conv, S.gdn_conv.data(), S.gdn_conv.size() * 4, cudaMemcpyHostToDevice)!=cudaSuccess) return false;
        if(cudaMemcpy(d_idx_tail, S.idx_tail.data(), S.idx_tail.size() * 4, cudaMemcpyHostToDevice)!=cudaSuccess) return false;
        for (int qi = 0; qi < desc.n_qsa_layers; ++qi) {
            if (pos > 0) {
                if(cudaMemcpy(d_qsa_k + size_t(qi) * max_ctx * kv_units,
                           S.qsa_k.data() + size_t(qi) * pos * kv_stride,
                           size_t(pos) * kv_stride * 2, cudaMemcpyHostToDevice)!=cudaSuccess) return false;
                if(cudaMemcpy(d_qsa_v + size_t(qi) * max_ctx * kv_units,
                           S.qsa_v.data() + size_t(qi) * pos * kv_stride,
                           size_t(pos) * kv_stride * 2, cudaMemcpyHostToDevice)!=cudaSuccess) return false;
            }
            if (n_grp > 0) {
                if(cudaMemcpy(d_idx_ck + size_t(qi) * (max_ctx / desc.idx_compress) * desc.idx_head_d,
                           S.idx_ck.data() + size_t(qi) * n_grp * desc.idx_head_d,
                           size_t(n_grp) * desc.idx_head_d * 2, cudaMemcpyHostToDevice)!=cudaSuccess) return false;
            }
        }
        if (drafter.loaded) {
            drafter.ctx_len = S.draft_ctx_len;
            if (!S.draft_k.empty()) {
                int save_w = std::min(S.draft_ctx_len, drafter.window);
                size_t layer_elems = size_t(save_w) * drafter.kv_heads * drafter.head_dim;
                for (int dl = 0; dl < drafter.n_layers; ++dl) {
                    if(cudaMemcpy(drafter.d_k_cache[dl], S.draft_k.data() + size_t(dl) * layer_elems, layer_elems * 2, cudaMemcpyHostToDevice)!=cudaSuccess) return false;
                    if(cudaMemcpy(drafter.d_v_cache[dl], S.draft_v.data() + size_t(dl) * layer_elems, layer_elems * 2, cudaMemcpyHostToDevice)!=cudaSuccess) return false;
                }
            }
        }
        return true;
    }

    void close() {
        deferred_swap=false;
        if(repair) cudaStreamSynchronize(repair);
        streams.sync_all();
        head_trial.destroy();
        save_learned_profile();
        async_launcher.destroy();
        if (graph_windows) logger.logf("INFO","Trunk windows=%llu replay=%llu CPU total=%.3f ms",
            (unsigned long long)graph_windows,(unsigned long long)graph_replays,double(cpu_ns)*1e-6);
        for (auto &g:graphs) if(g.second) cudaGraphExecDestroy(g.second);
        graphs.clear();
        logger.logf("INFO","Commit graph launches=%llu, expert panels=%d",prefix_graphs.launches,int(expert_panels));
        if (pcie_share.enabled) {
            logger.logf("INFO","PCIe Share summary: link=%.1f GB/s cpu=%.1f GB/s final_frac=%.2f splits=%llu adapt_fetch2_admits=%llu",
                        pcie_share.link_gbps, pcie_share.cpu_gbps, pcie_share.pcie_frac,
                        (unsigned long long)pcie_share.split_count, (unsigned long long)pcie_share.direct_admits);
        }
        if (ple_engine.is_direct()) {
            auto ps = ple_engine.stats();
            double hr = ps.requests ? (100.0 * double(ps.cache_hits) / double(ps.requests)) : 0.0;
            logger.logf("INFO","PLE Direct Async I/O summary: reqs=%llu cache_hits=%llu (%.1f%%) dedup=%llu ssd_reads=%llu keepalive=%llu",
                        (unsigned long long)ps.requests, (unsigned long long)ps.cache_hits, hr,
                        (unsigned long long)ps.dedup_rows, (unsigned long long)ps.reads, (unsigned long long)ps.keepalive_reads);
        }
        ple_engine.close();
        if(repair) { cudaStreamSynchronize(repair); cudaStreamDestroy(repair); repair=nullptr; }
        if(repaired) { cudaEventDestroy(repaired); repaired=nullptr; }
        if(commit_table) { cudaFree(commit_table); commit_table=nullptr; }
        prefix_graphs.clear();
        layers.clear();
        cpu_moe.destroy();
        if(dma_registered) {
            wizza::transport::unregister_arena_alias(experts_in_ram.data);
            experts_in_ram.arena.unregister_cuda();
            dma_registered=false;
        }
        partial_dma_registered = false;
        h_ram_gate.clear(); h_ram_up.clear(); h_ram_down.clear(); h_ram_dma_ok.clear();
        if (router_ready)  { cudaEventDestroy(router_ready);  router_ready = nullptr; }
        if (d2h_done)      { cudaEventDestroy(d2h_done);      d2h_done = nullptr; }
        if (cpu_out_ready)  { cudaEventDestroy(cpu_out_ready);  cpu_out_ready = nullptr; }
        head_events.clear();
        if (promo_done)     { cudaEventDestroy(promo_done);     promo_done = nullptr; }
        if (split_h2d_done) { cudaEventDestroy(split_h2d_done); split_h2d_done = nullptr; }
        promo_pending = false;
        for (int b = 0; b < N_STAGE; ++b) {
            if (h_stage_done[b]) { cudaEventDestroy(h_stage_done[b]); h_stage_done[b] = nullptr; }
        }
        for (int i = 0; i < PF_RING_SLOTS; ++i) {
            if (pf_ring_done[i]) { cudaEventDestroy(pf_ring_done[i]); pf_ring_done[i] = nullptr; }
            if (h_pf_ring[i])    { cudaFreeHost(h_pf_ring[i]); h_pf_ring[i] = nullptr; }
        }
        layer_pte_warmed.clear();
        verify_arena.destroy();
        drafter.destroy();
        mailbox.destroy();
        route_sig.destroy();
        if(signaled_layers) logger.logf("INFO","Joined verify notifications=%llu",
                                       (unsigned long long)signaled_layers);
        prefix_signal.destroy();
        peer.release();
        bp_head.destroy();
        exp_pool_arena.destroy();
        pinned_pool.destroy();
        scratch_arena.destroy();
        weight_arena.destroy();
        shared_lane.clear();
        streams.destroy();
        pack.close();
        gm.shards.clear();
    }

    ~Qwen4Engine() { close(); }
};

} // namespace qwen4
} // namespace wizza

// ============================================================================
// C ABI Exports (`qwen4.{dll,so}`) — 100% Wizza Native (zero Strata, zero llama.cpp)
// ============================================================================
using wizza::qwen4::Qwen4Engine;
using wizza::qwen4::set_q4_err;

Q4_EXPORT int q4_abi(void) { return 1; }
Q4_EXPORT int q4_uses_llamacpp(void) { return 0; }
Q4_EXPORT int q4_max_draft(void) { return 7; }
Q4_EXPORT int q4_max_lookup(void) { return Qwen4Engine::MAX_B - 1; }
Q4_EXPORT int q4_lookup_cap(void *handle, int requested) {
    if (!handle || requested <= 0) return 0;
    return static_cast<Qwen4Engine *>(handle)->ecospec_lookup_cap(std::min(requested, Qwen4Engine::MAX_B - 1));
}
Q4_EXPORT const char *q4_last_error(void) { return wizza::qwen4::g_err; }

Q4_EXPORT void *q4_open_pack(
    const char *pack_dir, const char *gguf_path, int max_ctx,
    const char *profile_path, const char *log_dir) {
    if (!gguf_path || !gguf_path[0]) { set_q4_err("Empty gguf_path"); return nullptr; }
    auto *eng = new Qwen4Engine();
    std::string err;
    if (!eng->open(pack_dir ? pack_dir : "", gguf_path, max_ctx,
                   profile_path ? profile_path : "", log_dir ? log_dir : "logs", err)) {
        set_q4_err(err);
        delete eng;
        return nullptr;
    }
    return eng;
}

Q4_EXPORT void *q4_open(const char *gguf_path, int max_ctx, const char *profile_path, const char *log_dir) {
    return q4_open_pack("", gguf_path, max_ctx, profile_path, log_dir);
}

Q4_EXPORT void q4_close(void *handle) {
    if (!handle) return;
    auto *eng = static_cast<Qwen4Engine *>(handle);
    eng->logger.logf("INFO", "Closing %s (pack=%s hits=%llu misses=%llu cpu_offloads=%llu staged=%.2f MiB)",
                     eng->family_name.c_str(),
                     eng->pack_active ? "AutoPack" : "GGUF",
                     (unsigned long long)eng->obs.expert_local_hits,
                     (unsigned long long)eng->obs.expert_misses,
                     (unsigned long long)eng->obs.expert_cpu_offloads,
                     double(eng->obs.staged_host_bytes) / (1024.0 * 1024.0));
    delete eng;
}

Q4_EXPORT int q4_profile_read(void *handle,uint32_t *data,int capacity,uint64_t *timers) {
    auto *e=static_cast<Qwen4Engine*>(handle);
    if(!e || e->verify_pending) return -1;
    if(timers) {
        timers[0]=e->cpu_run_ns; timers[1]=e->host_block_ns;
        timers[2]=e->copies; timers[3]=e->bytes_promoted;
        timers[4]=e->obs.expert_local_hits; timers[5]=e->obs.expert_misses;
        timers[6]=e->graph_replays;
    }
    if(data && capacity>=int(e->routes.size())) std::copy(e->routes.begin(),e->routes.end(),data);
    return int(e->routes.size());
}

// Separate versioned extension. q4_profile_read callers allocate exactly 7 counters.
Q4_EXPORT int q4_route_details_v1(void *handle,uint64_t *out,int count) {
    auto *e=static_cast<Qwen4Engine*>(handle);
    if(!e || e->verify_pending || !out || count<8) return -1;
    out[0]=e->split_bytes; out[1]=e->split_experts;
    out[2]=e->layers.launches; out[3]=e->layers.direct; out[4]=e->joined_batches;
    out[5]=e->checked_routes; out[6]=e->resident_routes; out[7]=e->peer_routes;
    return 8;
}

// Verify-only host intervals. Gate time includes the worker barrier and
// overlaps staging in owner mode. Merge is CPU launch time, not GPU duration.
Q4_EXPORT int q4_cold_details_v1(void *handle,uint64_t *out,int count) {
    auto *e=static_cast<Qwen4Engine*>(handle);
    if(!e || e->verify_pending || !out || count<9 || !e->cold_profile) return -1;
    out[0]=e->gate_ns; out[1]=e->down_ns; out[2]=e->route_ns;
    out[3]=e->stage_ns; out[4]=e->merge_ns; out[5]=e->split_batches;
    out[6]=e->split_pending; out[7]=e->owner_overlaps; out[8]=e->cold_tasks;
    return 9;
}

// GPU target projection only. No selector, copy or host work in this interval.
Q4_EXPORT int q4_lm_head_v1(void *handle,uint64_t *out,int count) {
    auto *e=static_cast<Qwen4Engine*>(handle);
    if(!e || e->verify_pending || !out || count<3 || !e->head_events.start) return -1;
    out[0]=e->head_events.calls;
    out[1]=e->head_events.rows;
    out[2]=e->head_events.ns;
    return 3;
}

Q4_EXPORT void q4_reset(void *handle) {
    if (!handle) return;
    static_cast<Qwen4Engine *>(handle)->reset();
}

Q4_EXPORT int q4_info(
    void *handle, int *out_layers, int *out_H, int *out_vocab,
    int *out_experts, int *out_used, int *out_max_ctx, int *out_cache_slots) {
    if (!handle) return -1;
    auto *e = static_cast<Qwen4Engine *>(handle);
    if (out_layers)      *out_layers      = e->desc.n_layers;
    if (out_H)           *out_H           = e->desc.H;
    if (out_vocab)       *out_vocab       = e->desc.vocab_size;
    if (out_experts)     *out_experts     = e->desc.n_experts;
    if (out_used)        *out_used        = e->desc.n_used;
    if (out_max_ctx)     *out_max_ctx     = e->max_ctx;
    if (out_cache_slots) *out_cache_slots = static_cast<int>(e->exp_slot_count);
    return 0;
}

Q4_EXPORT int q4_cache_layout(void *handle, int *fixed, int *used) {
    if(!handle) return -1;
    auto *e=static_cast<Qwen4Engine*>(handle);
    if(fixed) *fixed=int(e->base_slots);
    if(used) *used=int(e->exp_slots_used);
    return int(e->exp_slot_count);
}

Q4_EXPORT int q4_compact_kv(void *handle) {
    return handle && static_cast<Qwen4Engine *>(handle)->compact_kv;
}
Q4_EXPORT int q4_peer_slots(void *handle) {
    auto *e=static_cast<Qwen4Engine *>(handle);
    return e ? int(e->peer_end-e->peer_begin):0;
}

Q4_EXPORT int q4_pack_active(void *handle) {
    if (!handle) return 0;
    return static_cast<Qwen4Engine *>(handle)->pack_active ? 1 : 0;
}

Q4_EXPORT int q4_prefill(void *handle, const int *tokens, int n_tokens) {
    if (!handle || !tokens || n_tokens <= 0) return -1;
    auto *e = static_cast<Qwen4Engine *>(handle);
    if(n_tokens>e->max_ctx-e->pos || !e->join_repair()) return -1;
    try {
        e->drain_swaps();
        if(e->upload_failed) return -1;
        if(e->promo_pending) {
            if(cudaEventSynchronize(e->promo_done)!=cudaSuccess) return -1;
            e->promo_pending=false;
        }
        int used=e->prefill_wide(tokens,n_tokens);
        if(used<0) return -1;
        tokens+=used;
        n_tokens-=used;
    } catch(...) {set_q4_err("Prefill workspace failed"); return -1;}
    constexpr int tile=Qwen4Engine::TILE;
    const bool parallel=e->banks && n_tokens>=2*tile;
    const size_t step=size_t(tile)*e->desc.H;
    int64_t hist[]={e->ple_tok_hist[0],e->ple_tok_hist[1]};
    auto prepare=[&](int offset,float *bank){
        return e->embed_rows(tokens+offset,std::min(tile,n_tokens-offset),hist,bank,bank+step);
    };
    int last_tok=-1, pending_taps=0;
    try {
        if(parallel && !prepare(0,e->banks)) return -1;
        for(int base=0;base<n_tokens;base+=tile) {
            float *bank=parallel ? e->banks+2*step*((base/tile)&1) : nullptr;
            std::future<bool> ahead;
            if(parallel && base+tile<n_tokens)
                ahead=std::async(std::launch::async|std::launch::deferred,prepare,
                                 base+tile,e->banks+2*step*(1-((base/tile)&1)));
            for(int off=base;off<std::min(base+tile,n_tokens);off+=Qwen4Engine::PREFILL_B) {
                const int chunk=std::min(Qwen4Engine::PREFILL_B,n_tokens-off);
                e->capture_taps=e->drafter.loaded;
                int greedy[Qwen4Engine::PREFILL_B]={};
                auto rows=bank ? bank+size_t(off-base)*e->desc.H : nullptr;
                if(!e->forward_batch(tokens+off,chunk,false,greedy,true,off+chunk<n_tokens,rows)) return -1;
                if(e->drafter.loaded) {
                    auto &d=e->drafter;
                    if(d.context_span<=8 || (!pending_taps && off+chunk==n_tokens))
                        d.append_context(chunk,e->streams.compute);
                    else {
                        // Graph nodes write to fixed rows 0..7. Pack completed
                        // taps into a separate region until the span is full.
                        const size_t stride=d.tap_layers.size()*size_t(e->desc.H);
                        auto *packed=d.d_ctx_feat+8*stride;
                        if(cudaMemcpyAsync(packed+size_t(pending_taps)*stride,d.d_ctx_feat,
                               sizeof(float)*stride*chunk,cudaMemcpyDeviceToDevice,e->streams.compute)!=cudaSuccess) return -1;
                        pending_taps+=chunk;
                        if(pending_taps+8>d.context_span || off+chunk==n_tokens) {
                            d.append_context(pending_taps,e->streams.compute,packed);
                            pending_taps=0;
                        }
                    }
                }
                last_tok=greedy[0];
            }
            if(ahead.valid() && !ahead.get()) return -1;
        }
    } catch(...) {set_q4_err("Host prefill staging failed"); return -1;}
    return last_tok;
}

Q4_EXPORT int q4_step(void *handle, int token_id) {
    if (!handle) return -1;
    auto *e = static_cast<Qwen4Engine *>(handle);
    e->capture_taps = e->drafter.loaded;
    int greedy = -1;
    if (!e->forward_batch(&token_id, 1, false, &greedy, false)) return -1;
    if (e->drafter.loaded) {
        e->drafter.append_context(1, e->streams.compute);
    }
    return greedy;
}

Q4_EXPORT int q4_step_batch(void *handle, const int *tokens, int n_tokens, int *out_greedy) {
    if (!handle || !tokens || n_tokens <= 0 || n_tokens > Qwen4Engine::MAX_B) return -1;
    auto *e = static_cast<Qwen4Engine *>(handle);
    e->capture_taps = e->drafter.loaded;
    if (!e->forward_batch(tokens, n_tokens, true, out_greedy, false)) return -1;
    if (e->drafter.loaded) e->drafter.append_context(n_tokens, e->streams.compute);
    return n_tokens;
}

Q4_EXPORT int q4_step_verify(void *handle, const int *tokens, int n_tokens, int *out_greedy) {
    if (!handle || !tokens || n_tokens <= 0 || n_tokens > Qwen4Engine::MAX_B) return -1;
    return static_cast<Qwen4Engine *>(handle)->verify_step(tokens, n_tokens, out_greedy) ? n_tokens : -1;
}

// A lookup is a proposal, never a committed token. It has no DFlash
// selector output but still uses the same target and rollback.
Q4_EXPORT int q4_step_verify_lookup(void *handle,const int *tokens,int count,int *greedy) {
    if (!handle || !greedy || count<2 || count>Qwen4Engine::MAX_B) return -1;
    auto *e=static_cast<Qwen4Engine *>(handle);
    e->selector_rows=0;
    int result=q4_step_verify(handle,tokens,count,greedy);
    if(result==count) e->obs.draft_offered+=count-1;
    return result;
}

Q4_EXPORT int q4_verify_commit(void *handle, int n_accept) {
    if (!handle) return -1;
    return static_cast<Qwen4Engine *>(handle)->verify_commit(n_accept) ? 0 : -1;
}

Q4_EXPORT int q4_logits(void *handle, int row_idx, float *out_f32, int n_vocab) {
    if (!handle || !out_f32 || row_idx < 0 || row_idx >= Qwen4Engine::MAX_B) return -1;
    auto *e = static_cast<Qwen4Engine *>(handle);
    e->ensure_full_logits();
    int n = std::min(n_vocab, e->desc.vocab_size);
    cudaMemcpyAsync(out_f32, e->d_logits + size_t(row_idx) * e->desc.vocab_size, size_t(n) * sizeof(float), cudaMemcpyDeviceToHost, e->streams.compute);
    cudaStreamSynchronize(e->streams.compute);
    return n;
}

// Optional sampling ABI. The next target forward produces compact K-stride
// rows at the existing completion fence instead of a second host round trip.
Q4_EXPORT int q4_prepare_sampling(void *handle, int k, int penalties) {
    if(!handle || k<0 || k>64) return -1;
    auto *e=static_cast<Qwen4Engine*>(handle);
    e->ready_rows=e->ready_k=0;
    e->shortlist=penalties ? 0 : k;
    e->need_full_logits=(penalties != 0);
    if(penalties && cudaMemsetAsync(e->d_counts,0,size_t(e->desc.vocab_size)*sizeof(int),e->streams.compute)!=cudaSuccess) return -1;
    return 0;
}

__global__ void k_apply_counts(float *x, int *counts, int n, int last, float rep, float pres, float freq) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int c=counts[i]+(i==last);
    if(!c) return;
    counts[i]=c;
    float val=x[i];
    val=val>0.f ? val/rep : val*rep;
    x[i]=__fsub_rn(__fsub_rn(val,pres),__fmul_rn(freq,float(c)));
}

struct BatchPenTokens { int tok[16]; };

__global__ void k_apply_counts_batch(
    float *logits, const int *counts, int vocab, int M,
    BatchPenTokens bt, float rep, float pres, float freq) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vocab) return;
    int c = counts[i];
    for (int m = 0; m < M; ++m) {
        if (i == bt.tok[m]) ++c;
        if (c > 0) {
            float &dst = logits[size_t(m) * vocab + i];
            float val = dst;
            val = (val > 0.f) ? (val / rep) : (val * rep);
            dst = __fsub_rn(__fsub_rn(val, pres), __fmul_rn(freq, float(c)));
        }
    }
}

__global__ void k_commit_counts(int *counts, int vocab, BatchPenTokens bt, int n_accept) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        for (int m = 0; m < n_accept; ++m) {
            int t = bt.tok[m];
            if (unsigned(t) < unsigned(vocab)) counts[t] += 1;
        }
    }
}

// Penalties use target-only decode. Called once per generated token, after
// q4_step has written fresh logits, never on speculative or prompt rows.
Q4_EXPORT int q4_adjust_logits(void *handle,int last,float rep,float pres,float freq) {
    if(!handle || rep<=0) return -1;
    auto *e=static_cast<Qwen4Engine*>(handle);
    int n=e->desc.vocab_size;
    if(last<0 || last>=n || e->shortlist) return -1;
    e->ensure_full_logits();
    k_apply_counts<<<(n+255)/256,256,0,e->streams.compute>>>(e->d_logits,e->d_counts,n,last,rep,pres,freq);
    return cudaGetLastError()==cudaSuccess ? 0 : -1;
}

// Exact speculative batched penalty adjustment: adjusts rows 0..n_rows-1 in-place
// using cumulative counts `d_counts + tokens[0..m]` WITHOUT mutating `d_counts`!
// Call `q4_commit_counts(handle, tokens, 1 + acc)` after verification commits.
Q4_EXPORT int q4_adjust_logits_batch(
    void *handle, const int *tokens, int n_rows, float rep, float pres, float freq) {
    if (!handle || !tokens || n_rows <= 0 || n_rows > Qwen4Engine::MAX_B || rep <= 0.f) return -1;
    auto *e = static_cast<Qwen4Engine *>(handle);
    const int n = e->desc.vocab_size;
    if (e->shortlist) return -1;
    e->ensure_full_logits();
    BatchPenTokens bt{};
    for (int m = 0; m < n_rows; ++m) bt.tok[m] = tokens[m];
    e->ready_rows = e->ready_k = 0;
    k_apply_counts_batch<<<(n + 255) / 256, 256, 0, e->streams.compute>>>(
        e->d_logits, e->d_counts, n, n_rows, bt, rep, pres, freq);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

Q4_EXPORT int q4_commit_counts(void *handle, const int *tokens, int n_accept) {
    if (!handle || !tokens || n_accept < 0 || n_accept > Qwen4Engine::MAX_B) return -1;
    if (n_accept == 0) return 0;
    auto *e = static_cast<Qwen4Engine *>(handle);
    BatchPenTokens bt{};
    for (int m = 0; m < n_accept; ++m) bt.tok[m] = tokens[m];
    k_commit_counts<<<1, 1, 0, e->streams.compute>>>(e->d_counts, e->desc.vocab_size, bt, n_accept);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

Q4_EXPORT int q4_top_k_batch(void *handle, int n_rows, int k, int *out_ids, float *out_vals) {
    if (!handle || !out_ids || !out_vals || n_rows <= 0 || n_rows > Qwen4Engine::MAX_B || k <= 0) return -1;
    auto *e = static_cast<Qwen4Engine *>(handle);
    int kk = (k > 64) ? 64 : k;
    if(e->ready_k==kk && n_rows<=e->ready_rows) {
        memcpy(out_ids,e->h_topk_ids,size_t(n_rows)*kk*sizeof(int));
        memcpy(out_vals,e->h_topk_vals,size_t(n_rows)*kk*sizeof(float));
        return kk;
    }
    e->ensure_full_logits();
    wizza::qwen4::select_vocab(
        e->streams.compute, e->d_logits, n_rows, e->desc.vocab_size, kk,
        e->d_topk_ids, e->d_topk_vals, 64, e->d_tile_ids, e->d_tile_scores);
    cudaMemcpyAsync(e->h_topk_ids,  e->d_topk_ids,  size_t(n_rows) * 64u * sizeof(int),   cudaMemcpyDeviceToHost, e->streams.compute);
    cudaMemcpyAsync(e->h_topk_vals, e->d_topk_vals, size_t(n_rows) * 64u * sizeof(float), cudaMemcpyDeviceToHost, e->streams.compute);
    cudaStreamSynchronize(e->streams.compute);
    for (int m = 0; m < n_rows; ++m) {
        memcpy(out_ids  + size_t(m) * kk, e->h_topk_ids  + size_t(m) * 64, size_t(kk) * sizeof(int));
        memcpy(out_vals + size_t(m) * kk, e->h_topk_vals + size_t(m) * 64, size_t(kk) * sizeof(float));
    }
    return kk;
}

Q4_EXPORT int q4_top_k(void *handle, int row_idx, int k, int *out_ids, float *out_vals) {
    if (!handle || !out_ids || !out_vals || row_idx < 0 || row_idx >= Qwen4Engine::MAX_B || k <= 0) return -1;
    auto *e = static_cast<Qwen4Engine *>(handle);
    int kk = (k > 64) ? 64 : k;
    if(e->ready_k==kk && row_idx<e->ready_rows) {
        memcpy(out_ids,e->h_topk_ids+size_t(row_idx)*kk,kk*sizeof(int));
        memcpy(out_vals,e->h_topk_vals+size_t(row_idx)*kk,kk*sizeof(float));
        return kk;
    }
    e->ensure_full_logits();
    wizza::qwen4::select_vocab(
        e->streams.compute, e->d_logits + size_t(row_idx) * e->desc.vocab_size, 1, e->desc.vocab_size, kk,
        e->d_topk_ids, e->d_topk_vals, 64, e->d_tile_ids, e->d_tile_scores);
    cudaMemcpyAsync(out_ids,  e->d_topk_ids,  size_t(kk) * sizeof(int),   cudaMemcpyDeviceToHost, e->streams.compute);
    cudaMemcpyAsync(out_vals, e->d_topk_vals, size_t(kk) * sizeof(float), cudaMemcpyDeviceToHost, e->streams.compute);
    cudaStreamSynchronize(e->streams.compute);
    return kk;
}

Q4_EXPORT int q4_snap_save(void *handle, int slot) {
    if (!handle) return -1;
    try { return static_cast<Qwen4Engine *>(handle)->save_snapshot(slot) ? 0 : -1; }
    catch(...) { return -1; }
}

Q4_EXPORT int q4_snap_restore(void *handle, int slot) {
    if (!handle) return -1;
    return static_cast<Qwen4Engine *>(handle)->restore_snapshot(slot) ? 0 : -1;
}

Q4_EXPORT int q4_begin_rows(void *handle,const int *prompt,int count,const int *code,int nc) {
    if(!handle || count<0 || (count && !prompt) || nc<0 || nc>256 || (nc && !code)) return -1;
    auto *e=static_cast<Qwen4Engine *>(handle);
    auto &b=e->drafter.gpu_selector.bank;
    b.begin(prompt,count,code,nc);
    return b.used;
}

Q4_EXPORT int q4_draft_open(void *handle, const char *pack_path, const char *vocab_path) {
    if (!handle || !pack_path || !pack_path[0]) return -1;
    std::string err;
    if (!static_cast<Qwen4Engine *>(handle)->open_draft(pack_path, vocab_path ? vocab_path : "", err)) {
        set_q4_err(err);
        return -1;
    }
    return 0;
}

Q4_EXPORT int q4_draft_propose_adaptive(void *handle, int anchor_token, int max_draft, int *out_tokens, float minimum) {
    if (!handle || !out_tokens || max_draft <= 0) return -1;
    auto *e = static_cast<Qwen4Engine *>(handle);
    e->ready_rows=e->ready_k=0;
    e->selector_rows=0;
    if (!e->drafter.loaded) return 0;
    // The non-causal drafter sees the full trained block. Width is only
    // a bound on the number of rows sent to the head and the verifier.
    const int B = e->drafter.block_size;
    const int H = e->desc.H;

    // Anchor token embedding + pre-cached mask token embeddings (7x faster!)
    const uint64_t emb_rb = wizza::loader::row_bytes(e->desc.token_embd.type_id, H);
    const auto &emb_mf = e->gm.shards[e->desc.token_embd.shard_idx];
    uint8_t raw_stack[10240];
    int atok = (anchor_token >= 0 && anchor_token < e->desc.vocab_size) ? anchor_token : 0;
    const uint8_t *asrc = emb_mf.mapped
        ? (emb_mf.mapped + e->desc.token_embd.abs_offset + uint64_t(atok) * emb_rb)
        : (emb_mf.pread_exact(e->desc.token_embd.abs_offset + uint64_t(atok) * emb_rb, raw_stack, size_t(emb_rb)), raw_stack);
    wizza::quant::host_dequant_row(e->desc.token_embd.type_id, asrc, e->h_emb_buf, H);
    for (int b = 1; b < B; ++b) {
        memcpy(e->h_emb_buf + size_t(b) * H, e->cached_mask_emb.data(), size_t(H) * sizeof(float));
    }

    cudaStream_t st = e->streams.compute;
    cudaMemcpyAsync(e->drafter.d_h, e->h_emb_buf, size_t(B) * H * sizeof(float), cudaMemcpyHostToDevice, st);
    if (cudaMemcpyAsync(e->draft_pos_storage,&e->drafter.ctx_len,sizeof(int),cudaMemcpyHostToDevice,st)!=cudaSuccess)
        return -1;
    auto &selector=e->drafter.gpu_selector;
    if (selector.packed && selector.tables && e->drafter.d_draft_vocab &&
        wizza::quant::has_fast_dp4a(e->ty_lm_head) &&
        !getenv("WIZZA_DF2_NO_SEL") &&
        (!getenv("WIZZA_Q4_DRAFT_GRAPH") || atoi(getenv("WIZZA_Q4_DRAFT_GRAPH"))) &&
        selector.stage_anchor(anchor_token,st)) {
        const int n=std::min(max_draft,B-1);
        auto &bank=selector.bank;
        if(!bank.upload(selector.tables,selector.packed,st)) return -1;
        const int *subset=bank.device ? bank.device : e->drafter.d_draft_vocab;
        e->replay(910+n,st,[&]() {
            auto &df=e->drafter;
            df.forward_block(B,st,e->draft_pos_storage);
            const float *hn=df.d_hn+H;
            wizza::quant::k_quantize_acts<<<dim3((H+255)/256,n),256,0,st>>>(hn,e->d_act,H,H,e->act_stride);
            wizza::quant::launch_gemv(df.sel_hidden_proj.type_id,df.sel_hidden_proj.d_ptr,
                df.sel_rank,H,n,hn,H,e->d_act,e->act_stride,df.d_sel_h,df.sel_rank,false,1.f,st);
            if (e->bp_head.ready) {
                e->bp_head.subset_gemv(subset, selector.packed, n, e->d_act, e->act_stride,
                                       e->d_logits, selector.packed, st);
            } else {
                wizza::quant::launch_subset_gemv(e->ty_lm_head,e->d_lm_head,subset,
                    selector.packed,H,n,e->d_act,e->act_stride,e->d_logits,selector.packed,st);
            }
            if(bank.device)
                wizza::qwen4::mask_draft_tail<<<dim3(4,n),256,0,st>>>(
                    e->d_logits,selector.packed,bank.base,bank.device+selector.packed);
            wizza::qwen4::select_vocab(st,e->d_logits,n,selector.packed,16,e->d_topk_ids,e->d_topk_vals,64,
                e->d_tile_ids,e->d_tile_scores);
            selector.enqueue(n,e->d_topk_ids,e->d_topk_vals,subset,df.d_sel_h,st);
        });
        e->drain_swaps();
        int picked=selector.finish(n,out_tokens,minimum,st);
        if(e->upload_failed) {set_q4_err("Promotion upload failed during draft");return -1;}
        if(picked<=0 || e->graph_fault) {set_q4_err("Draft graph execution failed");return -1;}
        e->selector_rows=picked; e->obs.draft_offered+=picked;
        if (e->desc.has_ple && e->ple_engine.is_direct()) {
            e->ple_engine.prefetch_speculative(out_tokens, picked, e->ple_tok_hist);
        }
        return picked;
    }
    e->replay(900,st,[&](){ e->drafter.forward_block(B, st, e->draft_pos_storage); });
    if (e->graph_fault) return -1;

    int n_prop = std::min(max_draft, B - 1);
    const float *hn_prop = e->drafter.d_hn + size_t(1) * H;
    wizza::quant::k_quantize_acts<<<dim3((H + 255) / 256, n_prop), 256, 0, st>>>(hn_prop, e->d_act, H, H, e->act_stride);

    bool use_sel = e->drafter.has_candidate_selector();
    if (const char *ev = getenv("WIZZA_DF2_NO_SEL")) {
        if (ev[0] == '1') use_sel = false;
    }
    if (use_sel) {
        wizza::quant::launch_gemv(
            e->drafter.sel_hidden_proj.type_id, e->drafter.sel_hidden_proj.d_ptr,
            e->drafter.sel_rank, H, n_prop,
            hn_prop, H, e->d_act, e->act_stride, e->drafter.d_sel_h, e->drafter.sel_rank, false, 1.0f, st);

    }

    // Universal multi-row compact `draft_vocab` subset LM head across ALL fast DP4A quant types!
    int eff_vocab = e->desc.vocab_size;
    bool used_subset = false;
    if (e->drafter.d_draft_vocab && !e->drafter.h_draft_vocab.empty()) {
        int sub_n = static_cast<int>(e->drafter.h_draft_vocab.size());
        if (e->bp_head.ready && e->bp_head.subset_gemv(e->drafter.d_draft_vocab, sub_n, n_prop,
                                                        e->d_act, e->act_stride, e->d_logits, sub_n, st)) {
            eff_vocab = sub_n;
            used_subset = true;
        } else if (!e->bp_head.ready && wizza::quant::launch_subset_gemv(
                e->ty_lm_head, e->d_lm_head, e->drafter.d_draft_vocab,
                sub_n, H, n_prop, e->d_act, e->act_stride, e->d_logits, sub_n, st)) {
            eff_vocab = sub_n;
            used_subset = true;
        }
    }
    if (!used_subset) {
        if (e->bp_head.ready) {
            e->bp_head.full_gemv(n_prop, e->d_act, e->act_stride, e->d_logits, e->desc.vocab_size, st);
        } else {
            wizza::quant::launch_gemv(e->ty_lm_head, e->d_lm_head, e->desc.vocab_size, H, n_prop,
                                      hn_prop, H, e->d_act, e->act_stride, e->d_logits, e->desc.vocab_size, false, 1.0f, st);
        }
    }

    if (use_sel) {
        int tk = std::max(1, std::min(e->drafter.sel_top_k, 64));
        wizza::qwen4::select_vocab(st,e->d_logits,n_prop,eff_vocab,tk,e->d_topk_ids,e->d_topk_vals,64,
                                   e->d_tile_ids,e->d_tile_scores);
        int picked = e->drafter.select_device(anchor_token, n_prop, tk, used_subset,
                                                e->d_topk_ids, e->d_topk_vals, out_tokens, minimum, st);
        if (picked < 0) { set_q4_err("DFlash2 selector failed"); return -1; }
        if (picked > 0) {
            e->selector_rows=picked;
            e->obs.draft_offered += static_cast<uint64_t>(picked);
            return picked;
        }
        cudaMemcpyAsync(e->h_sel_h, e->drafter.d_sel_h,
                        size_t(n_prop) * size_t(e->drafter.sel_rank) * sizeof(float), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(e->h_topk_ids,  e->d_topk_ids,  size_t(n_prop) * 64u * sizeof(int),   cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(e->h_topk_vals, e->d_topk_vals, size_t(n_prop) * 64u * sizeof(float), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);

        int cand_ids[8 * 64];
        float cand_vals[8 * 64];
        for (int m = 0; m < n_prop; ++m) {
            for (int k = 0; k < tk; ++k) {
                int raw_id = e->h_topk_ids[m * 64 + k];
                cand_ids[m * tk + k] = (used_subset && raw_id >= 0 && raw_id < eff_vocab)
                    ? e->drafter.h_draft_vocab[raw_id] : raw_id;
                cand_vals[m * tk + k] = e->h_topk_vals[m * 64 + k];
            }
        }
        n_prop = e->drafter.run_candidate_selector(anchor_token, n_prop, tk, e->h_sel_h, cand_ids, cand_vals, out_tokens, minimum);
    } else {
        wizza::qwen4::select_vocab(st,e->d_logits,n_prop,eff_vocab,1,e->d_argmax,nullptr,1,e->d_tile_ids,e->d_tile_scores);
        cudaMemcpyAsync(e->h_argmax, e->d_argmax, size_t(n_prop) * sizeof(int), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        for (int i = 0; i < n_prop; ++i) {
            int raw_id = e->h_argmax[i];
            out_tokens[i] = (used_subset && raw_id >= 0 && raw_id < eff_vocab)
                ? e->drafter.h_draft_vocab[raw_id] : raw_id;
        }
    }

    e->obs.draft_offered += static_cast<uint64_t>(n_prop);
    return n_prop;
}

// The GPU ranked these rows before any random choices were made. Expose
// the exact shortlists so sampling can use a normalized proposal law.
Q4_EXPORT int q4_proposal_rows(void *handle, int *ids, float *scores) {
    if (!handle || !ids || !scores) return -1;
    auto *e=static_cast<Qwen4Engine *>(handle);
    const auto *r=e->drafter.gpu_selector.host;
    if (!r || !e->selector_rows) return 0;
    memcpy(ids,r->ids,size_t(e->selector_rows)*sizeof(r->ids[0]));
    memcpy(scores,r->scores,size_t(e->selector_rows)*sizeof(r->scores[0]));
    return e->selector_rows;
}

// Core v3 stateless Philox4x32-10 Coupled Speculative Rejection Sampling exports (exact match to wz_propose_v2 / wz_reject_v2!)
Q4_EXPORT int q4_propose_v2(uint64_t seed, uint64_t anchor, int rows, int cols, double temp,
                            const int *ids, const float *scores, int *tokens, double *q) {
    if (rows < 1 || rows > 7 || cols < 1 || cols > 16 || !ids || !scores || !tokens || !q) return -2;
    for (int i = 0; i < rows; ++i) {
        int off = i * cols;
        if (!wz::spec::draft(ids + off, scores + off, cols, temp, wz::spec::Philox(seed, anchor, uint32_t(i), 0).u(),
                             q + off, tokens[i])) return -2;
    }
    return rows;
}

Q4_EXPORT int q4_reject_v2(uint64_t seed, uint64_t anchor, int n, int k, const int *candidates,
                           const int *ids, const float *probabilities, int cols,
                           const int *qids, const double *q, int *next) {
    if (n < 1 || n > 15 || k < 1 || k > 64 || !ids || !probabilities || !next || !candidates ||
        cols < 0 || cols > 16 || (cols && (!qids || !q))) return -2;
    using wz::spec::Philox;
    for (int i = 0; i <= n; ++i) {
        bool bonus = (i == n);
        if (!bonus && candidates[i] < 0) return -2;
        int rc = wz::spec::decide(ids + i * k, probabilities + i * k, k, bonus ? -1 : candidates[i],
            cols && !bonus ? qids + i * cols : nullptr, cols && !bonus ? q + i * cols : nullptr, bonus ? 0 : cols,
            Philox(seed, anchor, uint32_t(i), 1).u(), Philox(seed, anchor, uint32_t(i), bonus ? 3u : 2u).u(), *next);
        if (rc < 0) return -3;
        if (!rc) return i;
    }
    return -3;
}

#include "qwen4_sample_window.inl"

Q4_EXPORT int q4_draft_propose(void *handle, int anchor_token, int max_draft, int *out_tokens) {
    return q4_draft_propose_adaptive(handle, anchor_token, max_draft, out_tokens, 0.f);
}

Q4_EXPORT int q4_telemetry(void *handle, wizza_telemetry_t *out) {
    if (!handle || !out) return -1;
    auto *e = static_cast<Qwen4Engine *>(handle);
    e->obs.fill_abi(e->ctrl, out);
    return 0;
}

#include "qwen4_generation.cuh"

#include "qwen4_snapshot.cuh"

#include "qwen4_hc_forward.inl"
