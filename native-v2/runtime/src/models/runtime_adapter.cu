// Wizza Native Runtime — Unified C ABI v1 Core Library (`wizza_runtime.{dll,so}`)
// Exports C ABI v1 hardware discovery, directed P2P probe, GGUF inspection,
// byte-exact execution planning, and runtime diagnostics.
// 100% Wizza-authored. Zero Strata, zero llama.cpp.
#include "../../include/wizza/runtime_abi.h"
#include "../hardware/device_probe.cuh"
#include "../loader/gguf_loader.cuh"
#include "../memory/memory_manager.cuh"
#include "../runtime/scheduler.cuh"
#include "../transport/transport.cuh"
#include "../transport/peer_experts.cuh"
#include "../transport/dma_batch.cuh"
#include "../transport/pinned_ring.cuh"
#include "../memory/vmm_elastic.cuh"
#include "../memory/pinned_arena.hpp"
#include "../runtime/pdl.cuh"
#include "../runtime/host_graph_launch.hpp"
#include "../hardware/waitpkg_pause.hpp"
#include "../platform/direct_file.hpp"
#include "../session/conversation_cache.hpp"
#include "../kernels/kv_q4_hadamard.cuh"
#include "../kernels/blackwell_fp4_fp8.cuh"
#include "../spec/draft_policy.hpp"
#include "../spec/mtp_head.cuh"

#include <stdio.h>
#include <string.h>
#include <string>

#ifdef _WIN32
#define WIZZA_EXPORT extern "C" __declspec(dllexport)
#else
#define WIZZA_EXPORT extern "C" __attribute__((visibility("default")))
#endif

static thread_local char g_last_err[512] = "";

static void set_err(const char *msg) {
    snprintf(g_last_err, sizeof(g_last_err), "%s", msg ? msg : "");
}

static wizza_status_t rt_query_abi(wizza_abi_info_t *out_info) {
    if (!out_info || out_info->struct_size < sizeof(wizza_abi_info_t)) return WIZZA_ERR_INVALID_ARG;
    memset(out_info, 0, sizeof(*out_info));
    out_info->struct_size = sizeof(wizza_abi_info_t);
    out_info->abi_version = WIZZA_RUNTIME_ABI_VERSION;
    out_info->model_family = WIZZA_MODEL_UNKNOWN;
    out_info->max_draft_tokens = 15;
    out_info->max_verify_rows = 16;
    out_info->max_batch_tokens = 64;
    out_info->supports_prefix_snapshot = 1;
    out_info->supports_cpu_mixed_iq = 1;
    out_info->supports_multi_gpu_cache = 1;
    out_info->uses_llamacpp = 0;
    snprintf(out_info->runtime_id, sizeof(out_info->runtime_id), "wizza-native-runtime-v5");
    return WIZZA_OK;
}

static wizza_status_t rt_enumerate_devices(wizza_device_info_t *out_devs, uint32_t max_devs, uint32_t *out_count) {
    return wizza::hw::enumerate_visible_devices(out_devs, max_devs, out_count);
}

static wizza_status_t rt_probe_peer_link(int32_t src_ord, int32_t dst_ord, wizza_peer_link_t *out_link) {
    return wizza::hw::probe_directed_peer(src_ord, dst_ord, out_link);
}

// Validate the draft container before reporting it as a candidate.
// The model-specific loader makes the final compatibility decision.
static bool valid_draft(const char *path, const wizza_model_desc_t &desc, uint64_t &bytes) {
    wizza::loader::MappedFile f;
    if (!f.open_ro(path) || f.size < 16) return false;
    uint32_t h[3];
    if (!f.pread_exact(0,h,sizeof(h))) return false;
    bytes=f.size;
    if (memcmp(h,"DF2P",4)==0) {
        if (desc.model_family!=WIZZA_MODEL_QWEN4 && desc.model_family!=WIZZA_MODEL_FLASHNEXT) return false;
        if (h[1]!=1 || !h[2] || h[2]>1048576 || uint64_t(h[2])+12>=f.size) return false;
        std::string cfg(h[2],'\0');
        if (!f.pread_exact(12,cfg.data(),cfg.size())) return false;
        return cfg.find("cfg hidden "+std::to_string(desc.n_embd)+"\n")==0 &&
               cfg.find("cfg layers ")!=std::string::npos && cfg.find("cfg taps ")!=std::string::npos;
    }
    if (memcmp(h,"GGUF",4)!=0) return false;
    wizza::loader::GgufModel draft;
    if (!draft.load(path,false) || draft.tensors.empty()) return false;
    auto arch=draft.get_str("general.architecture");
    return arch.find("dflash")!=std::string::npos || draft.find("d.fc.weight") || draft.find("fc.weight");
}

struct Geometry { uint64_t fixed=0, stride=0, types=0, expert_bytes=0; };
static wizza_status_t inspect_detail(const char *target_path, const char *draft_path, wizza_model_desc_t *out_desc, Geometry *geom) {
    if (!target_path || !out_desc || out_desc->struct_size < sizeof(wizza_model_desc_t))
        return WIZZA_ERR_INVALID_ARG;

    wizza::loader::GgufModel m;
    if (!m.load(target_path, false)) {
        set_err(m.last_error.c_str());
        return WIZZA_ERR_INVALID_MODEL;
    }

    memset(out_desc, 0, sizeof(*out_desc));
    out_desc->struct_size = sizeof(wizza_model_desc_t);
    std::string arch = m.get_str("general.architecture");
    int64_t blocks = m.get_i64(arch + ".block_count", 0);
    int64_t nextn  = m.get_i64(arch + ".nextn_predict_layers", 0);
    int64_t trunk  = blocks - nextn;

    if (arch == "nemochonk")         out_desc->model_family = WIZZA_MODEL_NEMOCHONK;
    else if (arch == "muse-glimmer") out_desc->model_family = WIZZA_MODEL_MUSE;
    else if (arch == "qwen4exp")     out_desc->model_family = (trunk >= 48) ? WIZZA_MODEL_FLASHNEXT : WIZZA_MODEL_QWEN4;
    else                             out_desc->model_family = WIZZA_MODEL_UNKNOWN;

    out_desc->n_layer = static_cast<uint32_t>(trunk > 0 ? trunk : blocks);
    out_desc->n_embd = static_cast<uint32_t>(m.get_i64(arch + ".embedding_length", 0));
    out_desc->n_experts = static_cast<uint32_t>(m.get_i64(arch + ".expert_count", 0));
    out_desc->n_experts_used = static_cast<uint32_t>(m.get_i64(arch + ".expert_used_count", 0));
    out_desc->max_context = static_cast<uint32_t>(m.get_i64(arch + ".context_length", 32768));
    out_desc->shard_count = static_cast<uint32_t>(m.shards.size());
    if (out_desc->model_family == WIZZA_MODEL_UNKNOWN || !out_desc->n_layer || !out_desc->n_embd) {
        set_err("Unsupported GGUF architecture or incomplete metadata");
        return WIZZA_ERR_UNSUPPORTED_CAP;
    }
    if (draft_path && draft_path[0]) {
        if (!valid_draft(draft_path,*out_desc,out_desc->draft_bytes)) {
            set_err("Draft missing, malformed or incompatible with target");
            return WIZZA_ERR_INVALID_MODEL;
        }
        out_desc->has_draft=1;
    }
    uint64_t total_b = 0;
    for (const auto &s : m.shards) total_b += s.size;
    out_desc->target_bytes = total_b;
    const auto *emb = m.find("token_embd.weight");
    if (emb && emb->ndim >= 2) out_desc->n_vocab = static_cast<uint32_t>(emb->dims[1]);
    if (geom) {
        for (const auto &pair : m.tensors) {
            const auto &t=pair.second;
            if (t.type_id>=0 && t.type_id<64) geom->types |= uint64_t(1)<<t.type_id;
            if (t.name.find("_exps.")!=std::string::npos) geom->expert_bytes+=t.nbytes;
        }
        uint64_t heads=m.get_i64(arch+".attention.head_count_kv",2);
        uint64_t dim=m.get_i64(arch+".attention.key_length",256);
        if (heads>1024 || dim>8192 || trunk<=0 || trunk>4096) {
            set_err("Invalid attention geometry"); return WIZZA_ERR_INVALID_MODEL;
        }
        if (arch=="nemochonk") geom->stride=10240;
        if (arch=="muse-glimmer") {
            uint64_t swa=m.get_i64(arch+".attention.sliding_window",2048);
            geom->stride=13*heads*dim*4;
            geom->fixed=39*(swa+64)*heads*dim*4;
        }
        if (arch=="qwen4exp") {
            auto rec=m.get_kv("qwen4exp.attention.recurrent_layers");
            int64_t step=m.get_i64("qwen4exp.full_attention_interval",4);
            if (step<=0) {set_err("Invalid attention interval"); return WIZZA_ERR_INVALID_MODEL;}
            for (int l=0;l<trunk;++l) {
                bool gdn=rec && size_t(l)<rec->bool_arr.size() ? rec->bool_arr[l] : (l+1)%step!=0;
                if (!gdn) geom->stride+=heads*dim*4;
            }
        }
    }
    return WIZZA_OK;
}

static wizza_status_t rt_inspect_model(const char *t,const char *d,wizza_model_desc_t *out) {
    return inspect_detail(t,d,out,nullptr);
}

static wizza_status_t rt_plan(
    const wizza_model_desc_t *desc,
    uint32_t req_context,
    int32_t allow_draft,
    wizza_exec_plan_t *out_plan) {
    if (!desc || desc->struct_size < sizeof(*desc) || !out_plan || out_plan->struct_size < sizeof(wizza_exec_plan_t))
        return WIZZA_ERR_INVALID_ARG;
    memset(out_plan, 0, sizeof(*out_plan));
    out_plan->struct_size = sizeof(wizza_exec_plan_t);
    out_plan->plan_version = 1;

    wizza_device_info_t devs[WIZZA_MAX_DEVICES];
    uint32_t n_devs = 0;
    const auto status = rt_enumerate_devices(devs, WIZZA_MAX_DEVICES, &n_devs);
    if (status != WIZZA_OK) return status;
    if (n_devs > WIZZA_MAX_DEVICES) {
        set_err("CUDA device count exceeds the plan ABI");
        return WIZZA_ERR_UNSUPPORTED_CAP;
    }
    for (uint32_t i = 0; i < n_devs; ++i) {
        if (devs[i].cuda_ordinal < 0 || devs[i].cuda_ordinal >= WIZZA_MAX_DEVICES) {
            set_err("Invalid CUDA-visible ordinal");
            return WIZZA_ERR_UNSUPPORTED_CAP;
        }
    }
    if (n_devs == 0) {
        set_err("No visible CUDA devices");
        return WIZZA_ERR_UNSUPPORTED_CAP;
    }

    uint32_t ctx = req_context ? req_context : 65536u;
    if (desc->max_context && ctx > desc->max_context) {
        if (req_context) {set_err("Requested context exceeds model metadata"); return WIZZA_ERR_UNSUPPORTED_CAP;}
        ctx=desc->max_context;
    }

    out_plan->primary_ordinal = static_cast<uint32_t>(devs[0].cuda_ordinal);
    out_plan->context_requested = req_context;
    out_plan->context_allocated = ctx;
    out_plan->draft_enabled = (allow_draft && desc->has_draft) ? 1u : 0u;
    out_plan->verify_rows = (desc->model_family == WIZZA_MODEL_MUSE) ? 16u : 8u;
    out_plan->prefill_chunk = 8u;
    out_plan->cpu_mixed_iq_enabled = (desc->n_experts > 0) ? 1u : 0u;

    for (uint32_t i = 0; i < n_devs && i < WIZZA_MAX_DEVICES; ++i) {
        uint64_t safety = (devs[i].vram_total_bytes <= (12ULL << 30)) ? (768ULL << 20) : (1024ULL << 20);
        out_plan->gpu_budget_bytes[devs[i].cuda_ordinal] =
            devs[i].vram_free_bytes > safety ? (devs[i].vram_free_bytes - safety) : 0ULL;
    }
    out_plan->strategy = WIZZA_PLAN_SINGLE_GPU;
    out_plan->peer_count = 0;
    if (n_devs > 1 && desc->n_experts > 0) {
        auto verified = wizza::core_v3::discover_verified_peers(int(out_plan->primary_ordinal), 4.0);
        if (!verified.empty()) {
            out_plan->strategy = WIZZA_PLAN_REMOTE_EXPERT_CACHE;
            out_plan->peer_count = static_cast<uint32_t>(std::min<size_t>(verified.size(), WIZZA_MAX_DEVICES - 1));
            for (uint32_t p = 0; p < out_plan->peer_count; ++p) {
                out_plan->peer_ordinals[p] = static_cast<uint32_t>(verified[p].dst_ord);
            }
        } else {
            snprintf(out_plan->fallback_reason, sizeof(out_plan->fallback_reason),
                     "peer P2P probe unverified or below 4 GB/s (safe single-GPU fallback)");
        }
    } else if (n_devs > 1) {
        snprintf(out_plan->fallback_reason, sizeof(out_plan->fallback_reason), "dense model fits single primary GPU");
    }
    // Necessary lower bound, never a claim that allocation has succeeded.
    uint64_t floor=0;
    if (desc->model_family==WIZZA_MODEL_NEMOCHONK)
        floor=uint64_t(ctx)*10240 + (out_plan->draft_enabled ? (uint64_t(ctx)+16384)*4096:0);
    if (floor>=out_plan->gpu_budget_bytes[out_plan->primary_ordinal]) {
        set_err("KV alone exceeds usable VRAM at requested context");
        return WIZZA_ERR_OUT_OF_MEMORY;
    }
    return WIZZA_OK;
}

static const char *rt_last_error(void) { return g_last_err; }

WIZZA_EXPORT int wizza_runtime_abi(void) { return static_cast<int>(WIZZA_RUNTIME_ABI_VERSION); }
WIZZA_EXPORT int wizza_runtime_uses_llamacpp(void) { return 0; }
WIZZA_EXPORT wizza_status_t wizza_query_abi(wizza_abi_info_t *out) { return rt_query_abi(out); }
WIZZA_EXPORT wizza_status_t wizza_enumerate_devices(wizza_device_info_t *devs, uint32_t max_d, uint32_t *cnt) {
    return rt_enumerate_devices(devs, max_d, cnt);
}
WIZZA_EXPORT wizza_status_t wizza_probe_peer_link(int32_t s, int32_t d, wizza_peer_link_t *out) {
    return rt_probe_peer_link(s, d, out);
}
WIZZA_EXPORT wizza_status_t wizza_inspect_model(const char *t, const char *d, wizza_model_desc_t *out) {
    return rt_inspect_model(t, d, out);
}
WIZZA_EXPORT wizza_status_t wizza_plan(const wizza_model_desc_t *d, uint32_t ctx, int32_t draft, wizza_exec_plan_t *out) {
    return rt_plan(d, ctx, draft, out);
}
WIZZA_EXPORT const char *wizza_last_error(void) { return rt_last_error(); }

// In-process admission for worker sessions. This is a lower bound, not
// a promise that weights, scratch and all model-specific buffers will fit.
WIZZA_EXPORT const char *wizza_prepare_session(const char *target, const char *draft, uint32_t ctx) {
    static thread_local char result[1024];
    try {
        wizza_model_desc_t desc{}; desc.struct_size=sizeof(desc);
        wizza_exec_plan_t plan{}; plan.struct_size=sizeof(plan);
        Geometry geom{};
        if (!target || !ctx || inspect_detail(target,draft,&desc,&geom)!=WIZZA_OK) return nullptr;
        if (rt_plan(&desc,ctx,desc.has_draft,&plan)!=WIZZA_OK) return nullptr;
        const uint64_t budget=plan.gpu_budget_bytes[plan.primary_ordinal];
        const uint64_t kv=geom.fixed+uint64_t(ctx)*geom.stride;
        if (kv>=budget) {
            set_err("Insufficient VRAM for requested KV. Context unchanged.");
            return nullptr;
        }
        snprintf(result,sizeof(result),
            "{\"family_id\":%u,\"primary\":%u,\"context\":%u,\"target_bytes\":%llu,"
            "\"draft_bytes\":%llu,\"kv_floor\":%llu,\"gpu_budget\":%llu,"
            "\"quant_mask\":%llu,\"expert_tensor_bytes\":%llu,\"experts\":%u,\"layers\":%u}",
            desc.model_family,plan.primary_ordinal,ctx,(unsigned long long)desc.target_bytes,
            (unsigned long long)desc.draft_bytes,(unsigned long long)kv,(unsigned long long)budget,
            (unsigned long long)geom.types,(unsigned long long)geom.expert_bytes,desc.n_experts,desc.n_layer);
        return result;
    } catch (...) { set_err("Session inspection failed"); return nullptr; }
}
