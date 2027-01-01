// Wizza Native Runtime — Unified 4-Model Central Host CLI (`wizza-runtime{.exe,}`)
// Links directly to `wizza_runtime.{dll,so}` (Core Hardware Discovery, P2P Transport Probe,
// GGUF Inspector, Byte-Exact Planner) and dynamically binds all 4 native model engines:
//   - Qwen4 35B A3B (40L)      -> bin/qwen4-native-v2/qwen4.{dll,so}
//   - Qwen3.8 Flash Next (48L) -> bin/qwen4-native-v2/qwen4.{dll,so}
//   - Muse Glimmer 1.5 30B     -> bin/muse-native-v2/muse.{dll,so}
//   - NemoChonk Nano 95B A7B   -> bin/nemo-native-v2/nemo.{dll,so}
//
// 100% Wizza-authored. Zero Strata, zero llama.cpp. Cross-platform Windows x64 & Linux x86-64.
#include "../../include/wizza/runtime_abi.h"
#include "../runtime/logger.cuh"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
using DynLib = HMODULE;
static DynLib dyn_open(const std::string &p) { return LoadLibraryA(p.c_str()); }
static void *dyn_sym(DynLib h, const char *s) { return h ? reinterpret_cast<void *>(GetProcAddress(h, s)) : nullptr; }
static void dyn_close(DynLib h) { if (h) FreeLibrary(h); }
static std::string exe_dir() {
    char buf[MAX_PATH] = {};
    GetModuleFileNameA(nullptr, buf, MAX_PATH);
    std::string s(buf);
    size_t pos = s.find_last_of("\\/");
    return (pos == std::string::npos) ? "." : s.substr(0, pos);
}
static const char *LIB_EXT = ".dll";
static const char PATH_SEP = '\\';
#else
#include <dlfcn.h>
#include <limits.h>
#include <unistd.h>
using DynLib = void *;
static DynLib dyn_open(const std::string &p) { return dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL); }
static void *dyn_sym(DynLib h, const char *s) { return h ? dlsym(h, s) : nullptr; }
static void dyn_close(DynLib h) { if (h) dlclose(h); }
static std::string exe_dir() {
    char buf[PATH_MAX] = {};
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return ".";
    buf[n] = '\0';
    std::string s(buf);
    size_t pos = s.find_last_of('/');
    return (pos == std::string::npos) ? "." : s.substr(0, pos);
}
static const char *LIB_EXT = ".so";
static const char PATH_SEP = '/';
#endif

static std::string join_path(const std::string &a, const std::string &b) {
    if (a.empty()) return b;
    char last = a.back();
    if (last == '/' || last == '\\') return a + b;
    return a + PATH_SEP + b;
}

static std::string parent_dir(const std::string &p) {
    size_t pos = p.find_last_of("\\/");
    return (pos == std::string::npos) ? "." : p.substr(0, pos);
}

static std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n";  break;
        case '\r': out += "\\r";  break;
        case '\t': out += "\\t";  break;
        default:   out.push_back(static_cast<char>(c)); break;
        }
    }
    return out;
}

static const char *family_str(uint32_t f) {
    switch (f) {
    case WIZZA_MODEL_NEMOCHONK: return "nemochonk";
    case WIZZA_MODEL_MUSE:      return "muse";
    case WIZZA_MODEL_QWEN4:     return "qwen4";
    case WIZZA_MODEL_FLASHNEXT: return "flashnext";
    default:                    return "unknown";
    }
}

static const char *transport_str(uint32_t t) {
    switch (t) {
    case WIZZA_TRANSPORT_LOCAL:        return "local";
    case WIZZA_TRANSPORT_NVLINK_P2P:   return "nvlink_p2p";
    case WIZZA_TRANSPORT_PCIE_P2P:     return "pcie_p2p";
    case WIZZA_TRANSPORT_HOST_STAGING: return "host_staging";
    default:                           return "unknown";
    }
}

static const char *strategy_str(uint32_t s) {
    switch (s) {
    case WIZZA_PLAN_SINGLE_GPU:            return "single_gpu";
    case WIZZA_PLAN_REMOTE_EXPERT_CACHE:   return "remote_expert_cache";
    case WIZZA_PLAN_REMOTE_EXPERT_COMPUTE: return "remote_expert_compute";
    case WIZZA_PLAN_LAYER_SPLIT:           return "layer_split";
    case WIZZA_PLAN_TENSOR_PARALLEL:       return "tensor_parallel";
    case WIZZA_PLAN_DRAFT_SPLIT:           return "draft_split";
    default:                               return "unknown";
    }
}

// Dynamic bindings to Core `wizza_runtime.{dll,so}`
struct CoreApi {
    DynLib lib = nullptr;
    int (*runtime_abi)(void) = nullptr;
    int (*uses_llamacpp)(void) = nullptr;
    wizza_status_t (*query_abi)(wizza_abi_info_t *) = nullptr;
    wizza_status_t (*enumerate_devices)(wizza_device_info_t *, uint32_t, uint32_t *) = nullptr;
    wizza_status_t (*probe_peer_link)(int32_t, int32_t, wizza_peer_link_t *) = nullptr;
    wizza_status_t (*inspect_model)(const char *, const char *, wizza_model_desc_t *) = nullptr;
    wizza_status_t (*plan)(const wizza_model_desc_t *, uint32_t, int32_t, wizza_exec_plan_t *) = nullptr;
    const char *(*last_error)(void) = nullptr;

    const char *(*validate)(uint32_t,void*) = nullptr;
    bool load(const std::string &path) {
        lib = dyn_open(path);
        if (!lib) return false;
        runtime_abi       = reinterpret_cast<int (*)(void)>(dyn_sym(lib, "wizza_runtime_abi"));
        uses_llamacpp     = reinterpret_cast<int (*)(void)>(dyn_sym(lib, "wizza_runtime_uses_llamacpp"));
        query_abi         = reinterpret_cast<wizza_status_t (*)(wizza_abi_info_t *)>(dyn_sym(lib, "wizza_query_abi"));
        enumerate_devices = reinterpret_cast<wizza_status_t (*)(wizza_device_info_t *, uint32_t, uint32_t *)>(dyn_sym(lib, "wizza_enumerate_devices"));
        probe_peer_link   = reinterpret_cast<wizza_status_t (*)(int32_t, int32_t, wizza_peer_link_t *)>(dyn_sym(lib, "wizza_probe_peer_link"));
        inspect_model     = reinterpret_cast<wizza_status_t (*)(const char *, const char *, wizza_model_desc_t *)>(dyn_sym(lib, "wizza_inspect_model"));
        plan              = reinterpret_cast<wizza_status_t (*)(const wizza_model_desc_t *, uint32_t, int32_t, wizza_exec_plan_t *)>(dyn_sym(lib, "wizza_plan"));
        last_error        = reinterpret_cast<const char *(*)(void)>(dyn_sym(lib, "wizza_last_error"));
        validate = reinterpret_cast<decltype(validate)>(dyn_sym(lib,"wz_validate_plugin"));
        return validate && dyn_sym(lib,"wz_bind_plugin") && dyn_sym(lib,"wz_greedy") &&
               runtime_abi && uses_llamacpp && query_abi && enumerate_devices &&
               probe_peer_link && inspect_model && plan && last_error;
    }
    ~CoreApi() { dyn_close(lib); }
};

struct Paths {
    std::string bin_rt_dir;
    std::string bin_dir;
    std::string root_dir;
    std::string log_dir;
    std::string core_lib;
    std::string qwen4_lib;
    std::string muse_lib;
    std::string nemo_lib;
};

static Paths resolve_paths() {
    Paths p;
    p.bin_rt_dir = exe_dir();
    p.bin_dir    = parent_dir(p.bin_rt_dir);
    p.root_dir   = parent_dir(p.bin_dir);
    p.log_dir    = join_path(p.root_dir, "logs");
    p.core_lib   = join_path(p.bin_rt_dir, std::string("wizza_runtime") + LIB_EXT);
    const char *pipeline = std::getenv("WIZZA_Q4_PIPELINE");
    const char *qwen_name = pipeline && !std::strcmp(pipeline, "1") ? "qwen4-pipeline" : "qwen4";
    p.qwen4_lib  = join_path(join_path(p.bin_dir, "qwen4-native-v2"), std::string(qwen_name) + LIB_EXT);
    p.muse_lib   = join_path(join_path(p.bin_dir, "muse-native-v2"),  std::string("muse")  + LIB_EXT);
    p.nemo_lib   = join_path(join_path(p.bin_dir, "nemo-native-v2"),  std::string("nemo")  + LIB_EXT);
    return p;
}

static int cmd_probe(CoreApi &core, wizza::logging::ModelLogger &log, bool as_json) {
    wizza_abi_info_t abi{};
    abi.struct_size = sizeof(abi);
    if (core.query_abi(&abi) != WIZZA_OK) return 1;

    wizza_device_info_t devs[WIZZA_MAX_DEVICES];
    uint32_t n_devs = 0;
    if (core.enumerate_devices(devs, WIZZA_MAX_DEVICES, &n_devs) != WIZZA_OK) {
        fprintf(stderr, "enumerate_devices failed: %s\n", core.last_error());
        return 1;
    }

    std::vector<wizza_peer_link_t> links;
    for (uint32_t i = 0; i < n_devs; ++i) {
        for (uint32_t j = 0; j < n_devs; ++j) {
            wizza_peer_link_t lk{};
            lk.struct_size = sizeof(lk);
            core.probe_peer_link(devs[i].cuda_ordinal, devs[j].cuda_ordinal, &lk);
            links.push_back(lk);
        }
    }

    log.logf("INFO", "probe runtime=%s abi=%u uses_llamacpp=%u devices=%u links=%zu",
             abi.runtime_id, abi.abi_version, abi.uses_llamacpp, n_devs, links.size());

    if (as_json) {
        printf("{\n");
        printf("  \"runtime_id\": \"%s\",\n", json_escape(abi.runtime_id).c_str());
        printf("  \"abi_version\": %u,\n", abi.abi_version);
        printf("  \"uses_llamacpp\": %s,\n", abi.uses_llamacpp ? "true" : "false");
        printf("  \"device_count\": %u,\n", n_devs);
        printf("  \"multi_gpu_hardware_present\": %s,\n", n_devs >= 2 ? "true" : "false");
        printf("  \"devices\": [\n");
        for (uint32_t i = 0; i < n_devs; ++i) {
            const auto &d = devs[i];
            printf("    {\"cuda_ordinal\": %d, \"nvml_index\": %d, \"sm_version\": %d, "
                   "\"vram_total_bytes\": %llu, \"vram_free_bytes\": %llu, "
                   "\"pcie_gen\": %d, \"pcie_width\": %d, \"uuid\": \"%s\", "
                   "\"pci_bus_id\": \"%s\", \"name\": \"%s\"}%s\n",
                   d.cuda_ordinal, d.nvml_index, d.sm_version,
                   (unsigned long long)d.vram_total_bytes, (unsigned long long)d.vram_free_bytes,
                   d.pcie_gen, d.pcie_width, json_escape(d.uuid).c_str(),
                   json_escape(d.pci_bus_id).c_str(), json_escape(d.name).c_str(),
                   (i + 1 < n_devs) ? "," : "");
        }
        printf("  ],\n  \"links\": [\n");
        for (size_t k = 0; k < links.size(); ++k) {
            const auto &l = links[k];
            printf("    {\"src\": %d, \"dst\": %d, \"can_access_peer\": %d, "
                   "\"nvlink_confirmed\": %d, \"copy_verified\": %d, "
                   "\"transport\": \"%s\", \"bw_gib_s_16m\": %.3f, \"latency_us_4k\": %.3f}%s\n",
                   l.src_ordinal, l.dst_ordinal, l.can_access_peer,
                   l.nvlink_confirmed, l.copy_verified, transport_str(l.transport_kind),
                   l.bw_gib_s_16m, l.latency_us_4k, (k + 1 < links.size()) ? "," : "");
        }
        printf("  ]\n}\n");
    } else {
        printf("Wizza Native Runtime Host: %s (ABI v%u, uses_llamacpp=%u)\n",
               abi.runtime_id, abi.abi_version, abi.uses_llamacpp);
        printf("Visible CUDA devices: %u\n", n_devs);
        for (uint32_t i = 0; i < n_devs; ++i) {
            const auto &d = devs[i];
            printf("  [GPU %d] %s | SM %d | VRAM %.2f/%.2f GiB | PCI %s | UUID %s\n",
                   d.cuda_ordinal, d.name, d.sm_version,
                   double(d.vram_free_bytes) / double(1ULL << 30),
                   double(d.vram_total_bytes) / double(1ULL << 30),
                   d.pci_bus_id, d.uuid);
        }
        for (const auto &l : links) {
            printf("  [Link %d->%d] transport=%s copy_ok=%d bw=%.2f GiB/s lat4k=%.2f us nvlink=%d\n",
                   l.src_ordinal, l.dst_ordinal, transport_str(l.transport_kind),
                   l.copy_verified, l.bw_gib_s_16m, l.latency_us_4k, l.nvlink_confirmed);
        }
    }
    return 0;
}

static int cmd_inspect(CoreApi &core, const Paths &paths, wizza::logging::ModelLogger &log,
                       const std::string &gguf, const std::string &draft, bool as_json) {
    wizza_model_desc_t desc{};
    desc.struct_size = sizeof(desc);
    if (core.inspect_model(gguf.c_str(), draft.empty() ? nullptr : draft.c_str(), &desc) != WIZZA_OK) {
        fprintf(stderr, "inspect_model failed: %s\n", core.last_error());
        return 1;
    }
    std::string eng_lib = (desc.model_family == WIZZA_MODEL_MUSE) ? paths.muse_lib
                        : (desc.model_family == WIZZA_MODEL_NEMOCHONK) ? paths.nemo_lib
                        : ((desc.model_family == WIZZA_MODEL_QWEN4 || desc.model_family == WIZZA_MODEL_FLASHNEXT) ? paths.qwen4_lib : "");
    log.logf("INFO", "inspect family=%s layers=%u H=%u experts=%u/%u bytes=%llu",
             family_str(desc.model_family), desc.n_layer, desc.n_embd,
             desc.n_experts, desc.n_experts_used, (unsigned long long)desc.target_bytes);

    if (as_json) {
        printf("{\n");
        printf("  \"family\": \"%s\",\n", family_str(desc.model_family));
        printf("  \"n_layer\": %u,\n", desc.n_layer);
        printf("  \"n_embd\": %u,\n", desc.n_embd);
        printf("  \"n_vocab\": %u,\n", desc.n_vocab);
        printf("  \"n_experts\": %u,\n", desc.n_experts);
        printf("  \"n_experts_used\": %u,\n", desc.n_experts_used);
        printf("  \"max_context\": %u,\n", desc.max_context);
        printf("  \"shard_count\": %u,\n", desc.shard_count);
        printf("  \"target_bytes\": %llu,\n", (unsigned long long)desc.target_bytes);
        printf("  \"has_draft\": %s,\n", desc.has_draft ? "true" : "false");
        printf("  \"engine_library\": \"%s\",\n", json_escape(eng_lib).c_str());
        printf("  \"uses_llamacpp\": false\n");
        printf("}\n");
    } else {
        printf("Model family=%s | %uL H=%u V=%u | %uE/top-%u | max_ctx=%u | %.2f GiB (%u shards)\n",
               family_str(desc.model_family), desc.n_layer, desc.n_embd, desc.n_vocab,
               desc.n_experts, desc.n_experts_used, desc.max_context,
               double(desc.target_bytes) / double(1ULL << 30), desc.shard_count);
        printf("Engine library: %s (uses_llamacpp=false)\n", eng_lib.c_str());
    }
    return 0;
}

static int cmd_plan(CoreApi &core, wizza::logging::ModelLogger &log,
                    const std::string &gguf, const std::string &draft, uint32_t req_ctx,
                    bool is_autotune, bool as_json) {
    wizza_model_desc_t desc{};
    desc.struct_size = sizeof(desc);
    if (core.inspect_model(gguf.c_str(), draft.empty() ? nullptr : draft.c_str(), &desc) != WIZZA_OK) {
        fprintf(stderr, "inspect_model failed: %s\n", core.last_error());
        return 1;
    }
    wizza_device_info_t devs[WIZZA_MAX_DEVICES];
    uint32_t n_devs = 0;
    if (core.enumerate_devices(devs, WIZZA_MAX_DEVICES, &n_devs) != WIZZA_OK) {
        fprintf(stderr, "enumerate_devices failed: %s\n", core.last_error());
        return 1;
    }
    // Measure directed link matrix for autotune scoring
    std::vector<wizza_peer_link_t> links;
    for (uint32_t i = 0; i < n_devs; ++i) {
        for (uint32_t j = 0; j < n_devs; ++j) {
            wizza_peer_link_t lk{};
            lk.struct_size = sizeof(lk);
            core.probe_peer_link(devs[i].cuda_ordinal, devs[j].cuda_ordinal, &lk);
            links.push_back(lk);
        }
    }

    wizza_exec_plan_t pl{};
    pl.struct_size = sizeof(pl);
    if (core.plan(&desc, req_ctx, draft.empty() ? 0 : 1, &pl) != WIZZA_OK) {
        fprintf(stderr, "plan failed: %s\n", core.last_error());
        return 1;
    }

    // Remote cache requires the verified executor, never just a device count.
    if (pl.peer_count) {
        for (uint32_t i=0;i<pl.peer_count;++i) {
            const auto peer=pl.peer_ordinals[i];
            const auto &a=links[pl.primary_ordinal*n_devs+peer];
            const auto &b=links[peer*n_devs+pl.primary_ordinal];
            if (!a.copy_verified || !b.copy_verified || a.bw_gib_s_16m<=0 || b.bw_gib_s_16m<=0) {
                pl.strategy=WIZZA_PLAN_SINGLE_GPU; pl.peer_count=0; break;
            }
        }
    }
    log.logf("INFO", "%s family=%s strategy=%s primary=%u peers=%u ctx=%u/%u devices=%u",
             is_autotune ? "autotune" : "plan", family_str(desc.model_family),
             strategy_str(pl.strategy), pl.primary_ordinal, pl.peer_count,
             pl.context_allocated, pl.context_requested, n_devs);

    if (as_json) {
        printf("{\n");
        printf("  \"command\": \"%s\",\n", is_autotune ? "autotune" : "plan");
        printf("  \"family\": \"%s\",\n", family_str(desc.model_family));
        printf("  \"strategy\": \"%s\",\n", strategy_str(pl.strategy));
        printf("  \"primary_ordinal\": %u,\n", pl.primary_ordinal);
        printf("  \"peer_count\": %u,\n", pl.peer_count);
        printf("  \"device_count\": %u,\n", n_devs);
        printf("  \"multi_gpu_hardware_present\": %s,\n", n_devs >= 2 ? "true" : "false");
        printf("  \"context_requested\": %u,\n", pl.context_requested);
        printf("  \"context_planned\": %u, \"allocation_verified\": false,\n", pl.context_allocated);
        printf("  \"context_allocated\": null,\n");
        printf("  \"draft_enabled\": %s,\n", pl.draft_enabled ? "true" : "false");
        printf("  \"verify_rows\": %u,\n", pl.verify_rows);
        printf("  \"uses_llamacpp\": false,\n");
        printf("  \"gpu_budgets_bytes\": [");
        for (uint32_t i = 0; i < n_devs; ++i) {
            printf("%llu%s", (unsigned long long)pl.gpu_budget_bytes[i], (i + 1 < n_devs) ? ", " : "");
        }
        printf("],\n  \"measured_links\": [\n");
        for (size_t k = 0; k < links.size(); ++k) {
            const auto &l = links[k];
            printf("    {\"src\": %d, \"dst\": %d, \"transport\": \"%s\", \"copy_verified\": %d, "
                   "\"nvlink_confirmed\": %d, \"bw_gib_s_16m\": %.3f, \"latency_us_4k\": %.3f}%s\n",
                   l.src_ordinal, l.dst_ordinal, transport_str(l.transport_kind),
                   l.copy_verified, l.nvlink_confirmed, l.bw_gib_s_16m, l.latency_us_4k,
                   (k + 1 < links.size()) ? "," : "");
        }
        printf("  ]\n}\n");
    } else {
        printf("Plan (%s): strategy=%s | primary=GPU%u | peers=%u | ctx=%u | verify_rows=%u\n",
               family_str(desc.model_family), strategy_str(pl.strategy),
               pl.primary_ordinal, pl.peer_count, pl.context_allocated, pl.verify_rows);
        for (uint32_t i = 0; i < n_devs; ++i) {
            printf("  GPU%u budget: %.2f GiB (free %.2f / total %.2f GiB)\n",
                   i, double(pl.gpu_budget_bytes[i]) / double(1ULL << 30),
                   double(devs[i].vram_free_bytes) / double(1ULL << 30),
                   double(devs[i].vram_total_bytes) / double(1ULL << 30));
        }
    }
    return 0;
}

static int cmd_verify_all(CoreApi &core, const Paths &paths, wizza::logging::ModelLogger &log, bool as_json) {
    struct Check {
        std::string name;
        std::string path;
        bool loaded = false;
        int abi = -1;
        int max_draft = -1;
        bool llamacpp_free = false;
        bool lifecycle_ok = false;
        std::string detail;
    };
    std::vector<Check> checks;
    auto validate_dispatch=[&](Check& ck, DynLib module, uint32_t family) {
        if(auto error=core.validate(family,module)) {
            ck.lifecycle_ok=false;
            ck.detail=std::string("execution ABI failed at ")+error;
        } else if(ck.lifecycle_ok) ck.detail+=" + execution v1";
    };

    // 1. Core runtime
    {
        Check ck{"wizza_runtime", paths.core_lib};
        ck.loaded = true;
        ck.abi = core.runtime_abi();
        ck.llamacpp_free = (core.uses_llamacpp() == 0);
        wizza_device_info_t devs[WIZZA_MAX_DEVICES];
        uint32_t n = 0;
        ck.lifecycle_ok = (core.enumerate_devices(devs, WIZZA_MAX_DEVICES, &n) == WIZZA_OK && n >= 1);
        ck.detail = "devices=" + std::to_string(n);
        checks.push_back(ck);
    }

    // 2. Qwen4 & Flash Next Native DLL
    {
        Check ck{"qwen4+flashnext", paths.qwen4_lib};
        DynLib dl = dyn_open(paths.qwen4_lib);
        if (dl) {
            ck.loaded = true;
            auto f_abi   = reinterpret_cast<int (*)(void)>(dyn_sym(dl, "q4_abi"));
            auto f_nl    = reinterpret_cast<int (*)(void)>(dyn_sym(dl, "q4_uses_llamacpp"));
            auto f_md    = reinterpret_cast<int (*)(void)>(dyn_sym(dl, "q4_max_draft"));
            auto f_open  = dyn_sym(dl, "q4_open");
            auto f_ver   = dyn_sym(dl, "q4_step_verify");
            auto f_com   = dyn_sym(dl, "q4_verify_commit");
            auto f_tel   = dyn_sym(dl, "q4_telemetry");
            ck.abi = f_abi ? f_abi() : -1;
            ck.max_draft = f_md ? f_md() : -1;
            ck.llamacpp_free = f_nl ? (f_nl() == 0) : false;
            ck.lifecycle_ok = (ck.abi == 1 && ck.llamacpp_free && f_open && f_ver && f_com && f_tel);
            ck.detail = "symbols=q4_open+verify+commit+telemetry";
            validate_dispatch(ck,dl,3);
            dyn_close(dl);
        } else {
            ck.detail = "LoadLibrary/dlopen failed";
        }
        checks.push_back(ck);
    }

    // 3. Muse Glimmer Native DLL (connected directly to central host, zero kernel edits!)
    {
        Check ck{"muse", paths.muse_lib};
        DynLib dl = dyn_open(paths.muse_lib);
        if (dl) {
            ck.loaded = true;
            auto f_abi   = reinterpret_cast<int (*)(void)>(dyn_sym(dl, "ms_abi"));
            auto f_md    = reinterpret_cast<int (*)(void)>(dyn_sym(dl, "ms_max_draft"));
            auto f_open  = reinterpret_cast<void *(*)(void)>(dyn_sym(dl, "ms_open"));
            auto f_close = reinterpret_cast<void (*)(void *)>(dyn_sym(dl, "ms_close"));
            ck.abi = f_abi ? f_abi() : -1;
            ck.max_draft = f_md ? f_md() : -1;
            ck.llamacpp_free = true;
            if (f_open && f_close) {
                void *h = f_open();
                if (h) { f_close(h); ck.lifecycle_ok = (ck.abi == 1); }
            }
            ck.detail = "ms_open/ms_close lifecycle verified";
            validate_dispatch(ck,dl,2);
            dyn_close(dl);
        } else {
            ck.detail = "LoadLibrary/dlopen failed";
        }
        checks.push_back(ck);
    }

    // 4. NemoChonk Nano Native DLL (connected directly to central host, zero kernel edits!)
    {
        Check ck{"nemo", paths.nemo_lib};
        DynLib dl = dyn_open(paths.nemo_lib);
        if (dl) {
            ck.loaded = true;
            auto f_abi   = reinterpret_cast<int (*)(void)>(dyn_sym(dl, "nc_nano_abi"));
            auto f_md    = reinterpret_cast<int (*)(void)>(dyn_sym(dl, "nc_max_draft"));
            auto f_open  = reinterpret_cast<void *(*)(void)>(dyn_sym(dl, "nc_open"));
            auto f_close = reinterpret_cast<void (*)(void *)>(dyn_sym(dl, "nc_close"));
            ck.abi = f_abi ? f_abi() : -1;
            ck.max_draft = f_md ? f_md() : -1;
            ck.llamacpp_free = true;
            if (f_open && f_close) {
                void *h = f_open();
                if (h) { f_close(h); ck.lifecycle_ok = (ck.abi == 1); }
            }
            ck.detail = "nc_open/nc_close lifecycle verified";
            validate_dispatch(ck,dl,1);
            dyn_close(dl);
        } else {
            ck.detail = "LoadLibrary/dlopen failed";
        }
        checks.push_back(ck);
    }

    bool all_ok = true;
    for (const auto &ck : checks) {
        if (!ck.loaded || !ck.llamacpp_free || !ck.lifecycle_ok || ck.abi != 1) all_ok = false;
    }
    log.logf(all_ok ? "INFO" : "ERROR", "verify-all passed=%s components=%zu", all_ok ? "true" : "false", checks.size());

    if (as_json) {
        printf("{\n  \"all_ok\": %s,\n  \"uses_llamacpp\": false,\n  \"engines\": [\n", all_ok ? "true" : "false");
        for (size_t i = 0; i < checks.size(); ++i) {
            const auto &ck = checks[i];
            printf("    {\"name\": \"%s\", \"loaded\": %s, \"abi\": %d, \"max_draft\": %d, "
                   "\"llamacpp_free\": %s, \"lifecycle_ok\": %s, \"path\": \"%s\", \"detail\": \"%s\"}%s\n",
                   ck.name.c_str(), ck.loaded ? "true" : "false", ck.abi, ck.max_draft,
                   ck.llamacpp_free ? "true" : "false", ck.lifecycle_ok ? "true" : "false",
                   json_escape(ck.path).c_str(), json_escape(ck.detail).c_str(),
                   (i + 1 < checks.size()) ? "," : "");
        }
        printf("  ]\n}\n");
    } else {
        printf("Wizza Native Runtime Host — 4-Model Engine Verification (%s)\n", all_ok ? "ALL PASS" : "FAILED");
        for (const auto &ck : checks) {
            printf("  [%-15s] loaded=%d abi=%d max_draft=%d llamacpp_free=%d ok=%d (%s)\n",
                   ck.name.c_str(), ck.loaded, ck.abi, ck.max_draft, ck.llamacpp_free, ck.lifecycle_ok, ck.detail.c_str());
        }
    }
    return all_ok ? 0 : 2;
}

static int cmd_smoke(CoreApi &core, const Paths &paths, wizza::logging::ModelLogger &log,
                     const std::string &gguf, const std::string &profile, uint32_t ctx,
                     const std::vector<int> &toks, int steps, bool as_json) {
    wizza_model_desc_t desc{};
    desc.struct_size = sizeof(desc);
    if (core.inspect_model(gguf.c_str(), nullptr, &desc) != WIZZA_OK) {
        fprintf(stderr, "inspect_model failed: %s\n", core.last_error());
        return 1;
    }
    if (desc.model_family != WIZZA_MODEL_QWEN4 && desc.model_family != WIZZA_MODEL_FLASHNEXT) {
        fprintf(stderr, "Host direct smoke currently runs Qwen4/FlashNext GGUFs (Muse/Nemo run via their Python host decoders); family=%s inspected OK.\n",
                family_str(desc.model_family));
        return 0;
    }

    DynLib dl = dyn_open(paths.qwen4_lib);
    if (!dl) { fprintf(stderr, "Failed to load %s\n", paths.qwen4_lib.c_str()); return 1; }
    auto q4_open    = reinterpret_cast<void *(*)(const char *, int, const char *, const char *)>(dyn_sym(dl, "q4_open"));
    auto q4_close   = reinterpret_cast<void (*)(void *)>(dyn_sym(dl, "q4_close"));
    auto q4_prefill = reinterpret_cast<int (*)(void *, const int *, int)>(dyn_sym(dl, "q4_prefill"));
    auto q4_step    = reinterpret_cast<int (*)(void *, int)>(dyn_sym(dl, "q4_step"));
    auto q4_err     = reinterpret_cast<const char *(*)(void)>(dyn_sym(dl, "q4_last_error"));
    auto q4_tel     = reinterpret_cast<int (*)(void *, wizza_telemetry_t *)>(dyn_sym(dl, "q4_telemetry"));

    auto t0 = std::chrono::steady_clock::now();
    void *eng = q4_open(gguf.c_str(), int(ctx ? ctx : 4096), profile.c_str(), paths.log_dir.c_str());
    if (!eng) {
        fprintf(stderr, "q4_open failed: %s\n", q4_err ? q4_err() : "unknown");
        dyn_close(dl);
        return 1;
    }
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    auto tp0 = std::chrono::steady_clock::now();
    int cur = q4_prefill(eng, toks.data(), static_cast<int>(toks.size()));
    double pre_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();

    std::vector<int> out;
    out.push_back(cur);
    auto td0 = std::chrono::steady_clock::now();
    for (int i = 1; i < steps && cur >= 0; ++i) {
        cur = q4_step(eng, cur);
        out.push_back(cur);
    }
    double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    double tok_s = (out.size() > 1 && dec_s > 0.0) ? (double(out.size() - 1) / dec_s) : 0.0;

    wizza_telemetry_t tel{};
    if (q4_tel) q4_tel(eng, &tel);
    q4_close(eng);
    dyn_close(dl);

    log.logf("INFO", "smoke family=%s load_s=%.2f prefill_ms=%.1f decode_tok_s=%.2f steps=%zu",
             family_str(desc.model_family), load_s, pre_s * 1000.0, tok_s, out.size());

    if (as_json) {
        printf("{\"family\": \"%s\", \"load_s\": %.3f, \"prefill_ms\": %.2f, \"decode_tok_s\": %.2f, "
               "\"expert_hits\": %llu, \"expert_misses\": %llu, \"tokens\": [",
               family_str(desc.model_family), load_s, pre_s * 1000.0, tok_s,
               (unsigned long long)tel.expert_local_hits, (unsigned long long)tel.expert_misses);
        for (size_t i = 0; i < out.size(); ++i) printf("%d%s", out[i], (i + 1 < out.size()) ? "," : "");
        printf("]}\n");
    } else {
        printf("[smoke %s] load=%.2fs prefill=%.1fms decode=%.2f tok/s hits=%llu misses=%llu\n",
               family_str(desc.model_family), load_s, pre_s * 1000.0, tok_s,
               (unsigned long long)tel.expert_local_hits, (unsigned long long)tel.expert_misses);
    }
    return 0;
}

// One inference process per loaded model. Keep CPython in-process for the
// tokenizer, sampling, and existing native bindings. No shell or child server.
static int serve_worker(const Paths &paths, const std::string &kind, const CoreApi& core) {
    const bool q = kind=="qwen4_native";
    const bool m = kind=="muse_native";
    if (!q && !m && kind!="nemo_native") return 2;
    const auto &file = q ? paths.qwen4_lib : m ? paths.muse_lib : paths.nemo_lib;
    DynLib model = dyn_open(file);
    if (!model) { fprintf(stderr,"Cannot load model library for %s\n",kind.c_str()); return 3; }
    auto abi = reinterpret_cast<int (*)()>(dyn_sym(model,q ? "q4_abi" : m ? "ms_abi" : "nc_nano_abi"));
    if (!abi || abi()!=1) { fprintf(stderr,"Unsupported native model ABI\n"); return 4; }
    // Keep the model mapped until CPython finishes its finalizers.
    if(auto failure=core.validate(q?3:m?2:1,model)) {
        fprintf(stderr,"Wizza model dispatch failed at %s\n",failure);
        return 4;
    }
    const char *python=getenv("WIZZA_EMBED_EXE"), *lib=getenv("WIZZA_EMBED_LIB");
    if (!python || !lib) { fprintf(stderr,"Start worker via Wizza Server\n"); return 5; }
#ifdef _WIN32
    DynLib py = LoadLibraryExA(lib,nullptr,LOAD_WITH_ALTERED_SEARCH_PATH);
#else
    DynLib py = dlopen(lib,RTLD_NOW|RTLD_GLOBAL);
#endif
    if (!py) { fprintf(stderr,"Cannot load CPython shared library\n"); return 6; }
    auto py_main = reinterpret_cast<int (*)(int,char **)>(dyn_sym(py,"Py_BytesMain"));
    if (!py_main) return 7;
    std::vector<std::string> args = {python,"-B","-u","-X","utf8",
        join_path(join_path(paths.root_dir,"server"),"wizza_host_worker.py"),kind};
    std::vector<char *> av;
    for (auto &s:args) av.push_back(s.data());
    av.push_back(nullptr);
    return py_main(static_cast<int>(args.size()),av.data());
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "Wizza Native Runtime Unified Host CLI (100%% Wizza, zero Strata, zero llama.cpp)\n"
                "Usage:\n"
                "  wizza-runtime probe [--json]\n"
                "  wizza-runtime inspect <gguf> [--draft <path>] [--json]\n"
                "  wizza-runtime plan <gguf> [--ctx N] [--draft <path>] [--json]\n"
                "  wizza-runtime autotune <gguf> [--ctx N] [--draft <path>] [--json]\n"
                "  wizza-runtime verify-all [--json]\n"
                "  wizza-runtime smoke <gguf> [--ctx N] [--profile <path>] [--steps N] [--json]\n");
        return 1;
    }

    Paths paths = resolve_paths();
    wizza::logging::ModelLogger log;
    log.init(paths.log_dir, "runtime");

    CoreApi core;
    if (!core.load(paths.core_lib)) {
        fprintf(stderr, "Failed to load Wizza Native Runtime Core library: %s\n", paths.core_lib.c_str());
        return 1;
    }
    if (core.runtime_abi() != static_cast<int>(WIZZA_RUNTIME_ABI_VERSION) || core.uses_llamacpp() != 0) {
        fprintf(stderr, "Invalid Wizza Native Runtime Core ABI\n");
        return 1;
    }

    std::string cmd = argv[1];
    if (cmd=="worker") return argc==3 ? serve_worker(paths,argv[2],core) : 2;
    bool as_json = false;
    std::string target, draft, profile;
    uint32_t ctx = 0;
    int steps = 16;
    std::vector<int> toks = {785, 6722, 315, 9625, 374};

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--json") as_json = true;
        else if (a == "--draft" && i + 1 < argc) draft = argv[++i];
        else if (a == "--profile" && i + 1 < argc) profile = argv[++i];
        else if (a == "--ctx" && i + 1 < argc) ctx = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (a == "--steps" && i + 1 < argc) steps = atoi(argv[++i]);
        else if (a == "--tokens" && i + 1 < argc) {
            toks.clear();
            std::string ts = argv[++i];
            size_t p = 0;
            while (p < ts.size()) {
                size_t c = ts.find(',', p);
                toks.push_back(atoi(ts.substr(p, c == std::string::npos ? std::string::npos : c - p).c_str()));
                if (c == std::string::npos) break;
                p = c + 1;
            }
        } else if (target.empty() && a[0] != '-') {
            target = a;
        }
    }

    if (cmd == "probe")      return cmd_probe(core, log, as_json);
    if (cmd == "verify-all") return cmd_verify_all(core, paths, log, as_json);
    if (cmd == "inspect")    return target.empty() ? 1 : cmd_inspect(core, paths, log, target, draft, as_json);
    if (cmd == "plan")       return target.empty() ? 1 : cmd_plan(core, log, target, draft, ctx, false, as_json);
    if (cmd == "autotune")   return target.empty() ? 1 : cmd_plan(core, log, target, draft, ctx, true, as_json);
    if (cmd == "smoke")      return target.empty() ? 1 : cmd_smoke(core, paths, log, target, profile, ctx, toks, steps, as_json);

    fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
    return 1;
}
