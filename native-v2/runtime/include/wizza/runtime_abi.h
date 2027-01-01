/*
 * Wizza Native Runtime — Unified C ABI v1 (Windows x64 & Linux x86-64)
 * Model plugins use the companion execution.h interface.
 *
 * Lifecycle:
 *   query_abi -> enumerate_devices -> probe_peer_link -> inspect_model -> plan -> create
 *   -> create_session -> prefill -> propose? -> verify_or_decode -> commit
 *   -> snapshot / restore / cancel -> destroy_session -> destroy
 *
 * Rules:
 *   - Set struct_size before calling query, inspect or plan. Check abi_version on query.
 *   - No C++ exceptions may cross this C ABI; all functions return wizza_status_t.
 *   - Explicit ownership, alignment, device ordinal, and stream semantics on every handle.
 */
#ifndef WIZZA_RUNTIME_ABI_H
#define WIZZA_RUNTIME_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WIZZA_RUNTIME_ABI_VERSION 1u
#define WIZZA_MAX_DEVICES 16
#define WIZZA_MAX_DRAFT_TOKENS 16

typedef enum wizza_status_t {
    WIZZA_OK                      = 0,
    WIZZA_ERR_INVALID_ARG         = -1,
    WIZZA_ERR_INVALID_MODEL       = -2,
    WIZZA_ERR_UNSUPPORTED_CAP     = -3,
    WIZZA_ERR_OUT_OF_MEMORY       = -4,
    WIZZA_ERR_PEER_LOST           = -5,
    WIZZA_ERR_CANCELLED           = -6,
    WIZZA_ERR_ABI_MISMATCH        = -7,
    WIZZA_ERR_NO_LLAMACPP_ALLOWED = -8,
    WIZZA_ERR_INTERNAL            = -99
} wizza_status_t;

typedef enum wizza_model_family_t {
    WIZZA_MODEL_UNKNOWN   = 0,
    WIZZA_MODEL_NEMOCHONK = 1,
    WIZZA_MODEL_MUSE      = 2,
    WIZZA_MODEL_QWEN4     = 3,
    WIZZA_MODEL_FLASHNEXT = 4
} wizza_model_family_t;

typedef enum wizza_transport_kind_t {
    WIZZA_TRANSPORT_UNKNOWN      = 0,
    WIZZA_TRANSPORT_LOCAL        = 1,
    WIZZA_TRANSPORT_NVLINK_P2P   = 2,
    WIZZA_TRANSPORT_PCIE_P2P     = 3,
    WIZZA_TRANSPORT_HOST_STAGING = 4
} wizza_transport_kind_t;

typedef enum wizza_plan_strategy_t {
    WIZZA_PLAN_SINGLE_GPU           = 1,
    WIZZA_PLAN_REMOTE_EXPERT_CACHE  = 2,
    WIZZA_PLAN_REMOTE_EXPERT_COMPUTE = 3,
    WIZZA_PLAN_LAYER_SPLIT          = 4,
    WIZZA_PLAN_TENSOR_PARALLEL      = 5,
    WIZZA_PLAN_DRAFT_SPLIT          = 6
} wizza_plan_strategy_t;

/* Opaque handles (runtime owns allocations and releases after final stream event) */
typedef struct wizza_engine_s   *wizza_engine_t;
typedef struct wizza_session_s  *wizza_session_t;
typedef struct wizza_snapshot_s *wizza_snapshot_t;

typedef struct wizza_abi_info_t {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t model_family;       /* wizza_model_family_t */
    uint32_t max_draft_tokens;
    uint32_t max_verify_rows;
    uint32_t max_batch_tokens;
    uint32_t supports_prefix_snapshot;
    uint32_t supports_cpu_mixed_iq;
    uint32_t supports_multi_gpu_cache;
    uint32_t uses_llamacpp;      /* MUST be 0 for Wizza Native Runtime */
    char     runtime_id[64];
} wizza_abi_info_t;
#ifdef __cplusplus
static_assert(sizeof(wizza_abi_info_t) == 104 && offsetof(wizza_abi_info_t, runtime_id) == 40,
              "Runtime query layout changed");
#endif

typedef struct wizza_device_info_t {
    uint32_t struct_size;
    int32_t  cuda_ordinal;       /* CUDA-visible ordinal (NOT physical NVML row!) */
    int32_t  nvml_index;         /* -1 if unmapped */
    int32_t  sm_version;         /* e.g. 89 for RTX 4070 SUPER */
    int32_t  numa_node;          /* -1 if unknown */
    uint64_t vram_total_bytes;
    uint64_t vram_free_bytes;
    int32_t  pcie_gen;
    int32_t  pcie_width;
    int32_t  display_attached;   /* -1 unknown, 0 headless, 1 display */
    char     uuid[64];
    char     pci_bus_id[32];
    char     name[128];
} wizza_device_info_t;

typedef struct wizza_peer_link_t {
    uint32_t struct_size;
    int32_t  src_ordinal;
    int32_t  dst_ordinal;
    int32_t  can_access_peer;    /* -1 unknown, 0 no, 1 yes */
    int32_t  nvlink_confirmed;   /* -1 unknown, 0 no, 1 verified bidirectional NVLink */
    int32_t  copy_verified;      /* 0 not verified / failed, 1 checksum-verified copy */
    uint32_t transport_kind;     /* wizza_transport_kind_t */
    double   bw_gib_s_16m;       /* -1.0 if unmeasured */
    double   latency_us_4k;      /* -1.0 if unmeasured */
} wizza_peer_link_t;

typedef struct wizza_model_desc_t {
    uint32_t struct_size;
    uint32_t model_family;       /* wizza_model_family_t */
    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_vocab;
    uint32_t n_experts;
    uint32_t n_experts_used;
    uint32_t max_context;
    uint32_t shard_count;
    uint32_t has_draft;
    uint64_t target_bytes;
    uint64_t draft_bytes;
    char     target_sha16[20];
    char     draft_sha16[20];
    char     tokenizer_sha16[20];
} wizza_model_desc_t;

typedef struct wizza_exec_plan_t {
    uint32_t struct_size;
    uint32_t plan_version;
    uint32_t strategy;           /* wizza_plan_strategy_t */
    uint32_t primary_ordinal;
    uint32_t peer_count;
    uint32_t peer_ordinals[WIZZA_MAX_DEVICES];
    uint32_t context_requested;
    uint32_t context_allocated;
    uint32_t draft_enabled;
    uint32_t verify_rows;
    uint32_t prefill_chunk;
    uint32_t cpu_mixed_iq_enabled;
    uint64_t gpu_budget_bytes[WIZZA_MAX_DEVICES];
    uint64_t host_pin_budget_bytes;
    char     fallback_reason[256];
} wizza_exec_plan_t;

typedef struct wizza_sampling_params_t {
    uint32_t struct_size;
    float    temperature;
    float    top_p;
    int32_t  top_k;
    float    min_p;
    float    repeat_penalty;
    float    frequency_penalty;
    float    presence_penalty;
    int32_t  repeat_last_n;
    int64_t  seed;               /* < 0 for non-deterministic */
} wizza_sampling_params_t;

typedef struct wizza_telemetry_t {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t context_requested;
    uint32_t context_allocated;
    uint32_t context_used;
    uint32_t prefix_reused_tokens;
    uint32_t verify_rows_active;
    uint32_t draft_window_active;
    uint64_t draft_accepted;
    uint64_t draft_offered;
    uint64_t expert_local_hits;
    uint64_t expert_peer_hits;
    uint64_t expert_misses;
    uint64_t expert_cpu_offloads;
    uint64_t peer_bytes_transferred;
    uint64_t staged_host_bytes;
    double   ttft_ms;
    double   decode_tok_s;
} wizza_telemetry_t;

/* C ABI Dispatch Table (v1) */
typedef struct wizza_runtime_vtable_t {
    uint32_t struct_size;
    uint32_t abi_version;

    wizza_status_t (*query_abi)(wizza_abi_info_t *out_info);
    wizza_status_t (*enumerate_devices)(wizza_device_info_t *out_devs, uint32_t max_devs, uint32_t *out_count);
    wizza_status_t (*probe_peer_link)(int32_t src_ord, int32_t dst_ord, wizza_peer_link_t *out_link);
    wizza_status_t (*inspect_model)(const char *target_path, const char *draft_path, wizza_model_desc_t *out_desc);
    wizza_status_t (*plan)(const wizza_model_desc_t *desc, uint32_t req_context, int32_t allow_draft, wizza_exec_plan_t *out_plan);

    wizza_status_t (*create)(const char *target_path, const char *draft_path, const wizza_exec_plan_t *plan, wizza_engine_t *out_engine);
    wizza_status_t (*create_session)(wizza_engine_t engine, wizza_session_t *out_session);
    wizza_status_t (*prefill)(wizza_session_t session, const int32_t *tokens, uint32_t count, int32_t *out_first_greedy);
    wizza_status_t (*propose)(wizza_session_t session, int32_t anchor, uint32_t max_draft, int32_t *out_draft, uint32_t *out_count);
    wizza_status_t (*verify_or_decode)(wizza_session_t session, const int32_t *tokens, uint32_t count, int32_t verify, int32_t *out_best);
    wizza_status_t (*commit)(wizza_session_t session, uint32_t accepted_count);
    wizza_status_t (*snapshot)(wizza_session_t session, wizza_snapshot_t *out_snap);
    wizza_status_t (*restore)(wizza_session_t session, wizza_snapshot_t snap);
    wizza_status_t (*destroy_snapshot)(wizza_snapshot_t snap);
    wizza_status_t (*cancel)(wizza_session_t session);
    wizza_status_t (*destroy_session)(wizza_session_t session);
    void           (*destroy)(wizza_engine_t engine);

    wizza_status_t (*get_telemetry)(wizza_engine_t engine, wizza_telemetry_t *out_tel);
    const char    *(*last_error)(void);
} wizza_runtime_vtable_t;

#ifdef __cplusplus
}
#endif

#endif /* WIZZA_RUNTIME_ABI_H */
