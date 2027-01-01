// include/wizza/hypercore_abi.h - Zero-copy in-process C-ABI for Wizza HyperCore shared libraries
// (qwen4_hc_q4lite.{dll,so} for 40L Qwen4, qwen4_hc_flashnext.{dll,so} for 48L Flash Next).
#pragma once

#include <stdint.h>
#include <stddef.h>
#define WIZZA_HC_ABI_VERSION 1

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  if defined(WIZZA_HYPERCORE_DLL_BUILD)
#    define WIZZA_HC_API __declspec(dllexport)
#  else
#    define WIZZA_HC_API
#  endif
#else
#  if defined(WIZZA_HYPERCORE_DLL_BUILD)
#    define WIZZA_HC_API __attribute__((visibility("default")))
#  else
#    define WIZZA_HC_API
#  endif
#endif

typedef struct wizza_hc_info_s {
    int32_t n_layers;
    int32_t hidden_size;
    int32_t vocab_size;
    int32_t n_experts;
    int32_t n_expert_used;
    int32_t max_context;
    int32_t expert_slots;
    int32_t expert_cache_mib;
    int32_t kv_resident;
    int32_t vram_free_mib;
    int32_t pool_workers;
    int32_t has_draft;
    char    kv_mode[16];
} wizza_hc_info_t;

typedef struct wizza_hc_done_s {
    int32_t state;           /* 0 = running, 1 = done, -1 = error */
    int32_t produced;
    int32_t prompt_tokens;
    int32_t prompt_read;
    int32_t reused;
    double  prompt_ms;
    double  decode_ms;
    int64_t draft_accepted;
    int64_t draft_offered;
    int64_t expert_hits;
    int64_t expert_lookups;
    int64_t expert_offloads;
    int64_t chain_accepted;
    int64_t chain_offered;
    int64_t sfx_accepted;
    int64_t sfx_offered;
    int64_t decode_windows;
    char    finish[32];
    char    error[512];
} wizza_hc_done_t;

#ifdef __cplusplus
static_assert(sizeof(wizza_hc_info_t) == 64 && offsetof(wizza_hc_info_t, kv_mode) == 48,
              "HyperCore info layout differs from the Python decoder");
static_assert(sizeof(wizza_hc_done_t) == 664 && offsetof(wizza_hc_done_t, prompt_ms) == 24 &&
              offsetof(wizza_hc_done_t, error) == 152, "HyperCore completion ABI drift");
#endif

WIZZA_HC_API int wizza_hc_abi(void);
WIZZA_HC_API int wizza_hc_uses_llamacpp(void);
WIZZA_HC_API const char* wizza_hc_geometry(void);
WIZZA_HC_API void* wizza_hc_open(int argc, const char* const* argv, const char* const* envp,
                                 const char* log_path, char* err_buf, int err_cap);
WIZZA_HC_API int wizza_hc_get_info(void* handle, wizza_hc_info_t* out_info);
WIZZA_HC_API int wizza_hc_start_request(void* handle, const char* gen_line, char* err_buf, int err_cap);
WIZZA_HC_API int wizza_hc_poll_tokens(void* handle, int32_t* out_tokens, int max_tokens,
                                      wizza_hc_done_t* out_done, int timeout_ms);
WIZZA_HC_API void wizza_hc_cancel(void* handle);
WIZZA_HC_API int wizza_hc_command(void* handle, const char* cmd_line,
                                  char* reply_buf, int reply_cap, int timeout_ms);
WIZZA_HC_API void wizza_hc_close(void* handle);

#ifdef __cplusplus
}
#endif
