#pragma once
#include <stdint.h>
#define WZ_DISPATCH_VERSION 1u
#if defined(_WIN32) && defined(WZ_BUILD)
#define WZ_API __declspec(dllexport)
#elif !defined(_WIN32)
#define WZ_API __attribute__((visibility("default")))
#else
#define WZ_API
#endif
#ifdef __cplusplus
extern "C" {
#endif
// ABI 1. The owner keeps both the plugin and model alive until detach.
// Only wz_cancel may run outside the owner thread, and only until detach.
typedef struct wz_execution wz_execution;
enum wz_family { WZ_NEMO=1, WZ_MUSE=2, WZ_QWEN4=3, WZ_FLASH_NEXT=4 };
enum wz_stage { WZ_PREFILL, WZ_DRAFT, WZ_VERIFY, WZ_COMMIT, WZ_DECODE, WZ_STAGE_COUNT };
enum wz_error { WZ_INVALID=-1201, WZ_STATE=-1202, WZ_OWNER=-1203, WZ_RESULT=-1204 };
typedef struct wz_dispatch {
    uint32_t version, size;
    int (*prefill)(void*,const int*,int);
    int (*step)(void*,int);
    int (*verify)(void*,const int*,int,int*);
    int (*lookup)(void*,const int*,int,int*);
    int (*commit)(void*,int);
    int (*draft)(void*,int,int,int*);
    int (*adaptive)(void*,int,int,int*,float);
    int (*run)(void*,int,int);
    int (*nemo_batch)(void*,int*,int,int,int*,float*);
    int (*muse_batch)(void*,const int*,int,int,int*,float*);
    int (*nemo_propose)(void*,int,int*,int);
    int (*nemo_predict)(void*,int,int*,int);
    int (*muse_propose)(void*,int,int,int*,float*);
} wz_dispatch;
typedef struct wz_stage_measure { uint64_t calls, rows, ns, max_ns; } wz_stage_measure;
typedef struct wz_report {
    uint64_t sequence, committed, discarded, abandoned, violations, failures;
    wz_stage_measure stages[WZ_STAGE_COUNT];
} wz_report;

#ifdef __cplusplus
static_assert(sizeof(wz_dispatch) == 112 && sizeof(wz_report) == 208,
              "Unexpected x64 Wizza execution ABI layout");
#endif
// A plugin module is an existing HMODULE or dlopen handle owned by the caller.
// Validation returns null for a compatible plugin or a static diagnostic string.
WZ_API const char* wz_validate_plugin(uint32_t family,void* module);
WZ_API wz_execution* wz_bind_plugin(uint32_t family,void* module,void* model);
WZ_API wz_execution* wz_attach(uint32_t family,void* model,const wz_dispatch*);
WZ_API int wz_begin(wz_execution*);
WZ_API int wz_end(wz_execution*,wz_report*,uint32_t size);
WZ_API int wz_detach(wz_execution*);
WZ_API int wz_prefill(wz_execution*,const int*,int);
WZ_API int wz_step(wz_execution*,int);
WZ_API int wz_verify(wz_execution*,const int*,int,int*);
WZ_API int wz_lookup(wz_execution*,const int*,int,int*);
WZ_API int wz_commit(wz_execution*,int);
WZ_API int wz_draft(wz_execution*,int,int,int*);
WZ_API int wz_adaptive(wz_execution*,int,int,int*,float);
WZ_API int wz_run(wz_execution*,int,int);
WZ_API int wz_batch(wz_execution*,int*,int,int,int*,float*);
WZ_API int wz_nemo_propose(wz_execution*,int,int*,int);
WZ_API int wz_nemo_predict(wz_execution*,int,int*,int);
WZ_API int wz_muse_propose(wz_execution*,int,int,int*,float*);
WZ_API int wz_muse_propose_walk(wz_execution*,int,int,float,const float*,int*,int*,float*);
// Each round writes [proposed, accepted, next, accepted tokens ...] (stride 10)
// and three durations in seconds (stride 3). Arrays must fit rounds records.
WZ_API void wz_cancel(wz_execution*);
// Optional ABI v2 sampling functions. ABI v1 dispatch and report sizes stay fixed.
// Rows 1..7, cols 1..16. q and ids are row-major [rows,cols].
WZ_API int wz_propose_v2(uint64_t,uint64_t,int,int,double,const int*,const float*,int*,double*);
// n proposals, n+1 unique-id target rows of k (1..64), cols=0 for point drafts.
// Returns number accepted and writes one residual or bonus token.
WZ_API int wz_reject_v2(uint64_t,uint64_t,int,int,const int*,const int*,const float*,int,
                        const int*,const double*,int*);
WZ_API int wz_sequence_reset(wz_execution*);
// Same row and timing layout as wz_greedy. Up to four rounds. One source
// count per result (zero for DFlash2, positive for a verified lookup).
WZ_API int wz_sequence(wz_execution*,int,int,int,const int*,int,int,int,int*,double*,int*);
WZ_API int wz_greedy(wz_execution*,int,int,int,const int*,int,const int*,int,int,int,int*,double*);
#ifdef __cplusplus
}
#endif
