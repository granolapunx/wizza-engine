#define WZ_BUILD
#include "../../include/wizza/execution.h"
#include "execution.hpp"
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

// Bind the exact already-loaded module. Never reopen a path from IPC or
// resolve a global symbol belonging to a second copy of the model.
template <class F> static F symbol(void* module,const char* name) {
#ifdef _WIN32
    return reinterpret_cast<F>(GetProcAddress(static_cast<HMODULE>(module),name));
#else
    return reinterpret_cast<F>(dlsym(module,name));
#endif
}
static const char* resolve(uint32_t family,void* module,wz_dispatch& d) {
    if(!module) return "missing module";
    d.version=WZ_DISPATCH_VERSION;
    d.size=sizeof(d);
    const char* version=nullptr;
    switch(family) {
        case WZ_NEMO: version="nc_nano_abi"; break;
        case WZ_MUSE: version="ms_abi"; break;
        case WZ_QWEN4: case WZ_FLASH_NEXT: version="q4_abi"; break;
        default: return "unknown family";
    }
    auto abi=symbol<int(*)()>(module,version);
    if(!abi || abi()!=1) return version;
#define WZ_RESOLVE(field, name) do { \
    d.field=symbol<decltype(d.field)>(module,name); \
    if(!d.field) return name; \
} while(0)
    if(family==WZ_NEMO) {
        WZ_RESOLVE(run,"nc_run");
        WZ_RESOLVE(nemo_batch,"nc_batch");
        WZ_RESOLVE(commit,"nc_commit");
        WZ_RESOLVE(nemo_propose,"nc_propose");
        WZ_RESOLVE(nemo_predict,"nc_predict");
    } else if(family==WZ_MUSE) {
        WZ_RESOLVE(run,"ms_run");
        WZ_RESOLVE(muse_batch,"ms_batch");
        WZ_RESOLVE(commit,"ms_commit");
        WZ_RESOLVE(muse_propose,"ms_propose");
    } else {
        WZ_RESOLVE(prefill,"q4_prefill");
        WZ_RESOLVE(step,"q4_step");
        WZ_RESOLVE(verify,"q4_step_verify");
        WZ_RESOLVE(commit,"q4_verify_commit");
        WZ_RESOLVE(draft,"q4_draft_propose");
        d.lookup=symbol<decltype(d.lookup)>(module,"q4_step_verify_lookup");
        d.adaptive=symbol<decltype(d.adaptive)>(module,"q4_draft_propose_adaptive");
        if(symbol<void(*)()>(module,"q4_greedy_run") && !d.adaptive)
            return "q4_draft_propose_adaptive";
    }
#undef WZ_RESOLVE
    return nullptr;
}
WZ_API const char* wz_validate_plugin(uint32_t family,void* module) {
    wz_dispatch d{};
    return resolve(family,module,d);
}
WZ_API wz_execution* wz_bind_plugin(uint32_t family,void* module,void* model) {
    wz_dispatch d{};
    if(resolve(family,module,d)) return nullptr;
    auto* session = wz_attach(family,model,&d);
    if(session && family==WZ_MUSE)
        session->muse_walk=symbol<decltype(session->muse_walk)>(module,"ms_propose_walk");
    return session;
}
