// native-v2/qwen4/qwen4_hc_forward.inl - Dynamic in-process dispatcher from qwen4.{dll,so}
// to sibling HyperCore geometry libraries (qwen4_hc_q4lite.{dll,so} for 40L Qwen4 and
// qwen4_hc_flashnext.{dll,so} for 48L Flash Next).
// Strictly KERNEL32.dll-only on Windows (LoadLibraryW / GetProcAddress).
#pragma once

#include "../runtime/include/wizza/hypercore_abi.h"

#include <cstring>
#include <mutex>
#include <new>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace wizza::q4_hc {

struct HcApi {
    void* module = nullptr;
    decltype(&wizza_hc_abi) fn_abi = nullptr;
    decltype(&wizza_hc_uses_llamacpp) fn_uses_llamacpp = nullptr;
    decltype(&wizza_hc_geometry) fn_geometry = nullptr;
    decltype(&wizza_hc_open) fn_open = nullptr;
    decltype(&wizza_hc_get_info) fn_get_info = nullptr;
    decltype(&wizza_hc_start_request) fn_start_request = nullptr;
    decltype(&wizza_hc_poll_tokens) fn_poll_tokens = nullptr;
    decltype(&wizza_hc_cancel) fn_cancel = nullptr;
    decltype(&wizza_hc_command) fn_command = nullptr;
    decltype(&wizza_hc_close) fn_close = nullptr;
};

static std::mutex g_hc_mu;
static HcApi g_hc_40;
static HcApi g_hc_48;

static void* hc_sym(void* mod, const char* name) {
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(mod), name));
#else
    return dlsym(mod, name);
#endif
}

// Resolve only relative to the loaded plugin. A missing library must not
// accidentally select an unrelated file in the process working directory.
static void* load_sibling(bool flash) {
#if defined(_WIN32)
    HMODULE owner = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&load_sibling), &owner)) return nullptr;
    std::wstring path(32768, L'\0');
    const DWORD n = GetModuleFileNameW(owner, path.data(), static_cast<DWORD>(path.size()));
    if (!n || n >= path.size()) return nullptr;
    path.resize(n);
    const auto pos = path.find_last_of(L"\\/");
    if (pos == std::wstring::npos) return nullptr;
    path.resize(pos + 1);
    path += flash ? L"qwen4_hc_flashnext.dll" : L"qwen4_hc_q4lite.dll";
    return LoadLibraryW(path.c_str());
#else
    Dl_info owner{};
    if (!dladdr(reinterpret_cast<void*>(&load_sibling), &owner) || !owner.dli_fname)
        return nullptr;
    std::string path(owner.dli_fname);
    const auto pos = path.find_last_of('/');
    if (pos == std::string::npos) return nullptr;
    path.resize(pos + 1);
    path += flash ? "qwen4_hc_flashnext.so" : "qwen4_hc_q4lite.so";
    return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
}

static HcApi* load_for_layers(int layers) noexcept {
    if (layers != 40 && layers != 48) return nullptr;
    try {
        const bool flash = layers == 48;
        std::lock_guard<std::mutex> guard(g_hc_mu);
        HcApi& cached = flash ? g_hc_48 : g_hc_40;
        if (cached.module) return &cached;

        HcApi api{};
        api.module = load_sibling(flash);
        if (!api.module) return nullptr;
        struct ModuleGuard {
            void* handle;
            ~ModuleGuard() {
                if (!handle) return;
#ifdef _WIN32
                FreeLibrary(static_cast<HMODULE>(handle));
#else
                dlclose(handle);
#endif
            }
        } rollback{api.module};
#define WZ_HC_RESOLVE(name) \
        api.fn_##name = reinterpret_cast<decltype(api.fn_##name)>(hc_sym(api.module, "wizza_hc_" #name)); \
        if (!api.fn_##name) return nullptr
        WZ_HC_RESOLVE(abi);
        WZ_HC_RESOLVE(uses_llamacpp);
        WZ_HC_RESOLVE(geometry);
        WZ_HC_RESOLVE(open);
        WZ_HC_RESOLVE(get_info);
        WZ_HC_RESOLVE(start_request);
        WZ_HC_RESOLVE(poll_tokens);
        WZ_HC_RESOLVE(cancel);
        WZ_HC_RESOLVE(command);
        WZ_HC_RESOLVE(close);
#undef WZ_HC_RESOLVE
        if (api.fn_abi() != WIZZA_HC_ABI_VERSION || api.fn_uses_llamacpp()) return nullptr;
        const char* geometry = api.fn_geometry();
        if (!geometry || std::strcmp(geometry, flash ? "flash_next" : "q4_lite")) return nullptr;
        // Publish only after validating the entire table. A later attempt may
        // retry if the correct library was installed after a failed probe.
        cached = api;
        rollback.handle = nullptr;
        return &cached;
    } catch (...) {
        return nullptr;
    }
}

struct Wrapper {
    HcApi* api = nullptr;
    void* inner = nullptr;
};

}  // namespace wizza::q4_hc

Q4_EXPORT int q4_hc_available(int n_layers) {
    return wizza::q4_hc::load_for_layers(n_layers) != nullptr ? 1 : 0;
}

Q4_EXPORT void* q4_hc_open(int n_layers, int argc, const char* const* argv, const char* const* envp,
                           const char* log_path, char* err_buf, int err_cap) {
    auto* api = wizza::q4_hc::load_for_layers(n_layers);
    if (!api) {
        if (err_buf && err_cap > 0) {
            const char* msg = (n_layers == 48)
                ? "Missing or incompatible sibling qwen4_hc_flashnext library"
                : "Missing or incompatible sibling qwen4_hc_q4lite library";
            std::strncpy(err_buf, msg, static_cast<size_t>(err_cap - 1));
            err_buf[err_cap - 1] = '\0';
        }
        return nullptr;
    }
    void* inner = api->fn_open(argc, argv, envp, log_path, err_buf, err_cap);
    if (!inner) return nullptr;
    auto* w = new (std::nothrow) wizza::q4_hc::Wrapper{api, inner};
    if (!w) api->fn_close(inner);
    return w;
}

Q4_EXPORT int q4_hc_get_info(void* handle, wizza_hc_info_t* out_info) {
    if (!handle || !out_info) return -1;
    auto* w = static_cast<wizza::q4_hc::Wrapper*>(handle);
    return w->api->fn_get_info(w->inner, out_info);
}

Q4_EXPORT int q4_hc_start_request(void* handle, const char* gen_line, char* err_buf, int err_cap) {
    if (!handle || !gen_line) return -1;
    auto* w = static_cast<wizza::q4_hc::Wrapper*>(handle);
    return w->api->fn_start_request(w->inner, gen_line, err_buf, err_cap);
}

Q4_EXPORT int q4_hc_poll_tokens(void* handle, int32_t* out_tokens, int max_tokens,
                                wizza_hc_done_t* out_done, int timeout_ms) {
    if (!handle) return -1;
    auto* w = static_cast<wizza::q4_hc::Wrapper*>(handle);
    return w->api->fn_poll_tokens(w->inner, out_tokens, max_tokens, out_done, timeout_ms);
}

Q4_EXPORT void q4_hc_cancel(void* handle) {
    if (!handle) return;
    auto* w = static_cast<wizza::q4_hc::Wrapper*>(handle);
    w->api->fn_cancel(w->inner);
}

Q4_EXPORT int q4_hc_command(void* handle, const char* cmd_line, char* reply_buf, int reply_cap, int timeout_ms) {
    if (!handle || !cmd_line) return -1;
    auto* w = static_cast<wizza::q4_hc::Wrapper*>(handle);
    return w->api->fn_command(w->inner, cmd_line, reply_buf, reply_cap, timeout_ms);
}

Q4_EXPORT void q4_hc_close(void* handle) {
    if (!handle) return;
    auto* w = static_cast<wizza::q4_hc::Wrapper*>(handle);
    w->api->fn_close(w->inner);
    delete w;
}
