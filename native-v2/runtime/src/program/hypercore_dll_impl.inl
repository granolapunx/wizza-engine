// src/program/hypercore_dll_impl.inl - Zero-copy in-process HyperCore DLL runtime host.
// Included inside src/program/generate.cpp when WIZZA_HYPERCORE_DLL is defined.
// Strictly KERNEL32.dll-only on Windows (static /MT CRT, static cudart, dynamic advapi32 & cuBLAS).
#pragma once

#include "wizza/hypercore_abi.h"

#include <atomic>
#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace wizza::hc_dll {

struct InputBridge {
    virtual ~InputBridge() = default;
    virtual void push_line(std::string line) = 0;
    virtual void request_stop() = 0;
    virtual void set_eof() = 0;
};

template <typename StdinSharedT>
struct TypedInputBridge : InputBridge {
    std::shared_ptr<StdinSharedT> st;
    std::atomic<bool>* prompt_stop = nullptr;
    TypedInputBridge(std::shared_ptr<StdinSharedT> s, std::atomic<bool>* ps)
        : st(std::move(s)), prompt_stop(ps) {}
    void push_line(std::string line) override {
        if (!st) return;
        if (line == "STOP") {
            st->stop_req.store(true);
            if (prompt_stop) prompt_stop->store(true);
            return;
        }
        std::lock_guard<std::mutex> lk(st->mu);
        st->lines.push_back(std::move(line));
        st->cv.notify_one();
    }
    void request_stop() override {
        if (!st) return;
        st->stop_req.store(true);
        if (prompt_stop) prompt_stop->store(true);
    }
    void set_eof() override {
        if (!st) return;
        std::lock_guard<std::mutex> lk(st->mu);
        st->eof = true;
        st->cv.notify_one();
    }
};

struct Session {
    std::mutex mu;
    std::condition_variable boot_cv;
    std::condition_variable out_cv;

    bool boot_done = false;
    bool boot_ready = false;
    bool engine_exited = false;
    int exit_code = 0;
    std::string boot_err;

    wizza_hc_info_t info{};
    wizza_hc_done_t cur_done{};
    bool request_active = false;
    bool cmd_done = false;
    std::string cmd_reply;

    std::deque<int32_t> tok_queue;
    std::string out_accum;

    std::mutex log_mu;
    std::FILE* log_fp = nullptr;
    std::string last_err_line;

    std::mutex in_mu;
    std::shared_ptr<InputBridge> input;
    std::vector<std::string> args_storage;
    std::thread worker;
};

static std::mutex g_active_mu;
static Session* g_active = nullptr;

static void copy_cstr(char* dst, int cap, const std::string& src) {
    if (!dst || cap <= 0) return;
    const size_t n = std::min(src.size(), static_cast<size_t>(cap - 1));
    if (n > 0) std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

static bool parse_kv_int(const std::string& line, const char* key, int64_t& out) {
    const std::string pat = std::string(key) + "=";
    size_t pos = 0;
    while ((pos = line.find(pat, pos)) != std::string::npos) {
        if (pos == 0 || line[pos - 1] == ' ' || line[pos - 1] == '\t') {
            char* end = nullptr;
            const long long v = std::strtoll(line.c_str() + pos + pat.size(), &end, 10);
            if (end != line.c_str() + pos + pat.size()) {
                out = static_cast<int64_t>(v);
                return true;
            }
        }
        pos += pat.size();
    }
    return false;
}

static bool parse_kv_str(const std::string& line, const char* key, std::string& out) {
    const std::string pat = std::string(key) + "=";
    size_t pos = 0;
    while ((pos = line.find(pat, pos)) != std::string::npos) {
        if (pos == 0 || line[pos - 1] == ' ' || line[pos - 1] == '\t') {
            const size_t start = pos + pat.size();
            size_t end = line.find_first_of(" \t\r\n", start);
            out = (end == std::string::npos) ? line.substr(start) : line.substr(start, end - start);
            return true;
        }
        pos += pat.size();
    }
    return false;
}

static void handle_line(Session& s, const std::string& raw) {
    std::string line = raw;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) return;

    if (line.rfind("T ", 0) == 0) {
        char* end = nullptr;
        const long tid = std::strtol(line.c_str() + 2, &end, 10);
        if (end != line.c_str() + 2) {
            std::lock_guard<std::mutex> lk(s.mu);
            s.tok_queue.push_back(static_cast<int32_t>(tid));
            s.out_cv.notify_one();
        }
        return;
    }

    if (line.rfind("PP ", 0) == 0) {
        long long read_n = 0, tot = 0;
        double ms = 0.0, tps = 0.0;
        if (std::sscanf(line.c_str() + 3, "%lld %lld %lf %lf", &read_n, &tot, &ms, &tps) >= 3) {
            std::lock_guard<std::mutex> lk(s.mu);
            s.cur_done.prompt_read = static_cast<int32_t>(read_n);
            s.cur_done.prompt_tokens = static_cast<int32_t>(tot);
            s.cur_done.prompt_ms = ms;
        }
        return;
    }

    if (line.rfind("RESUME ", 0) == 0) {
        const long long reused = std::strtoll(line.c_str() + 7, nullptr, 10);
        std::lock_guard<std::mutex> lk(s.mu);
        s.cur_done.reused = static_cast<int32_t>(reused);
        return;
    }

    if (line.rfind("INFO ", 0) == 0) {
        int64_t v = 0;
        std::string kv;
        std::lock_guard<std::mutex> lk(s.mu);
        if (parse_kv_int(line, "context", v)) s.info.max_context = static_cast<int32_t>(v);
        if (parse_kv_int(line, "kv_resident", v)) s.info.kv_resident = static_cast<int32_t>(v);
        if (parse_kv_int(line, "expert_slots", v)) s.info.expert_slots = static_cast<int32_t>(v);
        if (parse_kv_int(line, "expert_cache_mib", v)) s.info.expert_cache_mib = static_cast<int32_t>(v);
        if (parse_kv_int(line, "vram_free_mib", v)) s.info.vram_free_mib = static_cast<int32_t>(v);
        if (parse_kv_int(line, "pool_workers", v)) s.info.pool_workers = static_cast<int32_t>(v);
        if (parse_kv_int(line, "spec", v)) s.info.has_draft = (v >= 2) ? 1 : 0;
        if (parse_kv_str(line, "kv", kv)) copy_cstr(s.info.kv_mode, static_cast<int>(sizeof(s.info.kv_mode)), kv);
        return;
    }

    if (line.rfind("READY", 0) == 0) {
        std::lock_guard<std::mutex> lk(s.mu);
        long long ctx = 0;
        if (line.size() > 6 && std::sscanf(line.c_str() + 6, "%lld", &ctx) == 1 && ctx > 0) {
            s.info.max_context = static_cast<int32_t>(ctx);
        }
        s.info.n_layers = static_cast<int32_t>(wizza::core::kCompiledGeometry.n_layers);
        s.info.hidden_size = static_cast<int32_t>(wizza::core::kCompiledGeometry.n_embd);
        s.info.vocab_size = static_cast<int32_t>(wizza::core::kCompiledGeometry.n_vocab);
        s.info.n_experts = static_cast<int32_t>(wizza::core::kCompiledGeometry.n_expert);
        s.info.n_expert_used = static_cast<int32_t>(wizza::core::kCompiledGeometry.n_expert_used);
        s.boot_ready = true;
        s.boot_done = true;
        s.boot_cv.notify_all();
        return;
    }

    if (line.rfind("DONE ", 0) == 0) {
        // DONE produced prompt_n prompt_ms decode_ms finish acc off reused hits look ram_r file_r file_mb read_n offload [chain_ok chain_d sfx_ok sfx_d dec_win] chunk=...
        std::vector<std::string> tok;
        size_t i = 5;
        while (i < line.size()) {
            while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
            if (i >= line.size()) break;
            size_t j = line.find_first_of(" \t", i);
            if (j == std::string::npos) j = line.size();
            const std::string t = line.substr(i, j - i);
            if (t.find('=') != std::string::npos) break;
            tok.push_back(t);
            i = j;
        }
        std::lock_guard<std::mutex> lk(s.mu);
        if (tok.size() >= 8) {
            s.cur_done.produced = static_cast<int32_t>(std::strtol(tok[0].c_str(), nullptr, 10));
            s.cur_done.prompt_tokens = static_cast<int32_t>(std::strtol(tok[1].c_str(), nullptr, 10));
            s.cur_done.prompt_ms = std::strtod(tok[2].c_str(), nullptr);
            s.cur_done.decode_ms = std::strtod(tok[3].c_str(), nullptr);
            copy_cstr(s.cur_done.finish, static_cast<int>(sizeof(s.cur_done.finish)), tok[4]);
            s.cur_done.draft_accepted = std::strtoll(tok[5].c_str(), nullptr, 10);
            s.cur_done.draft_offered = std::strtoll(tok[6].c_str(), nullptr, 10);
            s.cur_done.reused = static_cast<int32_t>(std::strtol(tok[7].c_str(), nullptr, 10));
        }
        if (tok.size() >= 10) {
            s.cur_done.expert_hits = std::strtoll(tok[8].c_str(), nullptr, 10);
            s.cur_done.expert_lookups = std::strtoll(tok[9].c_str(), nullptr, 10);
        }
        if (tok.size() >= 14) {
            s.cur_done.prompt_read = static_cast<int32_t>(std::strtol(tok[13].c_str(), nullptr, 10));
        }
        if (tok.size() >= 15) {
            s.cur_done.expert_offloads = std::strtoll(tok[14].c_str(), nullptr, 10);
        }
        if (tok.size() >= 20) {
            s.cur_done.chain_accepted = std::strtoll(tok[15].c_str(), nullptr, 10);
            s.cur_done.chain_offered = std::strtoll(tok[16].c_str(), nullptr, 10);
            s.cur_done.sfx_accepted = std::strtoll(tok[17].c_str(), nullptr, 10);
            s.cur_done.sfx_offered = std::strtoll(tok[18].c_str(), nullptr, 10);
            s.cur_done.decode_windows = std::strtoll(tok[19].c_str(), nullptr, 10);
        }
        s.cur_done.state = 1;
        s.request_active = false;
        s.out_cv.notify_all();
        return;
    }

    if (line.rfind("ERR ", 0) == 0 || line.rfind("FATAL ", 0) == 0) {
        const std::string msg = (line[0] == 'E') ? line.substr(4) : line.substr(6);
        std::lock_guard<std::mutex> lk(s.mu);
        if (!s.boot_ready) {
            s.boot_err = msg;
            s.boot_done = true;
            s.boot_cv.notify_all();
        }
        copy_cstr(s.cur_done.error, static_cast<int>(sizeof(s.cur_done.error)), msg);
        s.cur_done.state = -1;
        s.request_active = false;
        s.cmd_reply = line;
        s.cmd_done = true;
        s.out_cv.notify_all();
        return;
    }

    if (line == "CLEARED" || line.rfind("SAVED ", 0) == 0 || line.rfind("RESTORED ", 0) == 0 ||
        line.rfind("SERR ", 0) == 0 || line.rfind("VRAM", 0) == 0 || line == "OK") {
        std::lock_guard<std::mutex> lk(s.mu);
        s.cmd_reply = line;
        s.cmd_done = true;
        s.out_cv.notify_all();
        return;
    }
}

static void apply_env_pair(const char* kv) {
    if (!kv || !*kv) return;
    const char* eq = std::strchr(kv, '=');
    if (!eq || eq == kv) return;
    const std::string k(kv, static_cast<size_t>(eq - kv));
    const char* v = eq + 1;
#if defined(_WIN32)
    _putenv_s(k.c_str(), v);
    SetEnvironmentVariableA(k.c_str(), v);
#else
    setenv(k.c_str(), v, 1);
#endif
}

static void apply_default_watchdog_off() {
    if (std::getenv("WIZZA_WATCHDOG_S") == nullptr) {
#if defined(_WIN32)
        _putenv_s("WIZZA_WATCHDOG_S", "0");
        SetEnvironmentVariableA("WIZZA_WATCHDOG_S", "0");
#else
        setenv("WIZZA_WATCHDOG_S", "0", 0);
#endif
    }
}

// Native decoders already own integer IDs. Bypass the CLI formatter and
// line parser for accepted windows. No lock is held while notifying the reader.
static void publish_tokens(const int32_t* ids, size_t count, int64_t accepted, int64_t offered,
                           int64_t hits, int64_t lookups, int64_t offloads) {
    Session* session;
    {
        std::lock_guard<std::mutex> lock(g_active_mu);
        session = g_active;
    }
    if (!session || !count) return;
    {
        std::lock_guard<std::mutex> lock(session->mu);
        session->tok_queue.insert(session->tok_queue.end(),ids,ids+count);
        // The poller copies this snapshot under the same lock. DONE remains authoritative.
        auto& progress = session->cur_done;
        progress.produced += static_cast<int32_t>(count);
        progress.draft_accepted = accepted;
        progress.draft_offered = offered;
        progress.expert_hits = hits;
        progress.expert_lookups = lookups;
        progress.expert_offloads = offloads;
    }
    session->out_cv.notify_one();
}

static int out_vprintf(const char* fmt, va_list ap) {
    va_list ap2;
    va_copy(ap2, ap);
    char stack_buf[4096];
    int n = std::vsnprintf(stack_buf, sizeof(stack_buf), fmt, ap);
    std::string heap_buf;
    const char* data = stack_buf;
    if (n >= static_cast<int>(sizeof(stack_buf))) {
        heap_buf.resize(static_cast<size_t>(n) + 1);
        n = std::vsnprintf(heap_buf.data(), heap_buf.size(), fmt, ap2);
        data = heap_buf.data();
    }
    va_end(ap2);
    if (n <= 0) return n;

    Session* s = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_active_mu);
        s = g_active;
    }
    if (!s) return n;

    std::vector<std::string> lines;
    {
        std::lock_guard<std::mutex> lk(s->mu);
        s->out_accum.append(data, static_cast<size_t>(n));
        size_t pos = 0;
        while ((pos = s->out_accum.find('\n')) != std::string::npos) {
            lines.push_back(s->out_accum.substr(0, pos));
            s->out_accum.erase(0, pos + 1);
        }
    }
    for (const std::string& ln : lines) {
        handle_line(*s, ln);
    }
    return n;
}

static int err_vfprintf(std::FILE* stream, const char* fmt, va_list ap) {
    Session* s = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_active_mu);
        s = g_active;
    }
    if (stream != stderr || !s) {
        return std::vfprintf(stream, fmt, ap);
    }
    va_list ap2;
    va_copy(ap2, ap);
    char stack_buf[4096];
    int n = std::vsnprintf(stack_buf, sizeof(stack_buf), fmt, ap);
    std::string heap_buf;
    const char* data = stack_buf;
    if (n >= static_cast<int>(sizeof(stack_buf))) {
        heap_buf.resize(static_cast<size_t>(n) + 1);
        n = std::vsnprintf(heap_buf.data(), heap_buf.size(), fmt, ap2);
        data = heap_buf.data();
    }
    va_end(ap2);
    if (n <= 0) return n;
    std::lock_guard<std::mutex> lk(s->log_mu);
    if (s->log_fp) {
        std::fwrite(data, 1, static_cast<size_t>(n), s->log_fp);
        std::fflush(s->log_fp);
    }
    if (n > 0) {
        std::string txt(data, static_cast<size_t>(n));
        while (!txt.empty() && (txt.back() == '\n' || txt.back() == '\r')) txt.pop_back();
        if (!txt.empty()) s->last_err_line = txt;
    }
    return n;
}

}  // namespace wizza::hc_dll

static int wizza_hc_out_printf(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    const int n = wizza::hc_dll::out_vprintf(fmt, ap);
    va_end(ap);
    return n;
}

static int wizza_hc_err_fprintf(std::FILE* stream, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    const int n = wizza::hc_dll::err_vfprintf(stream, fmt, ap);
    va_end(ap);
    return n;
}

template <typename StdinSharedT>
static void wizza_hc_bind_stdin(std::shared_ptr<StdinSharedT> st, std::atomic<bool>* prompt_stop) {
    wizza::hc_dll::Session* s = nullptr;
    {
        std::lock_guard<std::mutex> lk(wizza::hc_dll::g_active_mu);
        s = wizza::hc_dll::g_active;
    }
    if (!s) return;
    std::lock_guard<std::mutex> lk(s->in_mu);
    s->input = std::make_shared<wizza::hc_dll::TypedInputBridge<StdinSharedT>>(std::move(st), prompt_stop);
}

static int wizza_hc_engine_main(int argc, char** argv);

extern "C" {

WIZZA_HC_API int wizza_hc_abi(void) { return WIZZA_HC_ABI_VERSION; }
WIZZA_HC_API int wizza_hc_uses_llamacpp(void) { return 0; }
WIZZA_HC_API const char* wizza_hc_geometry(void) {
    return (wizza::core::kCompiledGeometry.n_layers >= 48) ? "flash_next" : "q4_lite";
}

WIZZA_HC_API void* wizza_hc_open(int argc, const char* const* argv, const char* const* envp,
                                 const char* log_path, char* err_buf, int err_cap) {
    using namespace wizza::hc_dll;
    {
        std::lock_guard<std::mutex> lk(g_active_mu);
        if (g_active != nullptr) {
            copy_cstr(err_buf, err_cap, "HyperCore session already active in this module");
            return nullptr;
        }
    }
    if (envp) {
        for (int i = 0; envp[i] != nullptr; ++i) {
            apply_env_pair(envp[i]);
        }
    }
    apply_default_watchdog_off();
#if defined(_WIN32)
    if (GetPriorityClass(GetCurrentProcess()) == NORMAL_PRIORITY_CLASS) {
        (void) SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
    }
#endif

    auto* s = new Session();
    if (log_path && *log_path) {
#if defined(_WIN32)
        const int wlen = MultiByteToWideChar(CP_UTF8, 0, log_path, -1, nullptr, 0);
        if (wlen > 1) {
            std::wstring wp(static_cast<size_t>(wlen), L'\0');
            MultiByteToWideChar(CP_UTF8, 0, log_path, -1, wp.data(), wlen);
            s->log_fp = _wfopen(wp.c_str(), L"ab");
        }
#else
        s->log_fp = std::fopen(log_path, "ab");
#endif
    }

    s->args_storage.clear();
    if (argc <= 0 || !argv || !argv[0]) {
        s->args_storage.push_back("wizza-hc");
    } else {
        for (int i = 0; i < argc; ++i) {
            s->args_storage.push_back(argv[i] ? argv[i] : "");
        }
    }
    bool has_serve = false;
    for (const std::string& a : s->args_storage) {
        if (a == "--serve") { has_serve = true; break; }
    }
    if (!has_serve) s->args_storage.insert(s->args_storage.begin() + 1, "--serve");

    {
        std::lock_guard<std::mutex> lk(g_active_mu);
        g_active = s;
    }

    s->worker = std::thread([s]() {
        std::vector<char*> ptrs;
        ptrs.reserve(s->args_storage.size() + 1);
        for (std::string& a : s->args_storage) ptrs.push_back(a.data());
        ptrs.push_back(nullptr);
        int rc = 1;
        try {
            rc = wizza_hc_engine_main(static_cast<int>(s->args_storage.size()), ptrs.data());
        } catch (const std::exception& ex) {
            std::lock_guard<std::mutex> lk(s->mu);
            s->boot_err = std::string("HyperCore exception: ") + ex.what();
        } catch (...) {
            std::lock_guard<std::mutex> lk(s->mu);
            s->boot_err = "HyperCore unknown exception";
        }
        std::lock_guard<std::mutex> lk(s->mu);
        s->exit_code = rc;
        s->engine_exited = true;
        if (!s->boot_done) {
            s->boot_done = true;
            if (s->boot_err.empty()) {
                std::lock_guard<std::mutex> llk(s->log_mu);
                s->boot_err = !s->last_err_line.empty()
                    ? s->last_err_line
                    : ("HyperCore exited during boot (code " + std::to_string(rc) + ")");
            }
            s->boot_cv.notify_all();
        }
        if (s->request_active) {
            s->request_active = false;
            s->cur_done.state = -1;
            if (s->cur_done.error[0] == '\0') {
                copy_cstr(s->cur_done.error, static_cast<int>(sizeof(s->cur_done.error)),
                          "HyperCore engine exited (code " + std::to_string(rc) + ")");
            }
        }
        s->cmd_done = true;
        s->out_cv.notify_all();
    });

    std::unique_lock<std::mutex> lk(s->mu);
    s->boot_cv.wait(lk, [&] { return s->boot_done || s->engine_exited; });
    if (!s->boot_ready) {
        const std::string why = !s->boot_err.empty() ? s->boot_err : "HyperCore boot failed";
        lk.unlock();
        wizza_hc_close(s);
        copy_cstr(err_buf, err_cap, why);
        return nullptr;
    }
    return s;
}

WIZZA_HC_API int wizza_hc_get_info(void* handle, wizza_hc_info_t* out_info) {
    if (!handle || !out_info) return -1;
    auto* s = static_cast<wizza::hc_dll::Session*>(handle);
    std::lock_guard<std::mutex> lk(s->mu);
    *out_info = s->info;
    return 0;
}

WIZZA_HC_API int wizza_hc_start_request(void* handle, const char* gen_line, char* err_buf, int err_cap) {
    using namespace wizza::hc_dll;
    if (!handle || !gen_line) {
        copy_cstr(err_buf, err_cap, "Invalid HyperCore request argument");
        return -1;
    }
    auto* s = static_cast<Session*>(handle);
    std::shared_ptr<InputBridge> br;
    {
        std::lock_guard<std::mutex> lk(s->mu);
        if (s->engine_exited) {
            copy_cstr(err_buf, err_cap, "HyperCore engine is offline");
            return -1;
        }
        s->tok_queue.clear();
        std::memset(&s->cur_done, 0, sizeof(s->cur_done));
        s->cur_done.state = 0;
        s->request_active = true;
    }
    {
        std::lock_guard<std::mutex> ilk(s->in_mu);
        br = s->input;
    }
    if (!br) {
        std::lock_guard<std::mutex> lk(s->mu);
        s->request_active = false;
        copy_cstr(err_buf, err_cap, "HyperCore input bridge not bound");
        return -1;
    }
    br->push_line(std::string(gen_line));
    return 0;
}

WIZZA_HC_API int wizza_hc_poll_tokens(void* handle, int32_t* out_tokens, int max_tokens,
                                      wizza_hc_done_t* out_done, int timeout_ms) {
    using namespace wizza::hc_dll;
    if (!handle) return -1;
    auto* s = static_cast<Session*>(handle);
    std::unique_lock<std::mutex> lk(s->mu);
    if (s->tok_queue.empty() && s->cur_done.state == 0 && !s->engine_exited && timeout_ms != 0) {
        auto ready = [&] { return !s->tok_queue.empty() || s->cur_done.state != 0 || s->engine_exited; };
        if (timeout_ms < 0) s->out_cv.wait(lk, ready);
        else s->out_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
    }
    int n = 0;
    if (out_tokens && max_tokens > 0) {
        while (n < max_tokens && !s->tok_queue.empty()) {
            out_tokens[n++] = s->tok_queue.front();
            s->tok_queue.pop_front();
        }
    }
    if (out_done) {
        *out_done = s->cur_done;
        if (s->tok_queue.empty() && s->engine_exited && out_done->state == 0) {
            out_done->state = -1;
            copy_cstr(out_done->error, static_cast<int>(sizeof(out_done->error)), "HyperCore engine exited");
        } else if (!s->tok_queue.empty() && out_done->state != 0) {
            // Keep state == 0 while queued tokens remain so caller drains every token before stopping.
            out_done->state = 0;
        }
    }
    return n;
}

WIZZA_HC_API void wizza_hc_cancel(void* handle) {
    using namespace wizza::hc_dll;
    if (!handle) return;
    auto* s = static_cast<Session*>(handle);
    std::shared_ptr<InputBridge> br;
    {
        std::lock_guard<std::mutex> ilk(s->in_mu);
        br = s->input;
    }
    if (br) br->request_stop();
}

WIZZA_HC_API int wizza_hc_command(void* handle, const char* cmd_line,
                                  char* reply_buf, int reply_cap, int timeout_ms) {
    using namespace wizza::hc_dll;
    if (!handle || !cmd_line) return -1;
    auto* s = static_cast<Session*>(handle);
    std::shared_ptr<InputBridge> br;
    {
        std::lock_guard<std::mutex> lk(s->mu);
        if (s->engine_exited) return -1;
        s->cmd_done = false;
        s->cmd_reply.clear();
    }
    {
        std::lock_guard<std::mutex> ilk(s->in_mu);
        br = s->input;
    }
    if (!br) return -1;
    br->push_line(std::string(cmd_line));
    std::unique_lock<std::mutex> lk(s->mu);
    auto ready = [&] { return s->cmd_done || s->engine_exited; };
    if (timeout_ms < 0) s->out_cv.wait(lk, ready);
    else s->out_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
    if (!s->cmd_done) return -1;
    copy_cstr(reply_buf, reply_cap, s->cmd_reply);
    return 0;
}

WIZZA_HC_API void wizza_hc_close(void* handle) {
    using namespace wizza::hc_dll;
    if (!handle) return;
    auto* s = static_cast<Session*>(handle);
    std::shared_ptr<InputBridge> br;
    {
        std::lock_guard<std::mutex> ilk(s->in_mu);
        br = s->input;
    }
    if (br) {
        br->request_stop();
        br->push_line("QUIT");
        br->set_eof();
    }
    if (s->worker.joinable()) s->worker.join();
    {
        std::lock_guard<std::mutex> llk(s->log_mu);
        if (s->log_fp) {
            std::fclose(s->log_fp);
            s->log_fp = nullptr;
        }
    }
    {
        std::lock_guard<std::mutex> lk(g_active_mu);
        if (g_active == s) g_active = nullptr;
    }
    delete s;
}

}  // extern "C"
