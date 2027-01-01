// Wizza Native Runtime — Per-Model Structured Logging Subsystem
// Writes clean, timestamped, thread-safe logs to dedicated per-model log files:
//   logs/qwen4.log, logs/flashnext.log, logs/muse.log, logs/nemo.log, logs/runtime.log
// Never logs raw user prompts or credentials by default (Observer policy, Section 9).
// 100% Wizza-authored. Zero Strata, zero llama.cpp.
#pragma once

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <mutex>
#include <string>

#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

namespace wizza {
namespace logging {

static inline const char *model_log_filename(const char *family) {
    if (!family) return "runtime.log";
    if (strcmp(family, "qwen4") == 0 || strcmp(family, "qwen4exp") == 0) return "qwen4.log";
    if (strcmp(family, "flashnext") == 0 || strcmp(family, "flash-next") == 0) return "flashnext.log";
    if (strcmp(family, "muse") == 0 || strcmp(family, "muse-glimmer") == 0) return "muse.log";
    if (strcmp(family, "nemo") == 0 || strcmp(family, "nemochonk") == 0) return "nemo.log";
    return "runtime.log";
}

static inline void ensure_dir(const std::string &dir) {
    if (dir.empty()) return;
#ifdef _WIN32
    _mkdir(dir.c_str());
#else
    mkdir(dir.c_str(), 0755);
#endif
}

class ModelLogger {
public:
    void init(const std::string &log_dir, const char *family) {
        std::lock_guard<std::mutex> lk(mu_);
        family_ = family ? family : "runtime";
        std::string base = log_dir.empty() ? "logs" : log_dir;
        ensure_dir(base);
        char sep =
#ifdef _WIN32
            '\\';
#else
            '/';
#endif
        if (!base.empty() && base.back() != '/' && base.back() != '\\') base.push_back(sep);
        path_ = base + model_log_filename(family_.c_str());
    }

    void logf(const char *level, const char *fmt, ...) {
        std::lock_guard<std::mutex> lk(mu_);
        if (path_.empty()) return;
        FILE *f = fopen(path_.c_str(), "a");
        if (!f) return;

        time_t now = time(nullptr);
        struct tm tmv{};
#ifdef _WIN32
        localtime_s(&tmv, &now);
#else
        localtime_r(&now, &tmv);
#endif
        char ts[32];
        strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", &tmv);

        fprintf(f, "[%s] [%s] [%s] ", ts, family_.c_str(), level ? level : "INFO");
        va_list ap;
        va_start(ap, fmt);
        vfprintf(f, fmt, ap);
        va_end(ap);
        fprintf(f, "\n");
        fclose(f);
    }

    const std::string &path() const { return path_; }

private:
    std::mutex mu_;
    std::string family_ = "runtime";
    std::string path_;
};

} // namespace logging
} // namespace wizza
