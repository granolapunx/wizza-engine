#include "wizza/core/arch_defaults.hpp"
#include <cstdlib>
#include <mutex>

namespace wizza::core {
namespace {
struct Default { const char* key; const char* value; };
constexpr Default grouped[] = {
    {"WIZZA_CKPT_POOL", "1"}, {"WIZZA_CKPT_POOL_READY", "4"},
    {"WIZZA_SLOT_CKPT_MOVE", "1"}, {"WIZZA_SLOT_COPY_DIRECT", "1"},
    {"WIZZA_SLOT_COPY_BATCHSYNC", "1"}, {"WIZZA_BATCH_GDN_GROUPS", "1"},
    {"WIZZA_BATCH_ATTN_ROWS", "1"}, {"WIZZA_BATCH_SELF_COMMIT", "1"},
    {"WIZZA_QSA_SLOTS", "1"}
};
constexpr Default decode[] = {{"WIZZA_GDN_TC", "1"}, {"WIZZA_GDN_CONVL2", "2"}};

void install(Default setting) {
    if (std::getenv(setting.key)) return;
#ifdef _WIN32
    _putenv_s(setting.key, setting.value);
#else
    setenv(setting.key, setting.value, 0);
#endif
}
}  // namespace

void configure_rtx_workers(int slots) {
    static std::mutex startup;
    const std::lock_guard<std::mutex> guard(startup);
    if (slots > 1) for (auto entry : grouped) install(entry);
    for (auto entry : decode) install(entry);
}
}  // namespace wizza::core
