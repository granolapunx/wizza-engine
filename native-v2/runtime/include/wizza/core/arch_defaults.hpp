#pragma once

namespace wizza::core {
// Set process defaults at startup, before creating any request workers.
// Explicit environment values (including zero) always take precedence.
void configure_rtx_workers(int slots);

constexpr bool arena_skip_thp_request(const char* setting, bool always, bool fallback) noexcept {
    return always || (setting ? *setting != '0' : fallback);
}
}  // namespace wizza::core
