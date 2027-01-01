#pragma once
#include <cstdint>
#include <charconv>
#include <cstring>
namespace wizza::core {
// Return zero once the standard allocation size has also failed.
constexpr std::int64_t smaller_rtx_chunk(std::int64_t failed) noexcept {
    return failed > 16384 ? 16384 : failed > 8192 ? 8192 : 0;
}

constexpr std::uint64_t prefill_loan_ram_mib(std::uint64_t extra, bool resident) noexcept {
    return resident ? extra : extra / 2;
}

// Accept only complete decimal MiB amounts. Invalid or overflowing settings
// must not disable the RAM reserve used for cold CPU experts.
inline std::uint64_t prefill_ram_reserve_mib(const char* setting, bool resident) noexcept {
    if (setting && *setting) {
        const auto* end = setting + std::strlen(setting);
        std::uint64_t amount = 0;
        auto parsed = std::from_chars(setting, end, amount);
        if (parsed.ec == std::errc{} && parsed.ptr == end) return amount;
    }
    return resident ? 6144 : 3072;
}
}  // namespace wizza::core
