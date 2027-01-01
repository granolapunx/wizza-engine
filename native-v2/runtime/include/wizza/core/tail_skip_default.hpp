#pragma once

namespace wizza::core {
inline constexpr int kTailSkipUnsetRank=0;
// An invalid rank must never silently enable approximate routing.
constexpr int tail_skip_rank_from_text(const char* value) noexcept {
    if (!value || *value<'1' || *value>'9' || value[1]) return kTailSkipUnsetRank;
    return *value-'0';
}
}
