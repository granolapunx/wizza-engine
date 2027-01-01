#pragma once
// Target capacity is independent of the drafter's immutable 8-row block.
// Keep a narrow default for consumers that do not inherit our CMake flags.
#ifndef WIZZA_VERIFY_MAX_T
#define WIZZA_VERIFY_MAX_T 8
#endif
namespace wizza::kernels {
inline constexpr int kWindowMaxT = WIZZA_VERIFY_MAX_T;
inline constexpr int kVerifyNarrowT = 8;
static_assert(kWindowMaxT==16 || kWindowMaxT==12 || kWindowMaxT==8);

constexpr int target_groups(int rows, bool split, bool batch) noexcept {
    if (batch || rows < 2) return 1;
    return split || rows > kWindowMaxT ? 2 : 1;
}
}
