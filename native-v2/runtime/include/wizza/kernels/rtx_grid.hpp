#pragma once
#include <climits>

namespace wizza::kernels {
// All CTAs participate in one barrier. A requested launch size is a ceiling,
// never permission to exceed the device's measured occupancy.
constexpr int rtx_grid_limit(int sms, int blocks_per_sm, bool windows) noexcept {
    if (sms < 1 || blocks_per_sm < 1) return 1;
    const auto slots = static_cast<long long>(sms) * blocks_per_sm;
    const auto reserve = (windows ? 4LL : 2LL) * blocks_per_sm;
    const auto available = slots - (reserve < slots / 2 ? reserve : slots / 2);
    return available > INT_MAX ? INT_MAX : static_cast<int>(available);
}

constexpr int rtx_grid_size(int limit, int requested) noexcept {
    if (limit < 1) return 1;
    return requested > 0 && requested < limit ? requested : limit;
}
}  // namespace wizza::kernels
