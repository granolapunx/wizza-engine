#pragma once
namespace wizza {
[[nodiscard]] constexpr bool spill_allowed(bool integrated) noexcept {
    return !integrated;
}
}
