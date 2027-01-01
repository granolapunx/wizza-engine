#pragma once
#include <cstdio>
#include <cmath>

namespace wizza::program {
inline constexpr float kAdaptDecayDefault=.7f;
constexpr bool valid_decay(double coefficient) noexcept {
    return coefficient>=0 && coefficient<=1;
}
inline float adapt_decay_checked(double coefficient,std::FILE* diagnostics=stderr) {
    if (valid_decay(coefficient)) return static_cast<float>(coefficient);
    if (diagnostics) std::fprintf(diagnostics,
        "Wizza expert cache: --adapt-decay %g outside [0,1], using %.2f\n",
        coefficient,double(kAdaptDecayDefault));
    return kAdaptDecayDefault;
}
}
