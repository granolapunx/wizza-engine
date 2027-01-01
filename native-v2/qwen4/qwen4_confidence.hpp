#pragma once
#include <cmath>

namespace wizza::qwen4 {
// Conditional mass within the shortlist only schedules verification.
// Every emitted token still has to pass the unmodified target.
struct DraftConfidence {
    float chain = 1.f;
    bool retain(const float* scores, int count, float best, float minimum) {
        if (minimum <= 0.f) return true;
        float sum = 0.f;
        for (int i = 0; i < count; ++i)
            sum += std::exp(scores[i] - best);
        if (!std::isfinite(sum) || sum < 1.f) return false;
        chain /= sum;
        return chain >= minimum;
    }
};
}
