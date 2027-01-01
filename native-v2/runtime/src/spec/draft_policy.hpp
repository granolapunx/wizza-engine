#pragma once
// Wizza Native Runtime Core v5 — Online CostLearner & Dynamic DraftPolicy
// Learns actual per-width verification latency T(1..8) and per-prompt token acceptance
// rate `alpha`, choosing the throughput-optimal draft width `w in [1..max_w]` automatically
// from round 2 without spending 36 rounds calibrating slow arms.
// 100% Wizza clean-room C++17. Zero external dependencies.
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace wizza {
namespace spec {

struct CostLearner {
    // EMA step latency (seconds) indexed by verify batch size M = 1..8 (M = width + 1).
    double step_sec[9] = {};
    uint32_t visits[9] = {};
    double base_slope = 0.085; // Conservative prior: each extra draft row adds ~8.5% latency.

    void reset_all() {
        for (int i = 0; i < 9; ++i) {
            step_sec[i] = 0.0;
            visits[i] = 0;
        }
    }

    void observe(int M, double seconds) {
        if (M < 1 || M > 8 || !(seconds > 0.0) || !std::isfinite(seconds)) return;
        if (visits[M] == 0) {
            step_sec[M] = seconds;
        } else {
            const double lr = (visits[M] < 8) ? 0.35 : 0.15;
            step_sec[M] = (1.0 - lr) * step_sec[M] + lr * seconds;
        }
        ++visits[M];
    }

    // Estimate step cost for batch size M in [1..8] using observed timings with monotone interpolation.
    double predict(int M) const {
        M = std::clamp(M, 1, 8);
        if (visits[M] > 0) return step_sec[M];
        // Interpolate/extrapolate from nearest measured neighbors.
        int lo = -1, hi = -1;
        for (int i = M - 1; i >= 1; --i) {
            if (visits[i] > 0) { lo = i; break; }
        }
        for (int i = M + 1; i <= 8; ++i) {
            if (visits[i] > 0) { hi = i; break; }
        }
        if (lo > 0 && hi > 0) {
            const double frac = double(M - lo) / double(hi - lo);
            return step_sec[lo] + frac * (step_sec[hi] - step_sec[lo]);
        }
        if (lo > 0) {
            const double scale = (1.0 + base_slope * double(M - 1)) / (1.0 + base_slope * double(lo - 1));
            return step_sec[lo] * scale;
        }
        if (hi > 0) {
            const double scale = (1.0 + base_slope * double(M - 1)) / (1.0 + base_slope * double(hi - 1));
            return step_sec[hi] * scale;
        }
        return 0.020 * (1.0 + base_slope * double(M - 1));
    }
};

struct DraftPolicy {
    CostLearner cost;
    double alpha = 0.65;       // Prompt-local conditional per-token acceptance probability.
    double ema_accept = 0.0;
    double ema_offer = 0.0;
    uint32_t prompt_rounds = 0;

    // Reset prompt-local acceptance state (preserve hardware CostLearner across prompts!).
    void reset_prompt() {
        alpha = 0.65;
        ema_accept = 0.0;
        ema_offer = 0.0;
        prompt_rounds = 0;
    }

    void reset_all() {
        cost.reset_all();
        reset_prompt();
    }

    void observe(int offered, int accepted, double total_seconds) {
        if (offered < 1 || offered > 7 || accepted < 0 || accepted > offered) return;
        cost.observe(offered + 1, total_seconds);
        // Truncated geometric MLE for per-position acceptance probability:
        // Total Bernoulli trials observed = accepted successes + (1 failure if accepted < offered).
        const double trials = double(accepted) + (accepted < offered ? 1.0 : 0.0);
        const double lr = (prompt_rounds < 3) ? 0.45 : 0.25;
        if (prompt_rounds == 0) {
            ema_accept = double(accepted);
            ema_offer = std::max(1.0, trials);
        } else {
            ema_accept = (1.0 - lr) * ema_accept + lr * double(accepted);
            ema_offer = (1.0 - lr) * ema_offer + lr * std::max(1.0, trials);
        }
        alpha = std::clamp(ema_accept / std::max(1e-6, ema_offer), 0.05, 0.96);
        ++prompt_rounds;
    }

    static double expected_tokens(int width, double a) {
        // E[emitted] = 1 + a + a^2 + ... + a^width
        double sum = 1.0;
        double p = a;
        for (int k = 1; k <= width; ++k) {
            sum += p;
            p *= a;
        }
        return sum;
    }

    // Choose throughput-optimal graph-friendly draft width in {4, requested}.
    // Never shrink during opening tokens (prompt_rounds < 4) or on moderate/high acceptance
    // (alpha >= 0.42), and re-probe full `requested` every 10 rounds so transitions from prose
    // into code/JSON immediately recover full draft throughput without CUDA-Graph fragmentation!
    int suggest_width(int requested) const {
        if (requested <= 4) return requested;
        if (prompt_rounds < 4) return requested;
        if ((prompt_rounds % 10u) == 0u) return requested; // Periodic full-width recovery probe
        if (alpha >= 0.42) return requested;
        const int cand = 4;
        const double rate_full = expected_tokens(requested, alpha) / std::max(1e-6, cost.predict(requested + 1));
        const double rate_cand = expected_tokens(cand, alpha) / std::max(1e-6, cost.predict(cand + 1));
        if (rate_cand > rate_full * 1.03) return cand;
        return requested;
    }
};

} // namespace spec
} // namespace wizza
