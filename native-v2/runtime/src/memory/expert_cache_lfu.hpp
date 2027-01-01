#pragma once
// Wizza Native Runtime Core v5 — Per-Layer Budgeted Exact LFU + ForesightSwap + RouterLookahead
// 100% Wizza-owned clean-room C++17. Prevents shallow layers from starving deep layers,
// protects newly admitted experts against PCIe thrashing (ForesightSwap grace window),
// and predicts cross-layer companion experts (RouterLookahead) in O(1) per commit.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace wizza {
namespace core_v3 {

struct LayerBudgetLfu {
    int n_layers = 0;
    int n_experts = 0;
    size_t min_floor_per_layer = 0;
    std::vector<size_t> layer_resident;
    std::vector<uint64_t> layer_hits;
    std::vector<uint64_t> layer_misses;

    void init(int L, int E, size_t total_slots) {
        n_layers = L;
        n_experts = E;
        layer_resident.assign(size_t(std::max(1, L)), 0);
        layer_hits.assign(size_t(std::max(1, L)), 0);
        layer_misses.assign(size_t(std::max(1, L)), 0);
        // Reserve 35% of per-layer equal share as a starvation-protection floor!
        // E.g. 4373 slots / 48 layers = 91 avg -> floor = 31 slots/layer guaranteed.
        const size_t avg = (L > 0) ? (total_slots / size_t(L)) : 0;
        min_floor_per_layer = std::min(size_t(E), (avg * 35u) / 100u);
    }

    void reset_counts() {
        std::fill(layer_resident.begin(), layer_resident.end(), 0);
        std::fill(layer_hits.begin(), layer_hits.end(), 0);
        std::fill(layer_misses.begin(), layer_misses.end(), 0);
    }

    void on_insert(int flat_id) {
        if (n_experts <= 0) return;
        int l = flat_id / n_experts;
        if (l >= 0 && l < n_layers) ++layer_resident[l];
    }

    void on_evict(int flat_id) {
        if (n_experts <= 0) return;
        int l = flat_id / n_experts;
        if (l >= 0 && l < n_layers && layer_resident[l] > 0) --layer_resident[l];
    }

    bool is_protected(int flat_id) const {
        if (n_experts <= 0 || min_floor_per_layer == 0) return false;
        int l = flat_id / n_experts;
        return (l >= 0 && l < n_layers && layer_resident[l] <= min_floor_per_layer);
    }

    // Returns effective eviction priority score for a resident expert `flat_id`:
    // Protected layers (at or below floor) get a +4x frequency shield so we prefer evicting
    // over-represented layers first, while still allowing eviction if ALL slots are protected.
    uint32_t effective_freq(int flat_id, uint32_t raw_freq) const {
        if (is_protected(flat_id)) {
            uint64_t boosted = uint64_t(raw_freq) * 4ull + 16ull;
            return boosted > 0x7FFFFFFFull ? 0x7FFFFFFFu : uint32_t(boosted);
        }
        return raw_freq;
    }
};

// Core v5 ForesightSwap: anti-thrashing admission grace window + EWMA miss-rate hysteresis.
struct ForesightSwap {
    uint32_t step_clock = 0;
    double ewma_miss_rate = 0.25;
    std::vector<uint32_t> admit_step;

    void init(size_t total_exps) {
        step_clock = 0;
        ewma_miss_rate = 0.25;
        admit_step.assign(total_exps, 0);
    }

    void advance_step(uint64_t step_hits, uint64_t step_misses) {
        ++step_clock;
        const uint64_t tot = step_hits + step_misses;
        if (tot > 0) {
            const double mr = double(step_misses) / double(tot);
            ewma_miss_rate = 0.85 * ewma_miss_rate + 0.15 * mr;
        }
    }

    void note_admit(int flat_id) {
        if (flat_id >= 0 && size_t(flat_id) < admit_step.size()) {
            admit_step[size_t(flat_id)] = step_clock;
        }
    }

    uint32_t grace_window() const {
        // Fast adaptation during regime shifts (high miss rate), strong shield when stable.
        return (ewma_miss_rate > 0.35) ? 8u : 16u;
    }

    // Apply grace shield to a resident expert's effective eviction score.
    uint32_t shield_freq(int flat_id, uint32_t base_eff) const {
        if (flat_id < 0 || size_t(flat_id) >= admit_step.size()) return base_eff;
        const uint32_t age = step_clock - admit_step[size_t(flat_id)];
        if (admit_step[size_t(flat_id)] > 0 && age < grace_window()) {
            uint64_t boosted = uint64_t(base_eff) * 2ull + 8ull;
            return boosted > 0x7FFFFFFFull ? 0x7FFFFFFFu : uint32_t(boosted);
        }
        return base_eff;
    }
};

// Core v5 RouterLookahead: compact 4-byte/expert heavy-hitter cross-layer co-activation predictor.
// Learns `layer l, expert e -> strongest companion (layer l+1, next_exp)` from committed tokens
// and opportunistically queues cold companions into `commit_promos`.
struct RouterLookahead {
    struct Entry {
        uint16_t next_exp = 0xFFFFu;
        uint16_t conf = 0;
    };
    int n_layers = 0;
    int n_experts = 0;
    std::vector<Entry> table;

    void init(int L, int E) {
        n_layers = L;
        n_experts = E;
        table.assign(size_t(std::max(1, L)) * size_t(std::max(1, E)), Entry{});
    }

    void observe_pair(int l, int e_cur, int e_next) {
        if (l < 0 || l + 1 >= n_layers || e_cur < 0 || e_cur >= n_experts || e_next < 0 || e_next >= n_experts) return;
        Entry &en = table[size_t(l) * size_t(n_experts) + size_t(e_cur)];
        const uint16_t ne = uint16_t(e_next);
        if (en.next_exp == ne) {
            if (en.conf < 64) ++en.conf;
        } else if (en.conf == 0) {
            en.next_exp = ne;
            en.conf = 1;
        } else {
            --en.conf;
            if (en.conf == 0) {
                en.next_exp = ne;
                en.conf = 1;
            }
        }
    }

    // Returns predicted flat expert ID in layer `l+1` if confidence >= `min_conf`, else -1.
    int predict_next_flat(int flat_id, uint16_t min_conf = 4) const {
        if (n_experts <= 0 || flat_id < 0 || size_t(flat_id) >= table.size()) return -1;
        const int l = flat_id / n_experts;
        if (l + 1 >= n_layers) return -1;
        const Entry &en = table[size_t(flat_id)];
        if (en.conf < min_conf || en.next_exp >= uint16_t(n_experts)) return -1;
        return (l + 1) * n_experts + int(en.next_exp);
    }
};

} // namespace core_v3
} // namespace wizza
