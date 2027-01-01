#pragma once
#include "../spec/chrono_suffix.hpp"

namespace wz {
// Wizza Core v4: Full 512K Chrono-Suffix N-gram Drafter (8-way trigram + 4-way bigram +
// 32K cross-turn persistent memory + DFlash2 lookup chaining via `propose_after`).
class SuffixIndex {
    wizza::spec::ChronoSuffix inner_{3, 32, 1u << 19};
public:
    void reset() { inner_.reset(); }
    void reset_all() { inner_.reset_all(); }
    void append(int token) { inner_.append(token); }
    void append(const int *tokens, size_t n) { inner_.append(tokens, n); }
    int propose(int width, int *out) { return inner_.propose(width, out); }
    int propose_after(const int *extra, int n_extra, int width, int *out) {
        return inner_.propose_after(extra, n_extra, width, out);
    }
    void observe(int matched, int proposed) { inner_.observe(matched, proposed); }
    int last_match() const { return inner_.last_match(); }
    size_t size() const { return inner_.size(); }
};
} // namespace wz
