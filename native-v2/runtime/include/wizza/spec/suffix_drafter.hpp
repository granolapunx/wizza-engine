#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>

namespace wizza::spec {
// Increasing positions form immutable reverse chains. A speculative tail
// is a view, so rejection never requires rolling back an index mutation.
class SuffixDrafter {
    struct Index {
        std::vector<int32_t> tokens;
        std::vector<uint32_t> heads, previous, pairs, pair_previous, anchors;
        void init(size_t capacity, bool bigrams, bool long_keys);
        void push(int32_t id);
        void clear();
    };
    Index live_, prior_;
    int low_, high_, matched_ = 0;
    bool remember_;
public:
    static constexpr int WAYS = 8, BI_WAYS = 4;
    explicit SuffixDrafter(int minimum=3, int maximum=32, size_t capacity=524288);
    void reset();
    void append(const int32_t* data, size_t count);
    void append(int32_t id) { live_.push(id); }
    int propose_after(const int32_t* pending, int length, int limit, int32_t* output);
    int propose(int limit, int32_t* output) { return propose_after(nullptr,0,limit,output); }
    int last_match() const noexcept { return matched_; }
    size_t size() const noexcept { return live_.tokens.size(); }
    const std::vector<int32_t>& history() const noexcept { return live_.tokens; }
};
}
