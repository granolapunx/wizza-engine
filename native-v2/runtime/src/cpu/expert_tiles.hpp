#pragma once
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#if defined(__AVX2__) || (defined(_MSC_VER) && defined(_M_X64))
# include <immintrin.h>
#endif

namespace wizza::core_v3 {
// The owner publishes one range *before* the worker generation is released.
// Only the ticket is mutated until all workers finish the phase. Tickets are
// independent: intermediate groups contain 32 values with one quant scale,
// and output stripes own whole cache lines across every routed expert.
class alignas(64) ExpertTiles {
    std::atomic<int> ticket{0};
    int span=0, grain=1;
public:
    bool begin(int items, int workers, int max_grain) {
        if (workers<2 || items<workers*2) return false;
        span=items;
        grain=std::max(1, std::min(max_grain, items/(workers*4)));
        ticket.store(0,std::memory_order_relaxed);
        return true;
    }
    bool take(int& first,int& last) {
        first=ticket.fetch_add(grain,std::memory_order_relaxed);
        last=std::min(span,first+grain);
        return first<span;
    }
};

// Prefetch the next few cache lines in the same owned stripe. Never form
// an out-of-range address for an expert ending at a mapped shard boundary.
inline void prefetch_expert(const uint8_t *p, size_t remaining, size_t stride) {
#if defined(__AVX2__) || (defined(_MSC_VER) && defined(_M_X64))
    constexpr size_t ahead=2048;
    if (remaining<=ahead) return;
    const size_t end=std::min(remaining,ahead+stride);
    for (size_t b=ahead;b<end;b+=64)
        _mm_prefetch(reinterpret_cast<const char*>(p+b),_MM_HINT_T0);
#else
    (void)p; (void)remaining; (void)stride;
#endif
}
} // namespace wizza::core_v3
