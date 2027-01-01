#pragma once
#include <cstdint>
namespace wizza::spec {
inline constexpr int64_t kSpecNotStarted=-1;
struct DecodeCursor {
    int64_t position, emitted, limit;
    bool stopped;
    constexpr int64_t remaining() const noexcept {
        if (stopped || position<0 || emitted<0 || limit<=emitted) return 0;
        return limit-emitted;
    }
};
constexpr bool spec_loop_runs(int64_t start,int64_t done,int64_t max_new,bool ended) {
    return DecodeCursor{start,done,max_new,ended}.remaining()!=0;
}
}
