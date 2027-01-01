#pragma once
#include <array>
#include <algorithm>
#include <cstdint>
#include <vector>

namespace wizza::prefill {
// Counting buckets for short expert groups. Each list preserves ascending
// expert IDs. The owning thread reuses storage across layers and requests.
class CpuRoutes {
    static constexpr int limit = 256;
    std::array<int,limit+1> first_, last_;
    std::vector<int> next_;
    int lo_, hi_;
public:
    void reset(int experts) {
        if (int(next_.size()) < experts) next_.resize(experts);
        first_.fill(-1);
        lo_ = limit+1;
        hi_ = 0;
    }
    void offer(int expert, int rows) {
        if (rows <= 0 || rows > limit || unsigned(expert) >= next_.size()) return;
        if (first_[rows] == -1) first_[rows] = expert;
        else next_[last_[rows]] = expert;
        last_[rows] = expert;
        next_[expert] = -1;
        lo_ = std::min(lo_,rows);
        hi_ = std::max(hi_,rows);
    }
    // A transient or absent blob does not consume a CPU slot.
    template<class Admit>
    void take(int64_t slots, int64_t budget, Admit admit) const {
        for (int rows=lo_; rows<=hi_ && slots>0 && budget>=rows; ++rows) {
            for (int id=first_[rows]; id>=0; id=next_[id]) {
                if (!admit(id,rows)) continue;
                budget -= rows;
                if (!--slots || budget<rows) return;
            }
        }
    }
};
}
