#pragma once
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace wizza::runtime {
// A flush observes immutable counts. Candidates arrive hottest first. An
// admitted expert cannot be a victim later in this same flush.
class Victims {
    using Entry=std::pair<uint32_t,int>;
    std::vector<Entry> queues[2];
    static bool colder(const Entry &a,const Entry &b) { return a>b; }
public:
    void reset() {
        for(auto &q:queues) q.clear();
    }
    void add(int slot,uint32_t count,bool fits_small) {
        queues[fits_small].emplace_back(count,slot);
    }
    void ready() {
        for(auto &q:queues) std::make_heap(q.begin(),q.end(),colder);
    }
    int admit(uint32_t score,bool fits_small) {
        auto &q=queues[fits_small && !queues[1].empty() &&
                       (queues[0].empty() || queues[1].front().first<=queues[0].front().first)];
        if(q.empty()) return -1;
        auto f=q.front().first;
        if(score<=f || score-f<2u+f/12u) return -1;
        int slot=q.front().second;
        std::pop_heap(q.begin(),q.end(),colder);
        q.pop_back();
        return slot;
    }
};
}
