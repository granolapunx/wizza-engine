#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdint>

namespace wizza {
inline bool enabled(const char* key) {
    auto* setting=std::getenv(key);
    return setting && setting[0]=='1';
}
namespace traffic {
struct Average {
    double time=0, delivered=0;
    int samples=0;
    void push(double ms,int tokens) {
        const double denominator=std::min(32,++samples);
        time+=(ms-time)/denominator;
        delivered+=(tokens-delivered)/denominator;
    }
};
inline bool valid(int m,int accepted,double duration) {
    return m>=1 && m<=8 && accepted>=0 && accepted<m && duration>0 && duration<250;
}
}

// Non-DFlash MTP. Adjust the next proposal floor from completed one- and
// two-row observations. Neither proposed IDs nor unjudged rows enter this fit.
class VerifyBudget {
    traffic::Average pair[2]{};
public:
    float floor;
    bool active;
    int rounds=0,updates=0;
    VerifyBudget(float proposal,bool enable):floor(proposal),active(enable && proposal>0 && proposal<1) {}
    void observe(int m,int accepted,double elapsed) {
        if (!active || !traffic::valid(m,accepted,elapsed) || elapsed>=100) return;
        if (m<=2) pair[m-1].push(elapsed,accepted+1);
        if (++rounds%12 || std::min(pair[0].samples,pair[1].samples)<4) return;
        const double cost=pair[1].time/pair[0].time;
        const double balance=cost-pair[1].delivered;
        const double goal=std::clamp(.58+.3*balance,.44,.78);
        floor=float(floor+.25*(goal-floor));
        ++updates;
    }
};

// Fit latency using the observed endpoints of the active width range.
// Weight the resulting marginal cost by the delivered throughput. Keep
// separate samples for thinking and answer generation in the caller.
class DraftLookahead {
    std::array<traffic::Average,9> by_width{};
    traffic::Average all;
public:
    double initial,threshold;
    int rounds=0,updates=0;
    bool active;
    DraftLookahead(double start,bool enable):initial(start),threshold(start),
        active(enable && start>=.1 && start<=.8) {}
    void observe(int m,int accepted,double ms) {
        if (!active || !traffic::valid(m,accepted,ms)) return;
        auto& timing=by_width[m];
        if (timing.samples>=6 && ms>3*timing.time) return;
        timing.push(ms,accepted+1);
        all.push(ms,accepted+1);
        if (++rounds<32 || rounds%16) return;
        int first=1,last=8;
        while (first<8 && by_width[first].samples<4) ++first;
        while (last>1 && by_width[last].samples<4) --last;
        if (last<=first) return;
        const double slope=(by_width[last].time-by_width[first].time)/(last-first);
        if (slope<=0) return;
        const double next=std::clamp(slope*all.delivered/all.time,
            std::max(.12,initial*.65),std::min(.85,initial*1.4));
        threshold+=(next-threshold)*.25;
        ++updates;
    }
};

// Two hints per layer. Account for each cold expert once per window even
// if it serves many tokens. The actual routing plan remains authoritative.
class ExpertHistory {
    struct Entry { int id=-1,heat=0; };
    std::array<Entry,12> hot{};
    int last[2]{},count=0,trust=4;
public:
    int64_t hits=0,trials=0;
    void observe(const int32_t* ids,int n,const int32_t* res,int experts) {
        if (!ids || !res || n<0 || experts<1) { count=0; return; }
        for (int i=0;i<count;++i) {
            const bool useful=last[i]<experts && res[last[i]]<0 &&
                std::find(ids,ids+n,last[i])!=ids+n;
            hits+=useful;
            ++trials;
            trust=std::clamp(trust+(useful?3:-1),0,12);
        }
        count=0;
        for (auto& x:hot) x.heat=std::max(0,x.heat-2);
        uint64_t used[8]{};
        for (int j=0;j<n;++j) {
            int id=ids[j];
            if (id<0 || id>=experts || res[id]>=0) continue;
            if (id<512) {
                const uint64_t mask=uint64_t(1)<<(id%64);
                if (used[id/64]&mask) continue;
                used[id/64]|=mask;
            }
            auto* victim=&hot[0];
            for (auto& x:hot) {
                if (x.id==id) { victim=&x; break; }
                if (x.heat<victim->heat) victim=&x;
            }
            *victim={id,victim->id==id ? std::min(14,victim->heat+4) : 3};
        }
    }
    int predict(const int32_t* res,int experts,int* dst,int cap) {
        count=0;
        if (!res || !dst || cap<1) return 0;
        Entry best[2]{};
        for (auto candidate:hot) {
            if (candidate.id<0 || candidate.id>=experts || candidate.heat<=(trust<4?7:3) ||
                res[candidate.id]>=0) continue;
            if (candidate.heat>best[0].heat) { best[1]=best[0]; best[0]=candidate; }
            else if (candidate.heat>best[1].heat) best[1]=candidate;
        }
        while (count<std::min(2,cap) && best[count].id>=0) {
            dst[count]=last[count]=best[count].id;
            ++count;
        }
        return count;
    }
};

class ExpertBudget {
    struct Pressure {
        double mean=0;
        int samples=0;
    };
    std::array<Pressure,128> state{};
public:
    bool active=false;
    int64_t issued=0,skipped=0,candidates=0;
    void observe(int64_t layer,int64_t misses) {
        if (!active || uint64_t(layer)>=state.size() || misses<0) return;
        auto& x=state[size_t(layer)];
        x.samples=std::min(12,x.samples+1);
        x.mean+=(double(misses)-x.mean)/x.samples;
    }
    int top(int64_t next,int width,int available) {
        if (!active || uint64_t(next)>=state.size() || available<1) return available;
        const auto& x=state[size_t(next)];
        int limit=available;
        if (x.samples>=6) {
            const double demand=std::ceil(.78*x.mean)+(width>=4);
            limit=x.mean<.15 ? 0 : int(std::min(double(available),demand));
        }
        issued+=limit>0;
        skipped+=limit==0;
        candidates+=limit;
        return limit;
    }
};
}
