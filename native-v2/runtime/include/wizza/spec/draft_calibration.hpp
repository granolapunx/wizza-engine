#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace wizza::spec {
struct DraftCalibration {
    static constexpr int batch=96;
    int used=0,updates=0;
    float scale=1;
    double predicted=0,actual=0;
    void observe(float p,bool match) {
        if (!(p>0 && p<.999f)) return;
        predicted+=p;
        actual+=match;
        if (++used%batch!=0) return;
        const double gap=(predicted-actual)/batch;
        const double nudge=std::abs(gap)<.025 ? 0 : std::clamp(.65*gap,-.05,.05);
        const double shrink=1+.85*(double(scale)-1);
        scale=static_cast<float>(std::clamp(shrink+nudge,.82,1.16));
        ++updates;
        predicted=actual=0;
    }
    // Packed proposal rows store token IDs followed by FP32 bit patterns.
    // Callers pass only verified rows including the first replacement.
    void verified(const int32_t* base,int pitch,int entries,const int32_t* truth,int n) {
        if (!truth || !base || n<1 || n>7 || entries<1 || pitch/2<entries) return;
        static_assert(sizeof(float)==sizeof(int32_t));
        if (size_t(pitch)>std::numeric_limits<size_t>::max()/sizeof(int32_t)/size_t(n)) return;
        for (int i=0;i<n;++i) {
            const auto* q=base+size_t(i)*pitch;
            if (q[0]<0 || truth[i]<0) continue;
            float p;
            std::memcpy(&p,q+entries,sizeof p);
            observe(p,truth[i]==q[0]);
        }
    }
};
}
