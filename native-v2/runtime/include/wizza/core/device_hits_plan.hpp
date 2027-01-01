#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace wizza::core {
inline bool device_hits_env_on(const char* value) { return value && std::strtol(value,nullptr,10)!=0; }
inline bool route_tail_renorm_env_on(const char* value) { return device_hits_env_on(value); }

// Independent host reference. Build a stable permutation of the resident
// routes using a counting pass and a scatter pass. Preserve unused words.
inline void build_device_hits_plan(const int32_t* id,int n,int k,const int32_t* resident,int experts,
                                   uintptr_t base,const unsigned long long* offsets,long long stride,
                                   int32_t* plan,long long cap) {
    if (!plan || n<0 || cap<n || k<=0 || experts<1 || !resident || (n && !id)) return;
    std::vector<int> group(experts,-1);
    std::vector<int> ordered;
    std::vector<int> count;
    ordered.reserve(n);
    count.reserve(n);
    for (int j=0; j<n; ++j) {
        const int e=id[j];
        if (unsigned(e)>=unsigned(experts) || resident[e]<0) continue;
        if (group[e]<0) {
            group[e]=int(ordered.size());
            ordered.push_back(e);
            count.push_back(0);
        }
        ++count[group[e]];
    }
    int* starts=plan+4;
    int* rows=starts+cap+1;
    int* tokens=rows+cap;
    const auto addr=(6+3*cap)&~1LL;
    auto* ptr=reinterpret_cast<unsigned long long*>(plan+addr);
    int end=0;
    for (size_t i=0; i<ordered.size(); ++i) {
        const auto slot=resident[ordered[i]];
        ptr[i]=base+(offsets ? offsets[slot] : uint64_t(slot)*stride);
        starts[i]=end;
        end+=count[i];
        count[i]=starts[i];
    }
    for (int j=0; j<n; ++j) {
        const int e=id[j];
        if (unsigned(e)>=unsigned(experts) || group[e]<0) continue;
        const auto out=count[group[e]]++;
        rows[out]=j;
        tokens[out]=j/k;
    }
    plan[0]=int(ordered.size());
    plan[1]=starts[plan[0]]=plan[addr+4*cap]=end;
    plan[2]=0;
}

inline void renormalize_tail_skipped_weights(const int32_t* ids,float* weights,const int32_t* resident,
                                             int tokens,int k,int experts,int cutoff) {
    if (cutoff<=0 || cutoff>=k || tokens<=0 || experts<=0) return;
    std::vector<unsigned char> keep(experts,0);
    for (int t=0;t<tokens;++t) for (int r=0;r<cutoff;++r) {
        int e=ids[size_t(t)*k+r];
        if (unsigned(e)<unsigned(experts)) keep[e]=1;
    }
    for (int t=0;t<tokens;++t) {
        const auto offset=size_t(t)*k;
        auto* row=weights+offset;
        float total=0, retained=0;
        uint32_t mask=0;
        for (int r=0;r<k;++r) {
            const int e=ids[offset+r];
            total+=row[r];
            if (r<32 && unsigned(e)<unsigned(experts) && resident[e]<0 && !keep[e]) mask|=1u<<r;
            else retained+=row[r];
        }
        if (retained>0 && retained<total) {
            const float scale=total/retained;
            for (int r=0;r<k;++r) row[r]=(r<32 && (mask&(1u<<r))) ? 0.f : row[r]*scale;
        }
    }
}
}
