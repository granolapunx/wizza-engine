#pragma once
#include <cstdint>
#include <cmath>
#include <cstring>
#include <algorithm>

namespace wizza::spec {
#if defined(__CUDACC__)
#define WIZZA_RANK_HD __host__ __device__
#else
#define WIZZA_RANK_HD
#endif

// Shared by the CUDA selector and its CPU feedback step. No transfers between
// requests. A direct mapped collision is a miss, never another token's score.
struct RankState {
    static constexpr int Rows=3, K=32, Slots=8192;
    struct Item { uint64_t key; float value, energy; };
    struct Candidate { int id; float pair, correction, original; };
    Item unigram[Slots], transition[Slots];
    Candidate seen[Rows][K];
    int predecessor[Rows];
    float gain[Rows];
    int active;
    WIZZA_RANK_HD static uint64_t key(int prev, int id) {
        return (uint64_t(uint32_t(prev)+1u)<<32) | (uint32_t(id)+1u);
    }
    WIZZA_RANK_HD static unsigned bucket(uint64_t k) {
        uint32_t x=uint32_t(k)*0x9e3779b1u ^ uint32_t(k>>32)*0x85ebca6bu;
        return (x^(x>>16))&(Slots-1);
    }
    WIZZA_RANK_HD static float bias(const Item* a,uint64_t k) {
        const auto& e=a[bucket(k)];
        return e.key==k ? e.value : 0.f;
    }
    WIZZA_RANK_HD float score(int depth,int prev,int id,float pair) const {
        const float z=bias(unigram,key(-1,id))+bias(transition,key(prev,id))+gain[depth]*pair;
        return z>1.5f ? 1.5f : (z< -1.5f ? -1.5f : z);
    }
};
#undef WIZZA_RANK_HD

struct RankFit {
    struct Row {
        double neutral=0,adapted=0,head_before=0,head_after=0;
        double gradient=0;
        int count=0, changed=0, informative=0;
    } rows[RankState::Rows];
    static void learn(RankState::Item* table,uint64_t key,float g,float lr) {
        if (std::abs(g)<1.e-5f) return;
        auto& e=table[RankState::bucket(key)];
        if (e.key!=key) e={key,0.f,0.f};
        e.energy=.96f*e.energy+g*g;
        e.value=std::clamp(.975f*e.value+lr*g/std::sqrt(.8f+e.energy),-.85f,.85f);
    }

    // Rows after the first rejection are censored. p comes from the verifier's
    // normalized target and q is exactly the distribution offered to it.
    void observe(RankState* state,const int32_t* q,int stride,int entries,
                 const float* p,const int32_t* context,int reached) {
        if (!state || !state->active || !p || !q || !context || entries<1 || entries>64 || stride<2*entries) return;
        for (int i=0;i<std::min(reached,RankState::Rows);++i) {
            if (state->predecessor[i]!=context[i]) continue;
            const auto* ids=q+i*stride;
            const auto* dist=p+i*entries;
            const auto* features=state->seen[i];
            float cur[RankState::K],cover=0,z=0,bz=0;
            int n=0,top=0;
            for (;n<entries && ids[n]>=0;++n) {
                if (n>=RankState::K || features[n].id!=ids[n]) { n=0; break; }
                float prob;
                std::memcpy(&prob,ids+entries+n,4);
                const float old=features[n].original;
                if (!(prob>=0 && prob<=1 && old>=0 && old<=1 && dist[n]>=0 && dist[n]<=1)
                    || !std::isfinite(features[n].pair)) { n=0; break; }
                cover+=dist[n]; z+=prob; bz+=old;
                cur[n]=prob;
                if (prob>cur[top]) top=n;
            }
            if (!n || std::abs(z-1)>.0001 || std::abs(bz-1)>.0001 || cover>1.0001f) continue;
            auto& r=rows[i];
            ++r.count;
            r.changed+=top!=0;
            r.head_before+=dist[0]; r.head_after+=dist[top];
            double step=0;
            for (int j=0;j<n;++j) {
                r.neutral+=std::min(features[j].original,dist[j]);
                r.adapted+=std::min(cur[j],dist[j]);
                // Account for mass outside the shortlist. Gradient sums to
                // zero even if most of the target distribution is absent.
                const float residual=dist[j]-cur[j]*cover;
                step+=residual*features[j].pair;
                learn(state->unigram,RankState::key(-1,ids[j]),residual,.11f);
                learn(state->transition,RankState::key(context[i],ids[j]),residual,.40f);
            }
            if (n>1 && cover>.01f) {
                r.gradient+=std::clamp(step,-1.,1.);
                if (++r.informative%48==0) {
                    state->gain[i]=std::clamp(float(.9*state->gain[i]+.7*r.gradient/48),-.5f,.5f);
                    r.gradient=0;
                }
            }
        }
    }
};
}  // namespace wizza::spec
