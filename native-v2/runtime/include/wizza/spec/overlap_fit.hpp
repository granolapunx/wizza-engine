#pragma once
#include "wizza/spec/proposal_rows.hpp"
#include <algorithm>

namespace wizza::spec {
struct OverlapFit {
    static constexpr int K=7;
    inline static constexpr float grid[K]={1,.66f,.8f,.92f,1.12f,1.30f,1.6f};
    struct Row {
        double gain[K]{},base=0,current=0,oracle=0,coverage=0;
        int n=0,warm=0,updates=0;

        // Score all temperatures on a fixed support. Outside that support
        // q is zero, so the uncovered target mass contributes no overlap.
        bool ingest(const ProposalRow& r,const float* target,float& scale) {
            double mass=0,hit=0;
            for (int j=0;j<r.size;++j) {
                const double p=target[j];
                if (!(p>=0 && p<=1)) return false;
                mass+=p;
                hit+=std::min(p,r.prob[j]);
            }
            if (mass>1.0001) return false;
            ++n;
            coverage+=mass;
            current+=hit;
            if (r.size==1) {
                base+=hit;
                oracle+=hit;
                return false;
            }
            double best=0,neutral=0;
            for (int t=0;t<K;++t) {
                double score=hit;
                if (scale!=grid[t]) {
                    double z=0;
                    double weight[64];
                    const double inverse=double(scale)/grid[t];
                    for (int j=0;j<r.size;++j) z+=weight[j]=std::pow(r.prob[j],inverse);
                    score=0;
                    for (int j=0;j<r.size;++j) score+=std::min(double(target[j]),weight[j]/z);
                }
                if (!t) neutral=score;
                else gain[t]+=score-neutral;
                best=std::max(score,best);
            }
            base+=neutral;
            oracle+=best;
            if (++warm%96) return false;
            const double samples=std::min(warm,192);
            double floor=.001*samples;
            float choice=1;
            for (int t=1;t<K;++t) {
                const double offset=grid[t]-1.;
                const double value=gain[t]-.01*samples*offset*offset;
                if (value>floor) { choice=grid[t]; floor=value; }
                gain[t]*=.5;
            }
            if (choice==scale) return false;
            ++updates;
            scale=choice;
            return true;
        }
    } row[3];
    float scale[7]{1,1,1,1,1,1,1};
    bool observe(const int32_t* q,int pitch,int k,const float* target,int reached) {
        if (!q || !target || k<1 || k>64 || pitch<2*k) return false;
        bool updated=false;
        ProposalRow data;
        for (int i=0;i<std::min(3,reached);++i)
            if (data.read(q+size_t(i)*pitch,k,.0001,false))
                updated|=row[i].ingest(data,target+i*k,scale[i]);
        return updated;
    }
};
}
