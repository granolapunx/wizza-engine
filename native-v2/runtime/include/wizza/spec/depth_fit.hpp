#pragma once
#include "wizza/spec/proposal_rows.hpp"
#include <algorithm>

namespace wizza::spec {
class DepthFit {
    struct Batch {
        int samples=0;
        double sum=0;
        bool train(const ProposalRow& r,const int32_t* ids,int truth,float& factor) {
            if (truth<0 || r.size<2) return false;
            double average=0, observed=0;
            bool found=false;
            for (int i=0;i<r.size;++i) {
                const double logp=std::log(r.prob[i]);
                average+=r.prob[i]*logp;
                if (ids[i]==truth) { observed=logp; found=true; }
            }
            sum+=found ? std::clamp(average/r.mass-observed,-1.,1.) : 1.;
            if (++samples<48) return false;
            const double next=std::pow(double(factor),.86)*std::exp(.36*sum/samples);
            factor=float(std::clamp(next,.82,1.18));
            *this=Batch{};
            return true;
        }
    };
    Batch stats[7]{};
public:
    int updates=0;
    float scale[7]{1,1,1,1,1,1,1};
    void observe(const int32_t* q,int pitch,int k,const int32_t* target,int n) {
        if (!q || !target || n<1 || n>7 || k<2 || k>64 || pitch<2*k) return;
        ProposalRow data;
        for (int i=0;i<n;++i) {
            const auto* ids=q+size_t(i)*pitch;
            if (data.read(ids,k,.001,true)) updates+=stats[i].train(data,ids,target[i],scale[i]);
        }
    }
};
}
