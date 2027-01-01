#pragma once
#include <cmath>
#include <cstdint>

namespace wz::spec {
// Philox4x32-10. A verification round is identified by its anchor position.
// Never key a row by output position alone: after a rejection that position
// can reappear in another window. Partition proposal, accept, residual and
// bonus random numbers even if the runtime changes the draft width.
struct Philox {
    uint32_t v[4];
    Philox(uint64_t seed,uint64_t anchor,uint32_t row,uint32_t stream) {
        uint32_t a=uint32_t(anchor), b=uint32_t(anchor>>32), c=row, d=stream;
        uint32_t x=uint32_t(seed),y=uint32_t(seed>>32);
        for(int r=0;r<10;r++) {
            uint64_t p=0xd2511f53ull*a, q=0xcd9e8d57ull*c;
            a=uint32_t(q>>32)^b^x; b=uint32_t(q);
            c=uint32_t(p>>32)^d^y; d=uint32_t(p);
            x+=0x9e3779b9u; y+=0xbb67ae85u;
        }
        v[0]=a;v[1]=b;v[2]=c;v[3]=d;
    }
    double u() const {
        return double((uint64_t(v[0])<<21)|(v[1]>>11))/9007199254740992.;
    }
};

inline int choose(const int* ids,const double* weights,int count,double sum,double u) {
    double goal=u*sum;
    int last=-1;
    for(int j=0;j<count;j++) if(weights[j]>0) {
        last=ids[j];
        goal-=weights[j];
        if(goal<0.) return last;
    }
    return last;
}

// The packed shortlist can contain repeated ids. Sample the actual row,
// then sum all entries for each candidate during the acceptance test.
inline bool draft(const int* ids,const float* logits,int count,double temperature,
                  double u,double* q,int &token) {
    if(count<1 || count>16 || !std::isfinite(temperature) || !(temperature>0)) return false;
    double peak=logits[0], sum=0;
    for(int j=0;j<count;j++) {
        if(!std::isfinite(logits[j]) || ids[j]<0) return false;
        if(logits[j]>peak) peak=logits[j];
    }
    for(int j=0;j<count;j++) {
        q[j]=std::exp((double(logits[j])-peak)/temperature);
        sum+=q[j];
    }
    for(int j=0;j<count;j++) q[j]/=sum;
    token=choose(ids,q,count,1.,u);
    return token>=0;
}

// Input p is the actual post-penalty, post-filter target. q may be a
// point mass. Never redistribute missing draft mass over the target ids.
inline int decide(const int* ids,const float* probs,int k,int proposed,
                  const int* qids,const double* q,int n,double coin,double draw,
                  int& token) {
    if(k<1 || k>64 || n<0 || n>16) return -1;
    double residual[64], total=0, accept=0, remaining=0;
    for(int j=0;j<k;j++) {
        if(!std::isfinite(probs[j]) || probs[j]<0 || ids[j]<0) return -1;
        total+=probs[j];
    }
    if(!(total>0.)) return -1;
    for(int j=0;j<k;j++) {
        const double mass=double(probs[j])/total;
        double proposal=0.;
        if(n) {
            for(int r=0;r<n;r++) if(qids[r]==ids[j]) proposal+=q[r];
        } else if(proposed==ids[j]) proposal=1.;
        if(ids[j]==proposed && proposal>0.) accept=mass/proposal;
        residual[j]=mass>proposal?mass-proposal:0.;
        remaining+=residual[j];
    }
    if(coin<accept) { token=proposed; return 1; }
    if(!(remaining>0.)) return -1;
    token=choose(ids,residual,k,remaining,draw);
    return token>=0?0:-1;
}
}
