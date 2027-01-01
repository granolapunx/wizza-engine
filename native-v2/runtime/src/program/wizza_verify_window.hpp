#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace wizza {
// The verifier runs on a discrete set of CUDA graphs. Each width gets its
// own latency estimate, so crossing a kernel boundary can change the cost.
// Per-phase state belongs to a single request, never to the global profile.
class VerifyWindow {
    struct Posterior {
        double exposure=0, success=0;
        void record(bool ok) {
            if (exposure>=64) { exposure*=.5; success*=.5; }
            exposure+=1;
            success+=ok;
        }
        double mean(float top) const {
            const double prior=.12+.875*double(top);
            return (success+8*prior)/(exposure+8);
        }
    };
    struct Timing {
        int samples=0;
        double latency=0;
        void add(double ms) {
            samples=std::min(32,samples+1);
            latency+=(ms-latency)/samples;
        }
    };
    std::array<Timing,9> graph{};
    std::array<std::array<Posterior,8>,7> depth{};
    std::array<unsigned,7> pending{};
    int selected=0;
    double relative_cost(int m) const {
        const double baseline=1+slope*(m-1);
        const auto& ref=graph[2];
        const auto& row=graph[m];
        if (ref.samples<8 || row.samples<4) return baseline;
        const double measured=row.latency/ref.latency*(1+slope);
        const double w=std::min(ref.samples,row.samples)/40.;
        return baseline+w*(std::clamp(measured,.70*baseline,1.4*baseline)-baseline);
    }
public:
    int rounds=0, compared=0, longer=0, shorter=0;
    double slope=.095;
    int select(int cap,int base,const float* top) {
        selected=0;
        if (!top || cap<2 || cap>8 || base<1 || base>cap) return base;
        double survival=1, tokens=1;
        std::array<double,9> rate{};
        rate[1]=1/relative_cost(1);
        for (int m=2;m<=cap;++m) {
            const auto i=m-2;
            const float p=top[i];
            if (!(p>=0 && p<=1)) return base;
            pending[i]=std::min(7u,unsigned(8*p));
            survival*=depth[i][pending[i]].mean(p);
            tokens+=survival;
            rate[m]=tokens/relative_cost(m);
        }
        // Require a material advantage over the configured proposal policy.
        selected=base;
        const int radius=rounds>=48 ? 2 : 1;
        for (int m=std::max(1,base-radius);m<=std::min(cap,base+radius);++m)
            if (rate[m]>rate[selected] && rate[m]>1.025*rate[base]) selected=m;
        ++compared;
        longer+=selected>base;
        shorter+=selected<base;
        return selected;
    }
    void observe(int m,int accepted,double ms) {
        const int trial=selected;
        selected=0;
        if (!trial || m!=trial || accepted<0 || accepted>=m) return;
        // After the first rejection the target never tested subsequent rows.
        const int known=std::min(m-1,accepted+1);
        for (int j=0;j<known;++j) depth[j][pending[j]].record(j<accepted);
        auto& cell=graph[m];
        if (!(ms>0 && ms<250) || (cell.samples>=6 && ms>3*cell.latency)) return;
        cell.add(ms);
        ++rounds;
        const auto& two=graph[2];
        if (rounds%16 || two.samples<8) return;
        for (int end=8;end>=4;--end) {
            if (graph[end].samples<8) continue;
            const double step=(graph[end].latency-two.latency)/(end-2);
            const double intercept=two.latency-step;
            if (intercept>0) slope+=.25*(std::clamp(step/intercept,.04,.24)-slope);
            break;
        }
    }
};
} // namespace wizza
