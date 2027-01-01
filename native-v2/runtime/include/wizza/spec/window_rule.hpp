#pragma once
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>

namespace wizza::spec {
struct WindowRuleIn {
    bool use_mtp=false, draft_on=false, df2_active=false, spec_cost=false, first_window=false;
    int chain_rows=1, cap=1, start=1;
    double spec_min_p=0, draft_conf=0;
    const float* dprob=nullptr;
};
constexpr bool cost_window_applies(bool mtp,bool priced,bool flash,bool first) {
    return !first && !flash && mtp && priced;
}
constexpr bool mtp_q_applies(bool mtp,bool flash,bool stochastic,bool lookup,bool first,int width) {
    return width>=2 && stochastic && mtp && !(first || lookup || flash);
}
constexpr bool skip_draft_for_lookup(bool flash,int threshold,int count,int score) {
    return count>0 && flash && threshold>0 && score>=threshold;
}
inline int df2_lookup_skip_min(int fallback) {
    static const int threshold=[] {
        const auto* raw=std::getenv("WIZZA_DF2_LOOKUP_SKIP");
        if (!raw) return -1;
        int value=0;
        const auto end=raw+std::strlen(raw);
        const auto result=std::from_chars(raw,end,value);
        return result.ec==std::errc{} && result.ptr==end ? std::max(0,value) : -1;
    }();
    return threshold<0 ? fallback : threshold;
}
// Width includes the target row. Confidence only affects work scheduled,
// never the target distribution or acceptance test.
inline int choose_window(const WindowRuleIn& plan) {
    if (plan.cap<=1) return 1;
    if (plan.df2_active && plan.dprob && plan.draft_conf>0) {
        double reach=1;
        for (int width=1; width<plan.cap; ++width) {
            const float p=plan.dprob[width-1];
            if (!(p>=0 && p<=1)) return width;
            reach*=p;
            if (reach<plan.draft_conf) return width;
        }
        return plan.cap;
    }
    if (cost_window_applies(plan.use_mtp,plan.spec_cost,plan.df2_active,plan.first_window))
        return std::clamp(plan.chain_rows,1,plan.cap);
    if (!plan.draft_on || !plan.dprob || plan.spec_min_p<=0)
        return std::clamp(plan.start,1,plan.cap);
    const auto* begin=plan.dprob;
    const auto* end=std::find_if(begin,begin+plan.cap-1,[&](float p) {
        return !(p>=float(plan.spec_min_p) && p<=1);
    });
    return 1+int(end-begin);
}
}
