#include "wizza/core/adapt_async_default.hpp"
#include "wizza/core/rtx_capacity.hpp"
#include "wizza/core/batch_rows.hpp"
#include "wizza/spec/draft_source.hpp"
#include "wizza/spec/window_rule.hpp"
#include "wizza/prefill/cpu_routes.hpp"
#include <cassert>
#include <algorithm>
#include <array>
#include <random>
#include <limits>
#include <utility>

using namespace wizza::spec;

int main() {
    using namespace wizza::core;
    using Decision=AdaptAsyncSelf::Action;
    AdaptAsyncSelf policy({1,2,2,0,.1,1.0});
    for (int round=0;round<2;++round) {
        policy.arm();
        assert(!policy.kept());
        assert(policy.window(1.,0.,1)==Decision::None);
        assert(policy.window(3.,1.,1)==Decision::None);
        assert(policy.window(5.,2.,3)==Decision::ToAsync);
        assert(policy.measure_ms_per_token()==2.);
        assert(policy.window(2.,0.,1)==Decision::None);
        assert(policy.window(round?4.:1.,0.,1)==(round?Decision::ToBlocking:Decision::None));
        assert(policy.kept()==(round==0));
    }
    constexpr auto maxval=(std::numeric_limits<int64_t>::max)();
    constexpr uint64_t gib=1ULL<<30;
    static_assert(kv_grow_target(maxval-3,256,maxval)==maxval);
    static_assert(kv_grow_target(12,4,100)==12 && kv_grow_target(13,4,100)==16);
    static_assert(next_periodic_checkpoint(0,maxval,1)==maxval);
    static_assert(next_periodic_checkpoint(10,10,4)==14);
    static_assert(auto_cache_slots(4*gib,1*gib,1u<<20,1,256).slots==2816);
    static_assert(!auto_cache_slots(4*gib,gib,gib,3,256).late_priced);
    static_assert(auto_cache_slots(4*gib,gib,gib,3,maxval).slots==3);
    static_assert(low_vram_adapt_swaps(100,false,10,81)==16);
    static_assert(low_vram_adapt_swaps(100,false,10,80)==32);
    static_assert(low_vram_adapt_swaps(100,false,maxval,maxval)==100);
    static_assert(wddm_effective_reserve_mib(false,false,false,700,12*gib)==700);
    static_assert(wddm_effective_reserve_mib(true,false,false,700,12*gib)==960);
    static_assert(wddm_effective_reserve_mib(true,true,false,640,12*gib)==640);
    static_assert(dflash2_auto_cap(false,12,0,16*gib)==8);
    static_assert(dflash2_auto_cap(false,12,0,12*gib)==6);
    static_assert(mtp_draft_head_row_cap(0,2048,true)==1152);
    assert(low_vram_pin_slots(30,160,"nan")==0);
    int slots[]={65,65,3,4};
    int64_t pos[]={10,11,30,20};
    assert(!batch_rows_error(slots,4,pos,66,8,0,true,4));
    assert(batch_rows_error(slots,4,pos,66,8,INT32_MAX,true,4));
    slots[3]=65;
    assert(batch_rows_error(slots,4,pos,66,8,0,false,0));
    slots[3]=4;
    pos[0]=maxval;
    assert(batch_rows_error(slots,4,pos,66,8,0,false,0));
    int32_t out[64]{};
    SuffixDrafter d(3,64,256);
    int32_t input[]{1,2,3,4,5,6,1,2};
    d.append(input,8);
    int32_t tail[]{3,4};
    assert(d.propose_after(tail,2,2,out)==2 && out[0]==5 && out[1]==6);
    assert(d.size()==8 && d.last_match()==4);
    assert(!d.propose(32,out));
    d.append(3);
    assert(d.propose(3,out)==3 && out[0]==4 && out[2]==6);
    assert(d.propose_after(nullptr,1,1,out)==0 && d.last_match()==0);
    int score=0,source=-1;
    PromptLookupSource prompt(d);
    assert(propose_from_sources(prompt,nullptr,0,0,64,3,out,&score,&source)==6);
    assert(score==3 && source==0);
    assert(!propose_from_sources(prompt,nullptr,0,0,6,4,out,&score,&source));
    assert(score==0 && source==-1);
    d.reset();
    assert(!d.size() && !d.propose(1,out));

    WindowRuleIn w;
    w.df2_active=true;
    w.draft_on=true;
    w.cap=8;
    w.draft_conf=.25;
    float probs[]{.5f,.5f,.8f,.7f,.6f,.5f,.4f};
    w.dprob=probs;
    assert(choose_window(w)==3);
    probs[1]=std::numeric_limits<float>::quiet_NaN();
    assert(choose_window(w)==2);
    w.df2_active=false;
    w.spec_min_p=.1;
    assert(choose_window(w)==2);
    w.use_mtp=w.spec_cost=true;
    w.chain_rows=12;
    assert(choose_window(w)==8);
    assert(!mtp_q_applies(true,true,true,false,false,3));

    // Compare bucket admission to a sorted reference, including transient
    // expert blobs, budget boundaries and reuse of the same planner.
    std::mt19937 rng(1846);
    wizza::prefill::CpuRoutes planner;
    for (int rep=0; rep<1000; ++rep) {
        int experts=1+rng()%512, cap=rng()%513, budget=rng()%8192;
        planner.reset(experts);
        std::vector<std::pair<int,int>> order;
        for (int e=0; e<experts; ++e) {
            int n=rng()%288;
            planner.offer(e,n);
            if (n>0 && n<=256) order.emplace_back(n,e);
        }
        std::sort(order.begin(),order.end());
        std::vector<int> expected,actual;
        planner.take(cap,budget,[&](int id,int) {
            if (id%5==0) return false;
            actual.push_back(id);
            return true;
        });
        for (auto [rows,id] : order) {
            if (!cap || budget<rows) break;
            if (id%5==0) continue;
            expected.push_back(id);
            --cap;
            budget-=rows;
        }
        assert(expected==actual);
    }
    // Pending lookups never mutate committed history, even on hash collisions.
    d.reset();
    for (int i=0; i<20000; ++i) {
        d.append(int32_t(rng()%20));
        const auto n=d.size();
        const int k=d.propose_after(tail,2,16,out);
        assert(d.size()==n && k>=0 && k<=16);
        if (k) assert(d.last_match()>=3);
    }
}
