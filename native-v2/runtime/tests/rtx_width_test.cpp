#include "wizza/prefill/rtx_staging.hpp"
#include "wizza/core/rtx_guard.hpp"
#include "wizza/core/host_routes.hpp"
#include "wizza/core/lookup_default.hpp"
#include "wizza/kernels/cpu/dep_rows.hpp"
#include "wizza/kernels/window_limits.hpp"
#include "wizza/spec/draft_policy.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <random>

using wizza::core::VerifyWidths;
using wizza::kernels::target_groups;
static_assert(VerifyWidths::plan(8,8,16,16).target==16);
static_assert(VerifyWidths::plan(8,8,16,12).target==12);
static_assert(VerifyWidths::plan(8,8,16,8).target==8);
static_assert(VerifyWidths::plan(16,8,16,16).neural==8);
static_assert(VerifyWidths::plan(16,4,16,16).neural==4);
static_assert(target_groups(16,false,false)==1 && target_groups(12,false,false)==1);
static_assert(target_groups(16,true,false)==2 && target_groups(12,true,true)==1);

int main() {
    using namespace wizza::prefill;
    using wizza::core::watchdog_seconds;
    bool bad=false;
    assert(watchdog_seconds("604800",1,&bad)==604800 && !bad);
    assert(watchdog_seconds("\t+15",1,&bad)==15 && !bad);
    assert(watchdog_seconds("604801",1,&bad)==1 && bad);
    assert(watchdog_seconds("123x",1,&bad)==1 && bad);
    std::vector<int32_t> slots{1,4,6,4,3,8,-1,7};
    std::vector<std::pair<int32_t,int32_t>> removed;
    assert(wizza::core::evict_slots_past(slots,4,1,INT64_MAX,2,removed)==4);
    assert(slots[1]==4 && slots[2]==wizza::core::kNotResident && slots[4]==3);
    assert(wizza::core::evict_slots_past(slots,4,INT64_MAX-1,INT64_MAX,10,removed)==0);
    static_assert(fp16_buf_tokens(4000,true,1536)==1535);
    static_assert(fp16_buf_tokens(4000,true,INT64_MIN)==0);
    static_assert(!share_layer_keeps_own_kernels(true,"0",1));
    static_assert(staged_fo_decide("auto",true));
    assert(warm_gemm_wanted({"89:x","89:y"},nullptr));
    assert(!warm_gemm_wanted({"86","89"},nullptr));
    using wizza::spec::DraftPolicy;
    std::mt19937 rng(144);
    wizza::core::HostRoutes routes;
    int32_t kinds[256];
    for(int t=1;t<=16;++t) for(int k=1;k<=16;++k) for(int r=0;r<32;++r) {
        int count=0,hits=0;
        uint32_t mask=0;
        bool missing=false;
        for(int i=0;i<t*k;++i) {
            kinds[i]=r<3 ? -r : -int(rng()%3);
            if (kinds[i]==-1) mask|=1u<<(i/k);
            if (kinds[i]==-2) missing=true;
        }
        routes.collect(kinds,t,k);
        for(int i=0;i<t*k;++i) {
            if (!kinds[i]) { ++hits; continue; }
            auto item=routes.pending[count++];
            assert(item.entry==i && item.token==i/k);
        }
        assert(routes.hits==hits && routes.zeros==missing && routes.tokens==mask && routes.count==count);
    }
    std::puts("Host expert ownership passed 8192 windows");
    struct Job { int nt; };
    std::array<Job,96> jobs{};
    wizza::kernels::cpu::DepRows<96> index;
    for(int n=1;n<=96;++n) for(int r=1;r<=12;++r) {
        for(auto& job:jobs) job.nt=1+int(rng()%16);
        assert(index.make(jobs.data(),n,r,1024,2560));
        for(int rows:{1024,2560}) {
            int next=0;
            for(int e=0;e<n;++e) {
                int row=0;
                for(int j=0;j<index.tasks(e);++j) {
                    const auto part=index.range(next++,rows);
                    assert(part.expert==e && part.first==row && part.last>row && part.last%16==0);
                    row=part.last;
                }
                assert(row==rows);
            }
            assert(next==n*r && index.range(next,rows).expert==-1);
        }
    }
    assert(!index.make(jobs.data(),97,1,256,256));
    assert(!index.make(jobs.data(),2,100,256,256));
    std::puts("CPU row coverage passed 2304 partitions");
    for(int width:{8,12,16}) {
        DraftPolicy policy(width);
        constexpr unsigned sizes=0x1feu|(1u<<12)|(1u<<16);
        policy.set_sizes(sizes);
        if (width==16) {
            const auto exact=policy.choose(4,15,32);
            assert(exact.lookup && exact.t==16);
            policy.disable(16);
            assert(policy.choose(4,15,32).t<=12);
            policy.set_sizes(sizes);
        }
        for(int i=0;i<5000;++i) {
            const int base=1+rng()%8, avail=rng()%18, match=rng()%33;
            const auto pk=policy.choose(base,avail,match);
            assert(pk.t>=1 && pk.t<=width && (sizes&(1u<<pk.t)));
            assert(!pk.lookup || (pk.t<=1+avail && pk.t>1));
            const int extra=policy.chain(base,.93,avail,match);
            assert(extra>=0 && extra<=avail && base+extra<=width && (sizes&(1u<<(base+extra))));
            assert(policy.chain(base,0.,avail,match)==0);
            policy.observe_committed(pk.lookup,pk.t,int(rng()%pk.t),match);
        }
    }
    std::puts("Wizza continuation eligibility passed 15000 windows");
}
