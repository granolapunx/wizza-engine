#include "../src/core/hypercore_v3.hpp"
#include "../src/program/wizza_budget.hpp"
#include "../src/program/wizza_verify_window.hpp"
#include "wizza/spec/df2_local_hint.hpp"
#include "wizza/spec/draft_calibration.hpp"
#include "wizza/spec/verified_tail.hpp"
#include "wizza/spec/depth_fit.hpp"
#include "wizza/spec/overlap_fit.hpp"
#include "wizza/spec/spec_start.hpp"
#include "wizza/core/tail_skip_default.hpp"
#include "wizza/program/draft_kv_plan.hpp"
#include "wizza/program/adapt_decay.hpp"
#include "wizza/program/bdone_drafts.hpp"
#include <cassert>
#include <random>

using namespace wizza;
int main() {
    std::mt19937 generator(8);
    int32_t ids[160];
    int64_t first[160];
    v3::Union<160> links;
    for (int experts:{256,512}) for (int k:{8,10}) for (int m=1;m<=16;++m) {
        for (int i=0;i<k*m;++i) ids[i]=int(generator()%(m%2 ? 8 : experts+1))-1;
        ids[0]=-1;
        ids[1]=experts-1;
        assert(links.build(ids,m*k,experts,first));
        for (int i=0;i<k*m;++i) {
            assert(first[i]==std::find(ids,ids+i,ids[i])-ids);
            assert(links.next[i]==std::find(ids+i+1,ids+m*k,ids[i])-ids);
        }
        ids[0]=experts;
        assert(!links.build(ids,m*k,experts,first));
    }
    v3::Transition hint;
    int route[2]={7,9}, res[512], out[3]{};
    std::fill_n(res,512,-1);
    for (int rep=0;rep<4;++rep) {
        for (int key:{7,71}) {
            const int proposed=hint.propose(key,res,512,out,0,2);
            assert(proposed==(rep>=3));
            hint.observe(route,2,res,512);
        }
    }
    assert(hint.hits==2 && hint.issued==2);
    res[7]=3;
    assert(!hint.propose(7,res,512,out,0,2));
    ExpertHistory cache;
    for (int i=0;i<4;++i) cache.observe(route,2,res,512);
    assert(cache.predict(res,512,out,2)==1 && out[0]==9);
    ExpertBudget pf;
    pf.active=true;
    for(int i=0;i<8;++i) pf.observe(3,0);
    assert(pf.top(3,8,8)==0 && pf.top(6,8,8)==8);
    DraftLookahead fit(.25,true);
    VerifyBudget mtp(.55,true);
    VerifyWindow width;
    float prob[7]={1,1,1,1,1,1,1};
    for(int i=0;i<128;++i) {
        const int n=1+i%8;
        mtp.observe(n,n-1,2+n*.2);
        fit.observe(n,n-1,2+n*.2);
        const int picked=width.select(8,n,prob);
        assert(picked>=1 && picked<=8);
        width.observe(picked,picked-1,2+picked*.2);
    }
    assert(width.rounds==128 && width.longer>0 && mtp.updates>0 && fit.updates>0);
    prob[3]=NAN;
    assert(width.select(8,2,prob)==2);
    width.observe(2,1,3);
    assert(width.rounds==128);
    spec::VerifiedTail tail;
    assert(tail.propose(2,8,prob)==4);
    tail.finish(3,2);
    assert(tail.judged==1 && tail.committed==1);
    spec::DraftCalibration calibration;
    spec::DepthFit depth;
    spec::OverlapFit overlap;
    int32_t q[4]={7,8};
    const float weights[2]={.8f,.2f};
    std::memcpy(q+2,weights,sizeof weights);
    int32_t target=8;
    for(int i=0;i<96;++i) {
        calibration.verified(q,4,2,&target,1);
        depth.observe(q,4,2,&target,1);
        overlap.observe(q,4,2,weights,1);
    }
    assert(calibration.updates==1 && calibration.scale>1);
    assert(depth.updates==2 && depth.scale[0]>1);
    assert(overlap.row[0].n==96 && overlap.scale[0]==1);
    q[2]=-1;
    overlap.observe(q,4,2,weights,1);
    assert(overlap.row[0].n==96);
    int32_t history[]={4,6,8,2,4,6};
    assert(spec::local_hint(history,6,8,10,out)==3 && out[0]==2 && out[2]==6);
    static_assert(spec::spec_loop_runs(0,0,1,false));
    static_assert(!spec::spec_loop_runs(-1,0,1,false));
    static_assert(core::tail_skip_rank_from_text("7junk")==0);
    static_assert(core::tail_skip_rank_from_text("7")==7);
    assert(program::bdone_drafts_text(5,8)==" drafts=5:5");
    assert(program::adapt_decay_checked(NAN,nullptr)==.7f);
    assert(!program::draft_kv::split_env_on("1x"));
    assert(program::draft_kv::plan(true,true,true,true).try_batched);
}
