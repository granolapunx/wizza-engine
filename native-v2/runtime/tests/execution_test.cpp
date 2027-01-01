#include "../src/spec/rejection_sampler.hpp"
#include "../src/inference/suffix_index.hpp"
#include "../src/runtime/dispatch_policy.hpp"
#include "../include/wizza/execution.h"
#include "../src/inference/execution.hpp"
#include <cassert>
#include <thread>
#include <initializer_list>
#include <cstdio>

// No model weights required. Test the actual compiled execution code.
struct Model {
    int advances=0, last=0, bad=0;
};
static int predict(void*,int a,int n,int* out,float) {
    for(int i=0;i<n;++i) out[i]=a+i+1;
    return n;
}
static int verify(void* p,const int* t,int n,int* out) {
    for(int i=0;i<n;++i) out[i]=t[i]+1;
    return n-static_cast<Model*>(p)->bad;
}
static int commit(void* p,int n) {
    auto& m=*static_cast<Model*>(p);
    m.advances+=n;
    m.last=n;
    return 0;
}

int main() {
    const wz::spec::Philox zero(0,0,0,0);
    const uint32_t known[4]={0x6627e8d5u,0xe169c58du,0xbc57ac4cu,0x9b00dbd8u};
    for (int i=0;i<4;i++) assert(zero.v[i]==known[i]);
    assert(wz_propose_v2(0,0,1,1,1.,nullptr,nullptr,nullptr,nullptr)==WZ_INVALID);
    assert(wz_reject_v2(0,0,1,1,nullptr,nullptr,nullptr,0,nullptr,nullptr,nullptr)==WZ_INVALID);
    using Race=wizza::runtime::DispatchRace;
    Race race;
    for(int i=0;i<11;++i) {
        race.advance(true,0,100,100);
        assert(!race.measuring());
    }
    for(int i=0;i<18;++i) {
        race.advance(true,i*8,100,100);
        assert(race.measuring());
        assert(race.record(race.choice()==Race::Partial?9:12)==(i==17));
    }
    assert(race.settled() && race.choice()==Race::Partial);
    for(int i=0;i<47;++i) race.advance(true,8192,100,100);
    assert(race.settled());
    for(int i=0;i<12;++i) race.advance(true,8192,100,100);
    assert(race.measuring());
    for(int i=0;i<18;++i) race.record(race.choice()==Race::Prefix?5:6);
    assert(race.settled() && race.choice()==Race::Prefix);
    Model m;
    wz_dispatch ops{};
    ops.size=sizeof(ops); ops.version=1;
    assert(!wz_attach(WZ_NEMO,&m,&ops));
    ops.prefill=[](void*,const int*,int){return 17;};
    ops.step=[](void*,int t){return t+1;};
    ops.commit=commit;
    ops.verify=ops.lookup=verify;
    ops.adaptive=predict;
    int t[]={1,2,3,4}, best[4]={}, rows[40]={};
    double times[12]={};
    wz_report stats{};
    for(unsigned f : {WZ_QWEN4,WZ_FLASH_NEXT}) {
        auto s=wz_attach(f,&m,&ops);
        assert(s && wz_step(s,7)==WZ_STATE);
        assert(!wz_begin(s));
        std::thread stranger([&]{assert(wz_begin(s)==WZ_OWNER && wz_step(s,2)==WZ_OWNER);});
        stranger.join();
        assert(wz_detach(s)==WZ_STATE && wz_begin(s)==WZ_STATE);
        assert(wz_prefill(s,t,4)==17 && wz_step(s,8)==9);
        assert(wz_commit(s,1)==WZ_STATE);
        assert(wz_verify(s,t,4,best)==4);
        assert(wz_verify(s,t,4,best)==WZ_STATE && wz_step(s,1)==WZ_STATE);
        assert(wz_commit(s,5)==WZ_INVALID && wz_commit(s,0)==WZ_INVALID);
        assert(!wz_commit(s,2) && m.last==2);
        assert(wz_commit(s,1)==WZ_STATE);
        assert(wz_end(s,&stats,1)==WZ_INVALID);
        assert(!wz_end(s,&stats,sizeof(stats)) && stats.committed==2 && stats.discarded==2);
        assert(stats.stages[WZ_VERIFY].calls==1 && stats.stages[WZ_PREFILL].rows==4);
        assert(!wz_begin(s));
        int eos=4;
        assert(wz_greedy(s,1,7,1,nullptr,0,&eos,1,90,4,rows,times)==1);
        assert(rows[1]==2 && rows[2]==4 && rows[3]==2 && rows[4]==3 && m.last==3);
        int lookup[]={2,99,3};
        assert(wz_greedy(s,1,7,0,lookup,3,nullptr,0,7,3,rows,times)==1);
        assert(rows[1]==1 && rows[2]==3 && m.last==2);
        assert(wz_greedy(s,1,7,0,nullptr,0,nullptr,0,13,4,rows,times)==2);
        assert(rows[10]==4 && rows[11]==4 && rows[12]==14);
        assert(!wz_end(s,&stats,sizeof(stats)) && stats.sequence==2);
        assert(stats.committed==18 && !stats.violations && stats.stages[WZ_DRAFT].calls==3);
        assert(!wz_begin(s) && wz_verify(s,t,4,best)==4);
        assert(!wz_end(s,&stats,sizeof(stats)) && stats.abandoned==4 && !stats.committed);
        m.bad=1;
        assert(!wz_begin(s) && wz_verify(s,t,4,best)==WZ_RESULT);
        assert(wz_commit(s,1)==WZ_STATE);
        assert(!wz_end(s,&stats,sizeof(stats)) && stats.failures==1);
        m.bad=0;
        int sources[4]={};
        assert(!wz_begin(s) && !wz_sequence_reset(s));
        assert(wz_sequence(s,1,7,0,nullptr,0,13,4,rows,times,sources)==2);
        assert(rows[11]==4 && rows[12]==14 && !sources[0]);
        assert(wz_sequence(s,1,7,0,&eos,1,50,4,rows,times,sources)==1);
        assert(rows[1]==2 && rows[2]==4);
        std::thread interrupt([&]{wz_cancel(s);});
        interrupt.join();
        assert(!wz_sequence(s,1,7,0,nullptr,0,8,2,rows,times,sources));
        assert(!wz_end(s,&stats,sizeof(stats)) && stats.committed==16);
        assert(!wz_begin(s) && wz_sequence(s,1,7,0,nullptr,0,2,4,rows,times,sources)==1);
        assert(!wz_end(s,&stats,sizeof(stats)) && stats.committed==2);
        wz::SuffixIndex index;
        for(int j=0;j<21;++j) index.append(j%8);
        int next[7]={};
        assert(index.propose(7,next)==7 && next[0]==5 && next[6]==3);
        index.observe(1,7);
        assert(!index.propose(7,next));
        index.reset();
        assert(!index.propose(7,next));
        for(int j=0;j<16384;++j) index.append(j%8);
        assert(index.propose(7,next)==7);
        assert(!wz_detach(s));
    }
    ops.run=[](void*,int t,int h){return h?t+1:0;};
    ops.nemo_batch=[](void*,int*,int,int,int*,float*){return 0;};
    ops.muse_batch=[](void*,const int*,int,int,int*,float*){return 0;};
    for(unsigned f : {WZ_NEMO,WZ_MUSE}) {
        auto s=wz_attach(f,&m,&ops);
        assert(s && !wz_begin(s));
        if(f==WZ_MUSE) {
            s->muse_walk=[](void* model,int token,int n,float temp,const float* rng,int* out,int* ids,float* prob) {
                assert(model && token==10 && n==2);
                out[0]=11;
                if(temp>0) { ids[0]=12; prob[0]=rng[0]; }
                return 0;
            };
            float rng[2]={0.625f,0.25f}, prob[2]={};
            int out[2]={}, ids[2]={};
            assert(!wz_muse_propose_walk(s,10,2,0,nullptr,out,nullptr,nullptr) && out[0]==11);
            assert(!wz_muse_propose_walk(s,10,2,0.7f,rng,out,ids,prob));
            assert(ids[0]==12 && prob[0]==rng[0]);
        }
        assert(!wz_batch(s,t,4,f==WZ_MUSE?-1:0,nullptr,nullptr));
        assert(wz_run(s,10,1)==11 && wz_run(s,11,1)==12);
        assert(!wz_batch(s,t,4,1,best,nullptr) && !wz_commit(s,3));
        assert(!wz_end(s,&stats,sizeof(stats)) && stats.committed==3 && !stats.violations);
        if(f==WZ_MUSE) assert(stats.stages[WZ_DRAFT].calls==2);
        assert(stats.stages[WZ_PREFILL].rows==5 && stats.stages[WZ_DECODE].rows==1);
        assert(!wz_detach(s));
    }
    puts("[PASS] execution owner, four families, stop, prefix, partial batch, cancellation and fault isolation");
}
