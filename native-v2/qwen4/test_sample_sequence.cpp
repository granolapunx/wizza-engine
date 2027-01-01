// CPU-only tests of the production loop with deterministic mock model calls.
// cl /std:c++17 /EHsc test_sample_sequence.cpp
#include <algorithm>
#include <memory>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include "../runtime/src/spec/chrono_suffix.hpp"
#include "../runtime/src/spec/rejection_sampler.hpp"
struct Qwen4Engine {
    int shortlist=20,selector_rows=0,h_argmax[8]{};
    bool verify_pending=false,need_full_logits=false;
    struct {int vocab_size=100000;} desc;
    struct {int n=0,cols=0,proposed[7],ids[7][16]; double q[7][16],accept[8],draw[8];
            float temperature,top_p,min_p;} sampling;
    struct { struct {
        struct {int ids[7][16];float scores[7][16];} *host=nullptr;
        struct {void note(int){}} bank;
    } gpu_selector;} drafter;
    std::unique_ptr<wizza::spec::ChronoSuffix> sample_history;
    int committed=0,verified=0,allow=7;
};
#define Q4_EXPORT
#include "qwen4_sample_window.inl"
int draft(void*,int token,int width,int *ids,float){
    for(int i=0;i<width;++i) ids[i]=token+i+1;
    return width;
}
int verify(void *owner,const int *ids,int n,int*){
    auto &e=*static_cast<Qwen4Engine*>(owner);
    assert(!e.verify_pending && e.sampling.n==n-1 && n>=2 && n<=8);
    ++e.verified;
    e.verify_pending=true;
    int accepted=std::min(e.allow,n-1);
    e.h_argmax[0]=accepted;
    e.h_argmax[1]=ids[accepted]+1;
    return n;
}
int commit(void *owner,int n){
    auto &e=*static_cast<Qwen4Engine*>(owner);
    assert(e.verify_pending && n>0 && n<=8);
    e.verify_pending=false;
    e.committed+=n;
    return 0;
}
int main(){
    Qwen4Engine e;
    int rows[40]{},sources[4]{},cases=0;
    double times[12]{};
    for(int width=1;width<=7;++width) for(int rounds=1;rounds<=4;++rounds)
    for(int available=2;available<=34;++available) for(int n=0;n<=width;++n) {
        e.sample_history=std::make_unique<wizza::spec::ChronoSuffix>(5,32,1024);
        e.verified=e.committed=0; e.allow=n;
        int stop=100+available/2;
        int got=q4_sample_sequence(&e,&e,draft,verify,verify,commit,42,1,100,width,1,0,
                    20,.6,.95,0,&stop,1,available,rounds,rows,times,sources);
        assert(got==e.verified && got<=rounds && got>0 && !e.verify_pending);
        assert(e.committed==std::min(rounds*(1+n),stop-100));
        assert(e.sample_history->size()==size_t(e.committed));
        assert(rows[10*(got-1)+2]==100+e.committed);
        ++cases;
    }
    // Request reset, history seeded by the prompt, lookup through verification.
    int prompt[]={95,96,97,98,99,100,101,102};
    assert(!q4_sample_begin(&e,prompt,8));
    for(int token=95;token<100;++token) assert(!q4_sample_direct(&e,token));
    assert(q4_sample_sequence(&e,&e,draft,verify,verify,commit,42,1,100,7,0,0,
            20,.6,.95,0,nullptr,0,8,1,rows,times,sources)==1);
    // History now includes the second 95..100, so seven candidates are
    // available. Target verification must still check every one.
    const int expected[]={101,102,95,96,97,98,99};
    assert(sources[0]==7 && rows[0]==7);
    assert(std::equal(expected,expected+7,rows+3));
    assert(!q4_sample_begin(&e,nullptr,0) && e.sample_history->size()==0);
    puts("PASS n-gram verified and committed");
    printf("PASS %d native stop/partial commit cases\n",cases);
}
