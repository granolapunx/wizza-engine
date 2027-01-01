// Bounded host-only checks for the CPU expert path. Run after compiling with nvcc.
// Timings use seeded quantized tensors and are not end-to-end decode rates.
#include "qwen4_cpu_moe.hpp"
#include <cstdio>
#include <random>
#include <cassert>
using namespace wizza::qwen4;
using Clock=std::chrono::steady_clock;
static unsigned bytes_per(int ty) {
    return ty==17?74:ty==23?136:ty==42?72:ty==12?144:ty==13?176:ty==16?66:ty==22?82:0;
}
static FILE *weights=nullptr;
static void exercise(int gate, int down, int H, int ffn, int M, int count, FILE* dump) {
    std::mt19937 rand(38471);
    auto matrix = [&](int t) {
        unsigned b = bytes_per(t);
        std::vector<uint8_t> w(size_t(count)*ffn*H/256*b);
        if(weights) {
            if(fread(w.data(),1,w.size(),weights)!=w.size()) abort();
            return w;
        }
        for(auto& v:w) v=rand()&255;
        for(size_t i=0;i<w.size();i+=t==42?18:b){
            w[i]=rand()&255;w[i+1]=t==42?0x22:0x0c;
        }
        return w;
    };
    auto wg=matrix(gate),wu=matrix(gate),wd=matrix(down);
    std::vector<float> x(M*H), y(M*H), ref;
    for(auto& v:x) v=(int(rand()%2001)-1000)*.001f;
    std::vector<CpuMissTask> tasks(count);
    for(int i=0;i<count;++i) {
        auto& t=tasks[i];
        t.wg=wg.data()+size_t(i)*wg.size()/count;
        t.wu=wu.data()+size_t(i)*wu.size()/count;
        t.wd=wd.data()+size_t(i)*wd.size()/count;
        t.gate_ty=t.up_ty=gate;t.down_ty=down;
        t.gate_row_b=t.up_row_b=H/256*bytes_per(gate);
        t.down_row_b=ffn/256*bytes_per(down);
        t.cnt=(M==1||i%3)?1:M;
        for(int j=0;j<t.cnt;++j) { t.rows[j]=(j+i)%M; t.wts[j]=float(5+rand()%6)*.01f; }
    }
    printf("gate=%d down=%d M=%d N=%d",gate,down,M,count);
    for(int n:{1,4,6,8,12}) {
        CpuMoePool pool;
        pool.init(H,ffn,n);
        // All alternate gate decoders must match the original path before
        // a timing can be considered. Include static owner handoff in the test.
        const auto saved=pool.iq_pack;
        if (pool.use_vnni) {
            pool.iq_pack=0;
            pool.run_misses(x.data(),M,tasks.data(),count,y.data());
            const auto plain=y;
            pool.iq_pack=cpu_iq_deposit()?7:4;
            int submissions=0;
            pool.run_misses(x.data(),M,tasks.data(),count,y.data(),
                [](void *p){ ++*static_cast<int*>(p); },&submissions);
            if(submissions!=1 || memcmp(y.data(),plain.data(),y.size()*sizeof(float))) {
                fprintf(stderr,"Unpack mismatch: gate=%d down=%d M=%d n=%d\n",gate,down,M,n);
                abort();
            }
            pool.iq_pack=saved;
        }
        std::vector<double> us;
        for(int j=0;j<15;j++) {
            auto begin=Clock::now();
            int submissions=0;
            if (j%2)
                pool.run_misses(x.data(),M,tasks.data(),count,y.data(),
                                [](void *p){ ++*static_cast<int*>(p); },&submissions);
            else pool.run_misses(x.data(),M,tasks.data(),count,y.data());
            assert(submissions==j%2);
            auto elapsed=std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
            if(j>=3) us.push_back(elapsed);
            if(ref.empty()){
                ref=y;
                if(dump) fwrite(y.data(),sizeof(float),y.size(),dump);
            }
            assert(memcmp(y.data(),ref.data(),y.size()*sizeof(float))==0);
        }
        std::sort(us.begin(),us.end());
        printf(" t%d=%.1fus",n,us[us.size()/2]);
    }
    puts("");
}
int main(int argc,char** argv) {
    FILE *dump=argc>=2?fopen(argv[1],"wb"):nullptr;
    if(argc==3) {
        weights=fopen(argv[2],"rb");
        if(!weights) return 1;
        for(int M:{1,4}) {
            exercise(23,12,2048,512,M,M,dump);
            exercise(13,13,2048,512,M,M,dump);
            exercise(22,42,2560,640,M,M*2,dump);
            exercise(16,42,2560,640,M,M*2,dump);
        }
        fclose(weights);
    } else if(argc==4) {
        // Long stripes and tail workers. Quant scales are finite for each fixture.
        for (int M:{1,2,3,4,5,6,7,8}) {
            exercise(23,12,2048,512,M,4,dump);
            exercise(22,42,2560,640,M,16,dump);
            exercise(16,42,2560,640,M,16,dump);
        }
    } else for(int M:{1,4}) {
        exercise(23,23,2048,512,M,M,dump);
        exercise(17,42,2560,512,M,2*M,dump);
        exercise(17,17,2560,512,M,2*M,dump);
    }
    if(dump)fclose(dump);
}