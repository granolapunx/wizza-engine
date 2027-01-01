// Build with the same MSVC runtime and architecture as wizza_kernels.lib.
// The CPU oracle is independent of the CUDA top-k and selector implementations.
#include <cuda_runtime.h>
#include "wizza/kernels/dflash2.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <numeric>
#include <cstdlib>
using namespace wizza::kernels;

static void check(cudaError_t e) {
    if (e!=cudaSuccess) { std::fprintf(stderr,"%s\n",cudaGetErrorString(e)); std::exit(2); }
}
template<typename T> struct Device {
    T* p=nullptr;
    explicit Device(size_t n) { check(cudaMalloc((void**)&p,n*sizeof(T))); check(cudaMemset(p,0,n*sizeof(T))); }
    ~Device(){ cudaFree(p); }
    Device(const Device&)=delete;
    void put(const T* x,size_t n){check(cudaMemcpy(p,x,sizeof(T)*n,cudaMemcpyHostToDevice));}
    std::vector<T> get(int n) {
        std::vector<T> x(n);
        check(cudaMemcpy(x.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));
        return x;
    }
};
static int bits(float f) { int b;std::memcpy(&b,&f,4);return b; }
static float real(int b) { float f;std::memcpy(&f,&b,4);return f; }
// Isolate the process-wide fit from the default selector regression suite.
static void test_fit() {
    const char* coef=".25,.1,-.1,-.1,-.2,.1,.2,.3,.2";
#ifdef _WIN32
    _putenv_s("WIZZA_DF2_FIT_Q",coef);
#else
    setenv("WIZZA_DF2_FIT_Q",coef,1);
#endif
    constexpr int rows=7;
    const double gain[3][3]={{.25,.1,-.1},{-.1,-.2,.1},{.2,.3,.2}};
    Device<float> hp(rows*256), values(rows*16), prob(rows);
    Device<int32_t> ids(rows*16), anchor(1), meta(16), output(rows), qbuf(rows*128), hints(4);
    Device<uint16_t> cb(18*256);
    std::vector<float> x(rows*16),feat(rows*256);
    std::vector<int32_t> tok(rows*16);
    for (int i=0; i<rows; ++i) {
        for (int j=0;j<16;++j) {
            tok[i*16+j]=j;
            x[i*16+j]=-.25f*j;
        }
        feat[i*256]=.125f;
    }
    hp.put(feat.data(),feat.size()); values.put(x.data(),x.size()); ids.put(tok.data(),tok.size());
    int same=0,diverged=0;
    for(bool quant:{false,true}) {
        std::vector<uint16_t> weights(18*256,0);
        // Only the anchor ID 0 has a nonzero first feature. The pair
        // bonus therefore depends on the previously sampled token.
        if (quant) { weights[0]=0x3c00;weights[1]=0x8889; }
        else weights[0]=0x3f80;
        cb.put(weights.data(),weights.size());
        for(int seed=1;seed<=96;++seed) {
            int32_t m[16]={bits(.5f),bits(1.f),0,4,seed,0,32,0};
            std::fill(m+8,m+15,m[0]); m[15]=1; meta.put(m,16);
            int32_t hint[4]={seed%2,0,1,seed%3!=0};hints.put(hint,4);
            df2_select(hp.p,values.p,ids.p,cb.p,cb.p,256,rows,anchor.p,output.p,prob.p,nullptr,
                       quant,meta.p,qbuf.p,nullptr,nullptr,nullptr,meta.p+8,1,nullptr,nullptr,hints.p);
            auto picks=output.get(rows), q=qbuf.get(rows*128);
            bool match=hint[3]!=0;
            for(int i=0;i<rows;++i) {
                const double pair=i==0||picks[i-1]==0 ? .125 : 0.;
                double w[4]={},sum=0;
                for(int j=0;j<4;++j) {
                    double l=(-.25*j-(j?pair:0.))/.5;
                    double d=i<3 ? gain[i][0]*l-(j?gain[i][1]*pair:0.)+(j?0.:gain[i][2]) : 0.;
                    if(i<3 && match && hint[i]==j) d+=.75;
                    w[j]=std::exp(l+std::clamp(d,-1.5,1.5)); sum+=w[j];
                }
                assert(picks[i]>=0 && picks[i]<4);
                for(int j=0;j<4;++j) {
                    assert(q[i*128+j]==j);
                    assert(std::abs(real(q[i*128+64+j])-w[j]/sum)<1.e-6);
                }
                assert(q[i*128+4]==-1);
                if(i<3) {
                    if(i==2 && hint[3]) { if(match) ++same; else ++diverged; }
                    match=match && picks[i]==hint[i];
                }
            }
        }
    }
    assert(same>0 && diverged>0);
    std::printf("PASS 1344 calibrated probability rows with %d matched and %d broken 2-token histories\n",same,diverged);
}
// A nonzero predecessor term changes the winner. Reconstruct both the
// distribution sent to rejection sampling and every actual draw on the CPU.
static void test_pair(bool invalid) {
    const char* value=invalid?"0.50,0.67,NaN":"0.50,0.67,0.66";
#ifdef _WIN32
    _putenv_s("WIZZA_DF2_PAIR_SCALE",value);
#else
    setenv("WIZZA_DF2_PAIR_SCALE",value,1);
#endif
    const float scales[]={.50f,.67f,.66f};
    constexpr int rows=7, K=16;
    Device<float> hp(rows*256),values(rows*K),prob(rows);
    Device<int32_t> ids(rows*K),anchor(1),meta(16),output(rows),qbuf(rows*128);
    Device<uint16_t> src(K*256),dst(K*256);
    std::vector<float> x(rows*K),features(rows*256);
    std::vector<int32_t> tok(rows*K);
    for (int i=0;i<rows;i++) {
        for(int j=0;j<K;j++){
            tok[i*K+j]=j;
            x[i*K+j]=j==1 ? .375f : j==0 ? 0.f : -.125f*j;
        }
        features[i*256]=.5f;
    }
    hp.put(features.data(),features.size()); values.put(x.data(),x.size()); ids.put(tok.data(),tok.size());
    int trials=0;
    for(bool quant:{true,false}) {
        std::vector<uint16_t> weights(K*256,0);
        auto one=[&](int t){
            if(quant){weights[t*72]=0x3c00;weights[t*72+1]=0x8889;}
            else weights[t*256]=0x3f80;
        };
        one(0);dst.put(weights.data(),weights.size());
        for(int t=1;t<K;++t) one(t);
        src.put(weights.data(),weights.size());
        for (int mode:{0,1}) for(int seed=0;seed<64;++seed) {
            float temp=seed==0 ? 0.f : .6f;
            int32_t m[16]={bits(temp),bits(.85f),0,6,seed,0,32,0};
            std::fill(m+8,m+15,m[0]);m[15]=1;meta.put(m,16);
            df2_select(hp.p,values.p,ids.p,src.p,dst.p,256,rows,anchor.p,output.p,prob.p,nullptr,
                       quant,meta.p,qbuf.p,nullptr,nullptr,nullptr,meta.p+8,mode,nullptr);
            const auto picks=output.get(rows),q=qbuf.get(rows*128);
            for(int i=0;i<rows;++i) {
                ++trials;
                if(!seed) {assert(picks[i]==0);continue;}
                const double bonus=quant && !invalid && i<3 ? .5*scales[i] : .5;
                std::array<int,6> order{0,1,2,3,4,5};
                if (bonus<.375) std::swap(order[0],order[1]);
                auto score=[&](int j){return order[j]?double(x[i*K+order[j]]):bonus;};
                const double t=mode && i<3 ? 1. : temp;
                double mass=0,acc=0;
                for(int j=0;j<6;++j)mass+=std::exp(score(j)/t);
                int keep=0;
                do {acc+=std::exp(score(keep++)/t);} while(acc<.85*mass && keep<6);
                uint64_t z=uint64_t(seed)^(((uint64_t(32+i))|(1ull<<61))*0x9E3779B97F4A7C15ull);
                z+=0x9E3779B97F4A7C15ull;
                z=(z^(z>>30))*0xBF58476D1CE4E5B9ull;
                z=(z^(z>>27))*0x94D049BB133111EBull;
                z^=z>>31;
                const double u=double(z>>40)/16777216.;
                double total=0, cdf=0;
                for(int j=0;j<keep;++j) total+=std::exp(score(j)/temp);
                int pick=-1;
                for (int j=0;j<64;++j) {
                    const double p=j<keep?std::exp(score(j)/temp)/total:0;
                    assert(q[128*i+j]==(j<keep?order[j]:-1));
                    assert(std::abs(real(q[i*128+64+j])-p)<1e-6);
                    cdf+=p;
                    if (pick<0 && u<cdf) pick=order[j];
                }
                assert(pick>=0 && picks[i]==pick);
            }
        }
    }
    std::printf("PASS %d %s pair-scale rows, greedy and sampled, Q4 and BF16\n",trials,invalid?"fallback":"calibrated");
}

int main(int argc,char** argv) {
    if (argc==2 && std::strcmp(argv[1],"--pair")==0) {test_pair(false);return 0;}
    if (argc==2 && std::strcmp(argv[1],"--invalid-pair")==0) {test_pair(true);return 0;}
    if (argc==2 && std::strcmp(argv[1],"--fit")==0) { test_fit();return 0; }
    constexpr int n=73082, rows=7;
    Device<float> logits(rows*n),values(rows*32), hp(rows*256),prob(rows);
    Device<uint16_t> cb(n*256);
    Device<uint32_t> scratch(rows*64*32*2);
    Device<int32_t> ids(rows*32),anchor(1),meta(16),output(rows),qbuf(rows*128),raw(3*32),map(n);
    std::vector<float> x(n*rows,-100);
    std::vector<int> mask(n);
    std::iota(mask.begin(),mask.end(),0);
    mask[n-2]=-1;
    for (int i=0;i<rows;++i) {
        x[i*n+n-2]=25;
        // Mix concentrates all winners in a single partition on even rows.
        for (int j=0;j<48;++j) {
            int id=i%2 ? 37+j*1372 : 44+j;
            x[i*n+id]=-float(j)*(i%3==0 ? .015f : i%3==1 ? .5f : 1.5f);
        }
    }
    map.put(mask.data(),n); logits.put(x.data(),x.size());
    for (int mode=0;mode<=3;++mode) {
        const int k=mode>=2?32:16;
        df2_topk(logits.p,n,map.p,rows,scratch.p,values.p,ids.p,nullptr,k==32);
        auto cand=ids.get(rows*k);
        for (int i=0;i<rows;++i)
            for (int j=0;j<(i<3?k:16);++j) assert(cand[i*k+j]==(i%2?37+j*1372:44+j));
        for (bool quant:{true,false}) for (bool greedy:{true,false}) {
            int32_t args[16]={bits(greedy?0.f:.6f),bits(.95f),bits(0),20,42,0,32,0};
            for (int i=0;i<7;++i) args[8+i]=args[0];
            args[15]=1; meta.put(args,16);
            df2_select(hp.p,values.p,ids.p,cb.p,cb.p,256,rows,anchor.p,output.p,prob.p,nullptr,
                       quant,meta.p,qbuf.p,nullptr,nullptr,nullptr,meta.p+8,mode,raw.p);
            auto picks=output.get(rows), q=qbuf.get(rows*128), r=raw.get(96);
            auto conf=prob.get(rows);
            for (int i=0;i<rows;++i) {
                assert(conf[i]>0 && conf[i]<=1);
                if (greedy) { assert(picks[i]==cand[i*k]);continue; }
                const int width=i<3?k:16;
                if (i<3) for (int j=0;j<32;++j) assert(r[i*32+j]==(j<width?cand[i*k+j]:-1));
                const bool aligned=mode>0 && i<3;
                const int limit=std::min(width,20);
                double sum=0, cum=0;
                auto score=[&](int j){return double(x[i*n+cand[i*k+j]]);};
                for(int j=0;j<limit;++j) sum+=std::exp(score(j)/(aligned?1.:.6));
                int keep=0;
                do {cum+=std::exp(score(keep++)/(aligned?1.:.6));}while(keep<limit && cum<.95*sum);
                double z=0;
                for (int j=0;j<keep;++j) z+=std::exp(score(j)/.6);
                bool present=false;
                for(int j=0;j<64;++j) {
                    int id=q[i*128+j];
                    float pr=real(q[i*128+64+j]);
                    if (j>=keep) {assert(id==-1 && pr==0);continue;}
                    assert(id==cand[i*k+j] && std::abs(pr-std::exp(score(j)/.6)/z)<1e-6);
                    present|=picks[i]==id;
                }
                assert(present);
            }
        }
    }
    // Candidate 17 has a strong edge with the anchor. The narrow pass
    // cannot reach it. Both wide passes should find it before truncation.
    for (bool quant : {true,false}) {
        std::vector<uint16_t> weights(n*256,0);
        for (int id : {0,60}) {
            if (quant) {
                weights[id*72]=0x3c00;    // half(1)
                weights[id*72+1]=0x8889; // low nibble = 9
            } else weights[id*256]=0x3f80; // bfloat16(1)
        }
        cb.put(weights.data(),weights.size());
        std::vector<float> features(rows*256);
        features[0]=16.f;
        hp.put(features.data(),features.size());
        int32_t args[16]={bits(.6f),bits(.95f),0,20,42,0,32,0};
        std::fill(args+8,args+15,args[0]); args[15]=1;
        meta.put(args,16);
        for(int mode=0;mode<=3;++mode) {
            df2_topk(logits.p,n,map.p,rows,scratch.p,values.p,ids.p,nullptr,mode>=2);
            df2_select(hp.p,values.p,ids.p,cb.p,cb.p,256,rows,anchor.p,output.p,prob.p,nullptr,
                       quant,meta.p,qbuf.p,nullptr,nullptr,nullptr,meta.p+8,mode,nullptr);
            const auto dist=qbuf.get(128);
            if (mode<2) assert(dist[0]==44);
            else assert(dist[0]==60 && output.get(1)[0]==60 && dist[1]==-1 && real(dist[64])==1.f);
        }
    }
    std::puts("PASS: rank 17 recovered by predecessor scoring in both wide modes, Q4 and BF16");
    std::puts("PASS: 4 prefix modes x 7 rows x 2 codebook types x greedy/sampling = 112 checks");
}
