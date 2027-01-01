// Link against the same CUDA kernels as the inference build.
#include <cuda_runtime.h>
#include "wizza/kernels/dflash2.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
using namespace wizza::spec;
using namespace wizza::kernels;
template<class T> T* alloc(int n) {
    T* p=nullptr;
    assert(cudaMallocManaged(&p,sizeof(T)*n)==cudaSuccess);
    std::memset(p,0,sizeof(T)*n);
    return p;
}
static int bits(float v) { int x;std::memcpy(&x,&v,4);return x; }
static float real(int v) { float x;std::memcpy(&x,&v,4);return x; }

int main() {
    constexpr int rows=7;
    auto s=alloc<RankState>(1);
    auto h=alloc<float>(rows*256);
    auto c=alloc<uint16_t>(256*64);
    auto ids=alloc<int>(rows*32);
    auto u=alloc<float>(rows*32);
    auto q=alloc<int>(rows*128);
    auto prob=alloc<float>(rows);
    auto token=alloc<int>(rows);
    auto anchor=alloc<int>(1);
    auto param=alloc<int>(16);
    *anchor=13;
    param[0]=bits(.6f); param[1]=bits(1.f); param[3]=2; param[15]=1;
    for (int i=0;i<7;++i) param[i+8]=param[0];
    for (int k:{16,32}) for (bool quant:{false,true}) {
        for(int i=0;i<rows*k;++i){ids[i]=1+i%k;u[i]=i%k==0?.12f:i%k==1?0.f:-20.f;}
        std::memset(s,0,sizeof(*s));
        s->active=1;
        auto key=RankState::key(13,2);
        s->transition[RankState::bucket(key)]={key,.9f,0};
        const double base=1./(1.+std::exp(-.2)), flipped=1./(1.+std::exp(.7));
        int hits=0;
        for (int seed=0;seed<256;++seed) {
            param[4]=seed;
            df2_select(h,u,ids,c,c,256,rows,anchor,token,prob,nullptr,quant,param,q,nullptr,nullptr,nullptr,param+8,k==16?1:2,nullptr,s);
            assert(cudaDeviceSynchronize()==cudaSuccess);
            hits+=token[0]==2;
            for(int i=0;i<rows;++i){
                const auto* b=q+128*i;
                assert(b[0]==1 && b[1]==2 && b[2]==-1);
                assert(token[i]==1 || token[i]==2);
                assert(std::abs(real(b[64])-(i==0?flipped:base))<1.e-6);
                assert(std::abs(real(b[65])+real(b[64])-1)<1.e-6);
                if(i<3){
                    assert(s->predecessor[i]==(i?token[i-1]:*anchor));
                    assert(std::abs(s->seen[i][0].original-base)<1.e-6);
                }
            }
        }
        assert(hits>130 && hits<214);
        int ctx[3]={*anchor,token[0],token[1]};
        float p[3*64]={0}; p[1]=.94f;
        RankFit f;
        f.observe(s,q,128,64,p,ctx,1);
        assert(f.rows[0].count==1 && f.rows[0].changed==1 && f.rows[0].adapted>f.rows[0].neutral);
        assert(f.rows[1].count==0 && f.rows[2].count==0);
        assert(s->unigram[RankState::bucket(RankState::key(-1,2))].value>0.f);
        p[1]=NAN; f.observe(s,q,128,64,p,ctx,1);
        assert(f.rows[0].count==1);
        p[1]=1; ++ctx[0]; f.observe(s,q,128,64,p,ctx,1);
        assert(f.rows[0].count==1);
        std::memset(s,0,sizeof(*s));
        assert(s->score(0,13,2,1.f)==0);
    }
    cudaFree(s);cudaFree(h);cudaFree(c);cudaFree(ids);cudaFree(u);cudaFree(q);cudaFree(prob);
    cudaFree(token);cudaFree(anchor);cudaFree(param);
    std::puts("PASS 1024 CUDA draws, Q4/BF16, exact q, prefix, masking, reset and invalid inputs");
}
