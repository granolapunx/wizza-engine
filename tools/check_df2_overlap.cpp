// Exercise feedback without changing the target's draws, on a real GPU.
#include "wizza/kernels/sampler.hpp"
#include "wizza/core/spec_prob.hpp"
#include "wizza/spec/overlap_fit.hpp"
#include <cuda_runtime.h>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

namespace {
void ck(cudaError_t e) {
    if (e!=cudaSuccess) { std::fprintf(stderr,"%s\n",cudaGetErrorString(e)); std::abort(); }
}
template<typename T> T* alloc(size_t n) {
    T* p=nullptr;
    ck(cudaMallocManaged(&p,sizeof(T)*n));
    return p;
}
constexpr int N=wizza::core::kSpecQEntries, S=wizza::core::kSpecQStride;
void set(int* row,int j,int id,float f) {
    row[j]=id;
    std::memcpy(row+N+j,&f,sizeof(f));
}
}
int main() {
    using namespace wizza::kernels;
    constexpr int V=8192,T=8;
    auto q=alloc<int>(S*(T-1));
    auto dt=alloc<int>(T-1);
    auto a=alloc<int>(T);
    auto b=alloc<int>(T);
    auto x=alloc<float>(V*T);
    auto p=alloc<float>(N*4);
    std::fill(q,q+S*(T-1),-1);
    std::fill(x,x+V*T,-100.f);
    for (int i=0;i<T;++i) {
        x[V*i+10+i]=std::log(3.f);
        x[V*i+4111+i]=0;
        if (i==T-1) continue;
        dt[i]=i%2 ? 10+i : 4111+i;
        set(q+i*S,0,10+i,.55f);
        set(q+i*S,1,4111+i,.4f);
        set(q+i*S,2,2000+i,.05f);
    }
    SamplerParams s;
    s.top_k=2;
    int checked=0;
    for (int n:{1,2,3,7}) for (float temp:{.6f,1.f}) for (float top:{.5f,1.f})
        for (int seed=0;seed<24;++seed) {
            s.temperature=temp;
            s.top_p=top;
            s.seed=seed;
            s.counter=1024+seed;
            std::fill(p,p+4*N,-1.f);
            if (!sample_tokens_spec(x,T,V,nullptr,0,s,dt,q,n,a,nullptr) ||
                !sample_tokens_spec(x,T,V,nullptr,0,s,dt,q,n,b,nullptr,p)) return 1;
            ck(cudaDeviceSynchronize());
            for (int i=0;i<T;++i) assert(a[i]==b[i]);
            const double mass=top==1.f ? 1./(1.+std::pow(3.,-1./temp)) : 1.;
            for (int i=0;i<4;++i) {
                if (i<3 && i<n) {
                    assert(std::abs(p[N*i]-mass)<1.e-5);
                    assert(std::abs(p[N*i+1]+mass-1)<1.e-5);
                    assert(p[N*i+2]==0);
                } else for (int j=0;j<N;++j) assert(p[N*i+j]==-1);
            }
            checked+=T;
        }
    wizza::spec::OverlapFit f;
    assert(!f.observe(q,S,N,nullptr,3));
    for (int i=0;i<3;++i) {
        p[N*i]=.96f;
        p[N*i+1]=.04f;
        p[N*i+2]=0;
    }
    for (int i=0;i<95;++i) assert(!f.observe(q,S,N,p,2));
    assert(f.observe(q,S,N,p,2));
    assert(f.scale[0]<1 && f.scale[1]<1 && f.scale[2]==1 && f.row[2].n==0);
    assert(std::abs(f.row[0].current-96*.59)<1e-4);
    assert(f.row[0].oracle>f.row[0].current);
    auto n0=f.row[0].n;
    p[0]=NAN;
    assert(!f.observe(q,S,N,p,1) && f.row[0].n==n0);
    wizza::spec::OverlapFit warm;
    p[0]=p[1]=.4f; p[2]=.2f;
    for (int i=0;i<96;++i) warm.observe(q,S,N,p,1);
    assert(warm.scale[0]>1 && warm.scale[3]==1 && warm.scale[6]==1);
    std::printf("PASS: %d GPU draws matched, target masses and causal prefix calibration checked\n",checked);
    ck(cudaFree(q)); ck(cudaFree(dt)); ck(cudaFree(a)); ck(cudaFree(b)); ck(cudaFree(x)); ck(cudaFree(p));
}
