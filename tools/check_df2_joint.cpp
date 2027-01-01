// Independent CPU calculation for a complete chain and actual CUDA draws.
#include "wizza/kernels/sampler.hpp"
#include "wizza/core/spec_prob.hpp"
#include <cuda_runtime.h>
#include <cassert>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <vector>
using namespace wizza::kernels;
namespace {
constexpr int N=wizza::core::kSpecQEntries,S=wizza::core::kSpecQStride;
double uniform(uint64_t seed,uint64_t pos) {
    uint32_t a=uint32_t(pos),b=uint32_t(pos>>32),c=uint32_t(seed),d=uint32_t(seed>>32);
    for(uint32_t round=0;round<10;round++) {
        uint64_t x=0x9e3779b9ull*a,y=0xbb67ae85ull*c;
        a=uint32_t(y>>32)^b^round; b=uint32_t(y);
        c=uint32_t(x>>32)^d; d=uint32_t(x);
    }
    return double(a>>8)/16777216.;
}
template <class T> T* device(int count) {
    T* p=nullptr;
    assert(cudaMalloc(&p,sizeof(T)*count)==cudaSuccess);
    return p;
}
template <class T> void put(T* p,const T* v,int count) {
    assert(cudaMemcpy(p,v,count*sizeof(T),cudaMemcpyHostToDevice)==cudaSuccess);
}
int bits(float v){int k;std::memcpy(&k,&v,4);return k;}
}
int main() {
    constexpr int V=8192; // two split groups, including a top token in the second
    auto logits=device<float>(V*8); auto ids=device<int>(7);
    auto rows=device<int>(S*7);auto f=device<float>(3*N);
    auto out=device<int>(8);
    int checked=0,recovered=0;
    for(int n:{2,3,5,7}) for(int test=0;test<5;++test){
        int L=n+1;
        std::vector<float> x(V*L,-100.f);
        int q[7*S],d[7],res[8];
        std::fill(q,q+7*S,-1);
        double a[8]{1},mass[7]{},weights[7][3]{};
        int id[3]={41,4111,50};
        double p[3]{};
        for(int i=0;i<L;++i){
            double z=0;
            for(int j=0;j<3;++j) {
                float u=-float(j)*.625f;
                x[i*V+id[j]]=u;
                z+=p[j]=std::exp(double(u));
            }
            for(double& val:p) val/=z;
            if(i==n) break;
            const float candidates[5][3]={{.75f,.125f,.125f},{.125f,.625f,.25f},{.5f,.5f,0},{1,0,0},{.5f,.25f,.25f}};
            const auto& Q=candidates[(test+i)%5];
            int k=0;
            for(int j=0;j<3;++j){
                if(Q[j]>0){q[i*S+k]=id[j];q[i*S+N+k++]=bits(Q[j]);}
                mass[i]+=weights[i][j]=std::max(0.,p[j]*a[i]-Q[j]);
            }
            int j=(test+2*i)%k; d[i]=id[j]; a[i+1]=std::min(1.,a[i]*p[j]/Q[j]);
            if(test==4 && i==0){
                // A proposed token entirely outside target support.
                q[i*S+2]=d[i]=13;
                a[i+1]=0.; mass[i]+=p[2]-weights[i][2]; weights[i][2]=p[2];
            }
        }
        put(logits,x.data(),V*L);put(rows,q,S*n);put(ids,d,n);
        SamplerParams params;
        params.temperature=1.f;params.top_p=1.f;params.top_k=3;
        for(int seed=0;seed<256;seed++) {
            params.counter=1357+seed;params.seed=seed;
            assert(sample_tokens_spec(logits,L,V,nullptr,0,params,ids,rows,n,out,nullptr,f,true));
            assert(cudaMemcpy(res,out,sizeof(int)*L,cudaMemcpyDeviceToHost)==cudaSuccess);
            int count=-1,token=-1;
            for(int i=0;i<=n;++i){
                const auto ctr=((params.counter*8+i)|(1ull<<60)|(1ull<<62));
                const double draw=uniform(params.seed,ctr);
                if(i==n){
                    if(draw<a[i]) count=n;
                    continue;
                }
                double cumulative=0;
                for(int j=0;j<3;++j){
                    cumulative+=weights[i][j];
                    if(draw*(mass[i]+1.-a[i])<cumulative){count=i;token=id[j];break;}
                }
            }
            assert(count>=0);
            if(count==n){
                double u=uniform(params.seed,params.counter+n);
                token=id[u<p[0]?0:u<p[0]+p[1]?1:2];
            }
            int got=0;
            while(got<n && res[got]==d[got]) ++got;
            if(got!=count || res[got]!=token){
                std::fprintf(stderr,"wrong n=%d test=%d seed=%d count %d/%d id %d/%d\n",n,test,seed,got,count,res[got],token);
                return 1;
            }
            if(count>=2 && a[1]<1.) recovered++;
            ++checked;
        }
    }
    assert(recovered>0);
    cudaFree(logits);cudaFree(ids);cudaFree(rows);cudaFree(f);cudaFree(out);
    std::printf("PASS joint verification matched CPU on %d complete CUDA windows of length 3/4/6/8\n",checked);
}
