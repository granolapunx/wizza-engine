#include "wizza/kernels/elementwise.hpp"
#include "wizza/kernels/native_moe.hpp"
#include "wizza/kernels/s2_expert_grouped.hpp"
#include "wizza/spec/verified_tail.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>
#define CHECK(op) do { auto status=(op); if(status!=cudaSuccess){std::fprintf(stderr,"%s at %d\n",cudaGetErrorString(status),__LINE__); return 2;} } while(0)
int main(){
    wizza::spec::VerifiedTail policy;
    float top[7]={.92f,.88f,.8f,.7f,.62f,.85f,.6f};
    int trials=0;
    for(int cap=2;cap<=8;++cap) for(int w=1;w<=cap;++w) for(int r=0;r<128;++r){
        int t=policy.propose(w,cap,top);
        assert(t>=w && t<=cap && t<=w+2);
        policy.finish(t,r%t);
        ++trials;
    }
    top[2]=std::numeric_limits<float>::quiet_NaN();
    assert(policy.propose(3,8,top)==3 && policy.propose(4,8,top)==4);
    assert(policy.propose(2,9,top)==2 && policy.propose(2,8,nullptr)==2);
    assert(policy.committed<=policy.judged && policy.judged>0);
    std::printf("Tail bounds passed for %d cases\n",trials);
    using namespace wizza::kernels;
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    constexpr int N=2048,M=8;
    float *miss,*mapped,*hit,*tmp,*w,*shared,*gate,*a,*b;
    int *ids,*count;
    constexpr size_t bytes=sizeof(float)*M*16*N, out=sizeof(float)*M*N;
    CHECK(cudaHostAlloc(&miss,bytes,cudaHostAllocMapped));
    CHECK(cudaHostGetDevicePointer(&mapped,miss,0));
    CHECK(cudaMalloc(&hit,bytes));CHECK(cudaMalloc(&tmp,bytes));CHECK(cudaMalloc(&w,bytes));
    CHECK(cudaMalloc(&gate,bytes));CHECK(cudaMalloc(&shared,bytes));
    CHECK(cudaMalloc(&a,out));CHECK(cudaMalloc(&b,out));
    CHECK(cudaMalloc(&ids,M*16*sizeof(int)));CHECK(cudaMalloc(&count,sizeof(int)));
    std::mt19937 rng(42);
    std::vector<float> ref(M*N), test(M*N);
    for(float* d:{hit,w,gate,shared,static_cast<float*>(nullptr)}) {
        for(int i=0;i<M*16*N;++i) miss[i]=(i%71==0 ? -0.f : float(int(rng()%200001)-100000)/131072.f);
        if(d)CHECK(cudaMemcpy(d,miss,bytes,cudaMemcpyHostToDevice));
    }
    int k=1;
    for(;k<=16;++k) if(native_moe_combine_hits_supported(tmp,shared,a,N,k,2))break;
    assert(k<=16);
    int cases=0;
    for(int n=1;n<=M;++n){
        std::vector<int> rows(n*k);std::iota(rows.begin(),rows.end(),0);
        for(int nh=0;nh<=n*k;++nh) {
            std::shuffle(rows.begin(),rows.end(),rng);
            CHECK(cudaMemcpy(ids,rows.data(),n*k*sizeof(int),cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(count,&nh,sizeof(nh),cudaMemcpyHostToDevice));
            for(int gated:{0,1}){
                copy_rows_from_mapped(tmp,mapped,n*k,N,ids,count,stream);
                if(gated)native_moe_combine_multi_hits_added_gated(tmp,hit,ids,count,w,shared,gate,a,N,k,n,stream);
                else {
                    // The actual pre-change path on CUDA, including the
                    // separate 0 + hit operation and the ordered reduction.
                    moe_hit_add(tmp,hit,ids,count,n*k,N,stream);
                    native_moe_combine_multi(tmp,w,shared,a,N,k,n,stream);
                }
                native_moe_combine_mapped(mapped,hit,ids,count,w,shared,gated?gate:nullptr,b,N,k,n,stream);
                CHECK(cudaStreamSynchronize(stream));
                CHECK(cudaMemcpy(ref.data(),a,n*N*sizeof(float),cudaMemcpyDeviceToHost));
                CHECK(cudaMemcpy(test.data(),b,n*N*sizeof(float),cudaMemcpyDeviceToHost));
                if(std::memcmp(ref.data(),test.data(),n*N*sizeof(float))){
                    std::fprintf(stderr,"Mismatch n=%d k=%d nh=%d gated=%d\n",n,k,nh,gated);
                    return 1;
                }
                ++cases;
            }
        }
    }
    std::printf("CUDA mapped combine passed %d bitwise comparisons, k=%d\n",cases,k);
    for(float* d:{hit,tmp,w,gate,shared,a,b})CHECK(cudaFree(d));
    CHECK(cudaFree(ids)); CHECK(cudaFree(count)); CHECK(cudaFreeHost(miss)); CHECK(cudaStreamDestroy(stream));
}
