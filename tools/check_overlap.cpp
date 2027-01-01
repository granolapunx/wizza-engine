#include "wizza/kernels/elementwise.hpp"
#include "wizza/spec/draft_calibration.hpp"
#include <cuda_runtime.h>
#include <cassert>
#include <cstdio>
#include <vector>
#include <limits>
#include <chrono>
#include <atomic>

#define CHECK(op) do {auto status=(op); if(status!=cudaSuccess){std::fprintf(stderr,"%s at %d\n",cudaGetErrorString(status),__LINE__); return 2;}} while(0)
int main(){
    using wizza::spec::DraftCalibration;
    DraftCalibration hot,cold,flat;
    int32_t q[7][128]{},targets[7]={6,7,8,9,10,11,12};
    for(int i=0;i<7;++i){
        q[i][0]=targets[i]; float conf=.75f;
        std::memcpy(q[i]+64,&conf,4);
    }
    for(int i=0;i<9600;++i){
        hot.observe(.90f,false);
        cold.observe(.50f,true);
        flat.observe(.75f,i%4!=0);
        assert(hot.scale>=1.f && hot.scale<=1.16f);
        assert(cold.scale<=1.f && cold.scale>=.82f);
        assert(flat.scale==1.f);
    }
    assert(hot.scale==1.16f && cold.scale==.82f);
    DraftCalibration fresh;
    fresh.observe(std::numeric_limits<float>::quiet_NaN(),true);
    fresh.observe(1.f,true);
    fresh.verified(q[0],128,64,targets,8);
    fresh.verified(q[0],128,64,targets,0);
    assert(fresh.used==0 && fresh.scale==1.f);
    fresh.verified(q[0],128,64,targets,3);
    assert(fresh.used==3 && fresh.actual==3 && fresh.predicted==2.25);
    targets[0]=24;
    fresh.verified(q[0],128,64,targets,1);
    assert(fresh.used==4 && fresh.actual==3);
    std::puts("PASS 28800 calibration observations, reset, invalid rows and censored prefix");
    using namespace wizza::kernels;
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    constexpr int N=2048,K=8,T=8;
    struct Payload {alignas(64) uint32_t seq;alignas(64) float x[N*T];int32_t id[K*T];float w[K*T];};
    Payload *host,*mapped,*dev;
    CHECK(cudaHostAlloc(&host,sizeof(Payload),cudaHostAllocMapped));
    CHECK(cudaHostGetDevicePointer(&mapped,host,0));
    CHECK(cudaMalloc(&dev,sizeof(Payload)));
    Payload src{};
    for(int round=1;round<=40;++round)for(int n=1;n<=T;++n){
        for(int i=0;i<n*N;++i)src.x[i]=float(round*100000+n*10000+i);
        for(int i=0;i<n*K;++i){src.id[i]=(round+i+n)%256;src.w[i]=float(i+round)/128;}
        CHECK(cudaMemcpy(dev,&src,sizeof(Payload),cudaMemcpyHostToDevice));
        volatile uint32_t* seq=&host->seq;
        *seq=round-1;
        doorbell_publish_value(dev->x,dev->id,dev->w,n*N,n*K,mapped->x,mapped->id,mapped->w,&mapped->seq,round,stream);
        // Flush Windows submission without waiting for stream completion.
        auto query=cudaStreamQuery(stream);
        if(query!=cudaSuccess && query!=cudaErrorNotReady)return 3;
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(3);
        while(*seq!=unsigned(round)) if(std::chrono::steady_clock::now()>deadline)return 4;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        assert(!std::memcmp(host->x,src.x,n*N*sizeof(float)));
        assert(!std::memcmp(host->id,src.id,n*K*sizeof(int32_t)));
        assert(!std::memcmp(host->w,src.w,n*K*sizeof(float)));
        CHECK(cudaStreamSynchronize(stream));
    }
    CHECK(cudaFree(dev));CHECK(cudaFreeHost(host));CHECK(cudaStreamDestroy(stream));
    std::puts("PASS 320 CUDA mapped CPU handoffs, widths 1..8, all activation, id and weight bytes");
}
