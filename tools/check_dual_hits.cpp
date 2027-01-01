// Check both GPU hit lists and all CPU-visible payloads against a serial oracle.
// Link to wizza_kernels in a CUDA build. See the local verify QA build script.
#include "wizza/core/device_hits_plan.hpp"
#include "wizza/kernels/verify_kernels.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <random>
#include <vector>
#define CHECK(x) do { if (!(x)) {std::fprintf(stderr,"failed at %d: %s\n",__LINE__,#x);std::exit(1);} } while(0)
#define CUDA(x) CHECK((x)==cudaSuccess)
int main() {
    constexpr int cap=128, width=2048, words=12*cap, ne=256;
    int *ids, *res, *pl, *mi; uint32_t* seq; float *x, *mx;
    uint8_t* base; unsigned long long* off;
    CUDA(cudaMalloc(&ids,cap*4)); CUDA(cudaMalloc(&res,ne*4)); CUDA(cudaMalloc(&pl,words*4));
    CUDA(cudaMalloc(&base,ne*32)); CUDA(cudaMalloc(&off,ne*8));
    CUDA(cudaMalloc(&x,16*width*4));
    CUDA(cudaHostAlloc(&mx,16*width*4,cudaHostAllocMapped));
    CUDA(cudaHostAlloc(&mi,cap*4,cudaHostAllocMapped));
    CUDA(cudaHostAlloc(&seq,4,cudaHostAllocMapped));
    float* dx; int* di; uint32_t* ds;
    CUDA(cudaHostGetDevicePointer(&dx,mx,0)); CUDA(cudaHostGetDevicePointer(&di,mi,0)); CUDA(cudaHostGetDevicePointer(&ds,seq,0));
    std::vector<int> input(cap), resident(ne), plan(words), expected(words);
    std::vector<unsigned long long> offsets(ne);
    std::vector<float> payload(16*width);
    std::mt19937 rng(12345);
    for (int i=0;i<ne;i++) offsets[i]=(ne-i-1)*32;
    CUDA(cudaMemcpy(off,offsets.data(),ne*8,cudaMemcpyHostToDevice));
    for (auto& t:payload) t=int(rng()%100000);
    CUDA(cudaMemcpy(x,payload.data(),payload.size()*4,cudaMemcpyHostToDevice));
    int trials=0;
    for (int k:{8,10}) for(int t=1;t<=cap/k;t++) for(int mode=0;mode<16;mode++) {
        for(int j=0;j<ne;j++) resident[j]=(mode==0 || (mode>=2 && rng()%4)) ? j : -1;
        bool miss=false;
        for(int j=0;j<t*k;j++) {
            int id = mode==2 ? 255 : mode==3 ? -1 : mode==4 ? j%4 : rng()%ne;
            if (mode==5 && j%13==0) id=-1;
            input[j]=id;
            if(id>=0 && resident[id]<0) miss=true;
        }
        ++trials;
        std::fill(expected.begin(),expected.end(),-1);
        std::fill(mx,mx+16*width,-1.f); std::fill(mi,mi+cap,-1);
        *seq=0;
        const auto offset=(mode&1)?off:nullptr;
        CUDA(cudaMemcpy(ids,input.data(),cap*4,cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(res,resident.data(),ne*4,cudaMemcpyHostToDevice));
        CUDA(cudaMemset(pl,255,words*4));
        wizza::core::build_device_hits_plan(input.data(),t*k,k,resident.data(),ne,uintptr_t(base),
            offset?offsets.data():nullptr,32,expected.data(),cap);
        CHECK(wizza::kernels::dual_hits_plan(ids,t*k,k,res,ne,base,offset,32,pl,cap,x,width,dx,di,ds,trials,nullptr));
        CUDA(cudaMemcpy(plan.data(),pl,words*4,cudaMemcpyDeviceToHost));
        CUDA(cudaDeviceSynchronize());
        CHECK(expected==plan);
        CHECK(*seq==uint32_t(trials));
        CHECK(std::equal(mi,mi+t*k,input.begin()));
        for (int i=0;i<16*width;i++) CHECK(mx[i]==(miss && i<t*width?payload[i]:-1.f));
    }
    CHECK(!wizza::kernels::dual_hits_plan(ids,80,10,res,257,base,off,32,pl,cap,x,width,dx,di,ds,1,nullptr));
    CHECK(!wizza::kernels::dual_hits_plan(ids,80,10,res,ne,base,off,32,pl,cap,x,width-1,dx,di,ds,1,nullptr));
    CHECK(!wizza::kernels::dual_hits_plan(ids,129,10,res,ne,base,off,32,pl,cap,x,width,dx,di,ds,1,nullptr));
    CUDA(cudaFree(ids)); CUDA(cudaFree(res)); CUDA(cudaFree(pl)); CUDA(cudaFree(base));
    CUDA(cudaFree(off)); CUDA(cudaFree(x)); CUDA(cudaFreeHost(mx)); CUDA(cudaFreeHost(mi)); CUDA(cudaFreeHost(seq));
    std::printf("PASS %d CUDA plans, payloads and sequences, 3 fallback guards\n",trials);
}
