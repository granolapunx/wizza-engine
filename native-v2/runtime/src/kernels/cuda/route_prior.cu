#include "wizza/kernels/route_prior.hpp"
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>

namespace wizza::kernels {
namespace {
// Cache-conditioned routing (arXiv 2412.00099). A warp owns one token.
// Keep the maximum unbiased score for normalization, but propagate only
// the selection score. Ties are resolved by the smallest global expert ID.
constexpr unsigned participants=0xffffffffu;
__device__ __forceinline__ float highest(float x) {
#pragma unroll
    for (int bit=1;bit<32;bit*=2)
        x=fmaxf(x,__shfl_xor_sync(participants,x,bit));
    return x;
}
__device__ __forceinline__ int first_index(int proposed) {
#if __CUDA_ARCH__ >= 800
    return __reduce_min_sync(participants,proposed);
#else
#pragma unroll
    for (int bit=1;bit<32;bit*=2)
        proposed=min(proposed,__shfl_xor_sync(participants,proposed,bit));
    return proposed;
#endif
}

template<int Experts,int Picks>
__global__ void resident_top(const float* scores,const int32_t* residency,float bonus,
                             int32_t* ids,float* weights,int protected_ranks) {
    constexpr int parts=Experts/32;
    const unsigned lane=threadIdx.x;
    const auto* row=scores+size_t(blockIdx.x)*Experts;
    float raw[parts], preferred[parts];
    float peak=-INFINITY;
#pragma unroll
    for (int part=0;part<parts;++part) {
        const int index=lane+32*part;
        const float x=row[index];
        raw[part]=x;
        preferred[part]=residency[index]<0 ? x : x+bonus;
        peak=fmaxf(peak,x);
    }
    peak=highest(peak);
    int selected=-1;
    float mass=0.f,total=0.f;
    for (int rank=0;rank<Picks;++rank) {
        float score=-FLT_MAX;
        int candidate=Experts;
        float unbiased=0.f;
#pragma unroll
        for (int part=0;part<parts;++part) {
            const float key=rank<protected_ranks ? raw[part] : preferred[part];
            if (key>score) {
                candidate=lane+32*part;
                score=key;
                unbiased=raw[part];
            }
        }
        const float best=highest(score);
        const int winner=first_index(score==best ? candidate : Experts);
        if (winner==Experts) return;
        const float value=__shfl_sync(participants,unbiased,winner&31);
        const float p=expf(value-peak);
        total+=p;
        if (lane==rank) { selected=winner; mass=p; }
#pragma unroll
        for (int part=0;part<parts;++part) {
            if (winner==int(lane)+32*part) raw[part]=preferred[part]=-FLT_MAX;
        }
    }
    if (lane<Picks && total>0.f && isfinite(total)) {
        const size_t out=size_t(blockIdx.x)*Picks+lane;
        ids[out]=selected;
        weights[out]=mass/total;
    }
}
}
void route_prior_top10(const float* scores,const int32_t* residency,float bonus,int32_t* ids,
                       float* weights,int tokens,void* queue,int experts,int top,int protected_ranks) {
    if (tokens<1) return;
    cudaStream_t stream=static_cast<cudaStream_t>(queue);
    if (experts==256 && top==8)
        resident_top<256,8><<<tokens,32,0,stream>>>(scores,residency,bonus,ids,weights,protected_ranks);
    if (experts==512 && top==10)
        resident_top<512,10><<<tokens,32,0,stream>>>(scores,residency,bonus,ids,weights,protected_ranks);
}
}
