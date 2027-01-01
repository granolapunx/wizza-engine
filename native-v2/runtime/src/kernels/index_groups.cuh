#pragma once
#include "wizza_quants.cuh"
#include <cuda_runtime.h>

namespace wizza::runtime {
// One complete 4-row index group per CTA. A separate kernel is unnecessary
// for the final four rows: only the last CTA publishes the tail.
// The supplied rotation is the model's own partial Neox operation.
template<class Rotate>
__global__ void compress_groups4(const float* input,const float* norm,float* tail,
                                 half* cache,int base,int pitch,float eps,Rotate rotate) {
    const int j=threadIdx.x, i=blockIdx.x, g=base+i;
    __shared__ float sum[4], key[128];
    float avg=0.f;
    #pragma unroll
    for(int r=0;r<4;r++) {
        const float x=input[size_t(4*i+r)*pitch+j];
        if(i+1==gridDim.x) tail[r*128+j]=x;
        avg+=x;
    }
    avg*=0.25f;
    float v=quant::d_warp_sum(avg*avg);
    if(!(j&31)) sum[j/32]=v;
    __syncthreads();
    float inv=rsqrtf((sum[0]+sum[1]+sum[2]+sum[3])/128.f+eps);
    key[j]=avg*inv*norm[j];
    __syncthreads();
    rotate(key,j,g*4);
    __syncthreads();
    cache[size_t(g)*128+j]=__float2half(key[j]);
}
}
