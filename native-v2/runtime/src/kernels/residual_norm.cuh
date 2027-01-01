#pragma once
#include "wizza_quants.cuh"
#include <cuda_runtime.h>

namespace wizza::runtime {
// Both supported widths have an integral number of elements per thread.
// Maintain the reduction tree and round the residual once, as in the two
// original kernels. No BF16 staging or approximate exp.
template<int Width, bool Pack=false>
__global__ void residual_norm(float* state,const float* delta,const float* injection,
                              const float* weight,float* normalized,int groups,float epsilon,
                              quant::QAct32* acts=nullptr,int act_stride=0) {
    constexpr int Steps=Width/256;
    static_assert(Width%256==0);
    int g=blockIdx.x, m=blockIdx.y, t=threadIdx.x;
    int row=m*groups+g, offset=row*Width+t;
    float gate=2.f*(1.f/(1.f+expf(-(injection[row]/float(groups)))));
    float x[Steps], sum=0.f;
    #pragma unroll
    for(int i=0;i<Steps;++i) {
        int j=i*256;
        x[i]=fmaf(gate,delta[m*Width+t+j],state[offset+j]);
        state[offset+j]=x[i];
        sum=fmaf(x[i],x[i],sum);
    }
    __shared__ float partial[8];
    sum=quant::d_warp_sum(sum);
    if(!(t&31)) partial[t>>5]=sum;
    __syncthreads();
    if(t<32) {
        float total=quant::d_warp_sum(t<8?partial[t]:0.f);
        if(t==0) partial[0]=rsqrtf(total/float(Width)+epsilon);
    }
    __syncthreads();
    float inv=partial[0];
    #pragma unroll
    for(int i=0;i<Steps;++i) {
        const int col = g * Width + t + i * 256;
        const float val = x[i] * inv * weight[col];
        normalized[offset + i * 256] = val;
        if constexpr (Pack) {
            quant::quantize_warp_32(val, acts + size_t(m) * act_stride + (col >> 5), t & 31);
        }
    }
}
}
