#include "wizza/kernels/native_gr_norm.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace wizza::kernels {
namespace {
__device__ __forceinline__ float xor_total(float part) {
#pragma unroll
    for(int step=16;step;step>>=1)
        part+=__shfl_xor_sync(0xffffffffu,part,step);
    return part;
}

// For the common 1..4 values/thread case keep activations in registers.
// Include inactive lanes in the reduction with zero, without issuing a load.
template<int Threads,int Held>
__global__ void gamma_scale(const float* x,const float* gain,float* y,int width,float eps) {
    __shared__ float subtotal[Threads/32];
    const int tid=threadIdx.x, lane=tid&31;
    const size_t base=(size_t(blockIdx.y)*gridDim.x+blockIdx.x)*width;
    const size_t g=size_t(blockIdx.x)*width;
    float cached[Held ? Held : 1];
    float squares=0;
    if constexpr(Held>0) {
#pragma unroll
        for (int i=0;i<Held;++i) {
            const int col=tid+i*Threads;
            const float v=col<width ? x[base+col] : 0.f;
            cached[i]=v;
            squares+=v*v;
        }
    } else {
        for (size_t col=tid;col<size_t(width);col+=Threads) {
            const float v=x[base+col];
            squares+=v*v;
        }
    }
    const float sum=xor_total(squares);
    if (!lane) subtotal[tid/32]=sum;
    __syncthreads();
    const float rms=rsqrtf(xor_total(lane<Threads/32 ? subtotal[lane] : 0.f)/width+eps);
    if constexpr(Held>0) {
#pragma unroll
        for (int i=0;i<Held;++i) {
            const int col=tid+i*Threads;
            if (col<width) y[base+col]=(rms*cached[i])*gain[g+col];
        }
    } else {
        for (size_t col=tid;col<size_t(width);col+=Threads)
            y[base+col]=(rms*x[base+col])*gain[g+col];
    }
}
}

void native_gr_rms_norm_weighted_multi(const float* x,const float* gain,float* y,
                                      int width,int groups,int tokens,float eps,void* queue) {
    const auto alignment=uintptr_t(x)|uintptr_t(gain)|uintptr_t(y);
    if (!x || !gain || !y || (alignment&3) || width<1 || groups<1 || tokens<1 ||
        tokens>65535 || !std::isfinite(eps) || eps<0)
        throw std::invalid_argument("Invalid Wizza weighted RMS row layout");
    const dim3 blocks(groups,tokens);
    const auto stream=static_cast<cudaStream_t>(queue);
    if (width<=256) gamma_scale<256,1><<<blocks,256,0,stream>>>(x,gain,y,width,eps);
    else if (width<1024) gamma_scale<256,4><<<blocks,256,0,stream>>>(x,gain,y,width,eps);
    else if (width<=4096) gamma_scale<1024,4><<<blocks,1024,0,stream>>>(x,gain,y,width,eps);
    else gamma_scale<1024,0><<<blocks,1024,0,stream>>>(x,gain,y,width,eps);
    const auto rc=cudaGetLastError();
    if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void native_gr_rms_norm_weighted(const float* x,const float* gain,float* y,
                               int width,int groups,float eps,void* queue) {
    native_gr_rms_norm_weighted_multi(x,gain,y,width,groups,1,eps,queue);
}
}
