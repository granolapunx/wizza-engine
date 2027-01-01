#pragma once
#include <cuda_runtime.h>

namespace wizza::runtime {
// Each projection writes an unweighted value to a unique union slot.
// Keep the serial FMA order per output, independent of CTA completion order.
// No floating-point atomics. The logits workspace is dead until the LM head.
template<class Hit>
__global__ void ordered_expert_sum(const Hit* hits, int limit, const float* projection,
                                   const float* shared, const float* gate, float* out, int H, int M) {
    const int col=blockIdx.x*blockDim.x+threadIdx.x;
    if(col>=H) return;
    float sum[8]={};
    const int n=hits[0].total;
    for(int j=0;j<limit;++j) {
        const Hit &h=hits[j];
        if(!h.cnt) break;
        for(int k=0;k<h.cnt;++k) {
            int row=h.rows[k];
            sum[row]+=h.wts[k]*projection[size_t(h.mid_off+k)*H+col];
        }
        if(h.mid_off+h.cnt>=n) break;
    }
    for(int r=0;r<M;++r) {
        int i=r*H+col;
        out[i]=sum[r]+gate[r]*shared[i];
    }
}
}
