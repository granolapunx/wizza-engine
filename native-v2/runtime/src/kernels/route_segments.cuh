#pragma once

namespace wizza::runtime {
// Sort by expert for the grouped GEMM, save an inverse permutation in
// the now-dead router IDs. No second route matrix is needed.
__global__ void index_routes(int *ids,int *cursor,int *token,int routes,int used) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=routes) return;
    int dst=atomicAdd(cursor+ids[i],1);
    ids[i]=dst;
    token[dst]=i/used;
}

// Clip tiles at both ends. In particular a tile starting before the arena
// boundary cannot write a suffix into the following activation buffer.
__global__ void plan_segment(const int* offsets,int first,int experts,int skip,int capacity,
                             MoeTile *out,int *count) {
    const int lo=offsets[first]+skip, hi=min(lo+capacity,offsets[first+experts]);
    int n=0;
    for(int e=0;e<experts && lo<hi;++e) {
        int i=max(lo,offsets[first+e]), end=min(hi,offsets[first+e+1]);
        for(;i<end;i+=64) out[n++]={e,i,i-lo,min(end-i,64)};
    }
    *count=n;
}

// Each warp owns one token. Sort the local contributions by expert rank
// (their global row in the permutation) even if dispatch within one expert
// was unordered. Warp lanes traverse the same ordered FP32 sum. Unlike
// atomicAdd, repeated runs have no scheduling-dependent addition order.
__global__ void fold_segment(const int *offsets,int first,int experts,int skip,int capacity,
        const int *reverse,const float *weight,int used,int rows,int width,
        const float *values,float *out) {
    const int lo=offsets[first]+skip,hi=min(lo+capacity,offsets[first+experts]);
    if(lo>=hi) return;
    const int tid=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31;
    if(tid>=rows) return;
    const int id=tid*used+min(lane,used-1);
    int route=reverse[id];
    float scale=weight[id];
    unsigned mask=__ballot_sync(0xffffffff,lane<used && route>=lo && route<hi);
    if(!mask) return;
    const int base=tid*width;
    for(int i=lane*4;i<width;i+=128) {
        float4 v=*reinterpret_cast<const float4*>(out+base+i);
        unsigned bits=mask;
        while(bits) {
            unsigned tail=bits;
            int best=__ffs(bits)-1;
            int k=__shfl_sync(0xffffffff,route,best);
            while((tail&=tail-1)) {
                int j=__ffs(tail)-1;
                int other=__shfl_sync(0xffffffff,route,j);
                if(other<k) {best=j;k=other;}
            }
            float w=__shfl_sync(0xffffffff,scale,best);
            float4 x=*reinterpret_cast<const float4*>(values+(k-lo)*width+i);
            v.x=__fadd_rn(v.x,__fmul_rn(w,x.x));
            v.y=__fadd_rn(v.y,__fmul_rn(w,x.y));
            v.z=__fadd_rn(v.z,__fmul_rn(w,x.z));
            v.w=__fadd_rn(v.w,__fmul_rn(w,x.w));
            bits&=~(1u<<best);
        }
        *reinterpret_cast<float4*>(out+base+i)=v;
    }
}
}
