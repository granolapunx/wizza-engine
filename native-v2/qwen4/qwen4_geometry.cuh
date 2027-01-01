// Wizza Native: choose compiled primitives only when the parsed target agrees.
// Formats for gate, up, down and drafter remain independent of these shapes.
#pragma once
#include "qwen4_kernels.cuh"

namespace wizza::qwen4::geometry {
enum class Profile { Dynamic, Qwen40, Flash48 };
template<int Layers, int Width, int Experts, int Routes>
struct Shape {
    static constexpr int layers=Layers, width=Width, experts=Experts, routes=Routes;
    template<class D> static bool matches(const D &d) {
        return d.n_layers==layers && d.H==width && d.hc_count==4 &&
               d.n_experts==experts && d.n_used==routes;
    }
};
using Qwen = Shape<40,2048,256,8>;
using Flash = Shape<48,2560,512,10>;
template<class D> inline Profile resolve(const D &d, bool enabled) {
    if(enabled && Qwen::matches(d)) return Profile::Qwen40;
    if(enabled && Flash::matches(d)) return Profile::Flash48;
    return Profile::Dynamic;
}
inline const char *name(Profile p) {
    return p==Profile::Qwen40 ? "Qwen40" : p==Profile::Flash48 ? "Flash48" : "dynamic";
}

// Keep a thread's 8 or 10 values live through both reductions. Same FP32
// grouping, FMA order and division as the reference, including in-place PLE.
template<class S,bool Pack=false> __global__ void norm4(const float *x,const float *w,float *y,
        float eps,quant::QAct32 *acts=nullptr,int stride=0) {
    constexpr int N=S::width/256;
    const int t=threadIdx.x, lane=t&31, warp=t>>5;
    const int col=blockIdx.x*S::width+t, offset=blockIdx.y*4*S::width+col;
    float values[N],ss=0;
    #pragma unroll
    for(int j=0;j<N;j++) {
        values[j]=x[offset+j*256];
        ss=fmaf(values[j],values[j],ss);
    }
    __shared__ float partial[8];
    ss=quant::d_warp_sum(ss);
    if(!lane) partial[warp]=ss;
    __syncthreads();
    if(!warp) {
        float s=quant::d_warp_sum(lane<8?partial[lane]:0.f);
        if(!lane) partial[0]=rsqrtf(s/float(S::width)+eps);
    }
    __syncthreads();
    float scale=partial[0];
    #pragma unroll
    for(int j=0;j<N;j++) {
        const float value=values[j]*scale*w[col+j*256];
        y[offset+j*256]=value;
        if constexpr(Pack)
            quant::quantize_warp_32(value,acts+blockIdx.y*stride+((col+j*256)>>5),lane);
    }
}

// Preserve softmax rounding before ranking. Only nonnegative normalized
// probabilities are compared as unsigned integers. Zero is reserved for a
// consumed entry. Select the smallest expert ID on ties, including underflow.
template<class S> __global__ void router(const float *logits,int *ids,float *weights,
        const uint8_t *const *slots,unsigned *masks) {
    constexpr int E=S::experts, K=S::routes;
    constexpr unsigned all=0xffffffffu;
    const int t=threadIdx.x, warp=t>>5, lane=t&31, row=blockIdx.x;
    __shared__ float mx[8], sums[8], expval[E];
    float v[E/256], a=-1e30f;
    #pragma unroll
    for(int j=0;j<E/256;j++) {
        v[j]=logits[row*E+t+j*256];
        a=fmaxf(a,v[j]);
    }
    a=quant::d_warp_max(a);
    if(!lane) mx[warp]=a;
    __syncthreads();
    if(!warp) {
        float b=quant::d_warp_max(lane<8?mx[lane]:-1e30f);
        if(!lane) mx[0]=b;
    }
    __syncthreads();
    float sum=0;
    #pragma unroll
    for(int j=0;j<E/256;j++) {
        float p=expf(v[j]-mx[0]);
        expval[t+j*256]=p;
        sum+=p;
    }
    sum=quant::d_warp_sum(sum);
    if(!lane) sums[warp]=sum;
    __syncthreads();
    if(warp) return;
    float z=quant::d_warp_sum(lane<8?sums[lane]:0.f);
    float inv=1.f/__shfl_sync(all,z,0);
    unsigned keys[E/32];
    #pragma unroll
    for(int j=0;j<E/32;j++) keys[j]=__float_as_uint(expval[lane+j*32]*inv)+1u;
    float mass=0.f, selected=0.f;
    int id=0;
    #pragma unroll 1
    for(int k=0;k<K;k++) {
        unsigned top=0;
        #pragma unroll
        for(int j=0;j<E/32;j++) top=max(top,keys[j]);
        #if __CUDA_ARCH__ >= 800
        top=__reduce_max_sync(all,top);
        #else
        for(int i=16;i;i>>=1) top=max(top,__shfl_xor_sync(all,top,i));
        #endif
        int best=E;
        #pragma unroll
        for(int j=E/32-1;j>=0;j--) if(keys[j]==top) best=lane+j*32;
        #if __CUDA_ARCH__ >= 800
        best=__reduce_min_sync(all,best);
        #else
        for(int i=16;i;i>>=1) best=min(best,__shfl_xor_sync(all,best,i));
        #endif
        #pragma unroll
        for(int j=0;j<E/32;j++) if(best==lane+j*32) keys[j]=0;
        float p=__uint_as_float(top-1u);
        mass+=p;
        if(lane==k) {id=best;selected=p;}
    }
    if(lane<K) {
        ids[row*K+lane]=id;
        weights[row*K+lane]=selected*(mass>0.f?1.f/mass:1.f);
    }
    if(masks) {
        unsigned bits=__ballot_sync(all,lane<K && slots[id]!=nullptr);
        if(!lane) masks[row]=bits;
    }
}

// Each top-K row has unique IDs. One bit per token suffices for a route.
// Prefixing live routes and leaders together preserves first occurrence order
// and the exact intermediate offsets of the generic descriptor format.
template<class S> __global__ void group_hits(const int *ids,const float *weights,
        const uint8_t *const *slots,GpuHitDesc *hits,int count) {
    constexpr int K=S::routes, E=S::experts, W=(16*K+31)/32;
    __shared__ unsigned rows[E], owner[E], totals[W];
    int t=threadIdx.x, warp=t/32, lane=t%32;
    for(int i=t;i<E;i+=32*W) rows[i]=0;
    __syncthreads();
    int e=t<count?ids[t]:0, row=t/K;
    const uint8_t *base=t<count?slots[e]:nullptr;
    if(t<count) hits[t].cnt=0;
    if(base) atomicOr(&rows[e],1u<<row);
    __syncthreads();
    unsigned mask=base?rows[e]:0, earlier=mask & ((1u<<row)-1);
    bool leader=base && !earlier;
    unsigned item=leader?(256u+__popc(mask)):0;
    unsigned prefix=item;
    #pragma unroll
    for(int i=1;i<32;i*=2) {
        unsigned v=__shfl_up_sync(0xffffffffu,prefix,i);
        if(lane>=i) prefix+=v;
    }
    if(lane==31) totals[warp]=prefix;
    __syncthreads();
    #pragma unroll
    for(int w=0;w<W-1;w++) if(warp>w) prefix+=totals[w];
    if(t==32*W-1) hits[0].total=prefix&255u;
    if(leader) {
        unsigned start=prefix-item;
        owner[e]=start>>8;
        auto &h=hits[start>>8];
        h.base=base;
        h.mid_off=start&255u;
        h.cnt=item&255u;
    }
    __syncthreads();
    if(base) {
        auto &h=hits[owner[e]];
        int j=__popc(earlier);
        h.rows[j]=row;
        h.wts[j]=weights[t];
    }
}

// Keep normalized FP32 values for HC mix while emitting the identical
// activation blocks directly from registers for int-dot projections.
inline void norm_pack(Profile p,int rows,cudaStream_t st,const float *x,const float *w,
                      float *y,float eps,quant::QAct32 *a,int stride) {
    dim3 grid(4,rows);
    if(p==Profile::Qwen40) norm4<Qwen,true><<<grid,256,0,st>>>(x,w,y,eps,a,stride);
    else norm4<Flash,true><<<grid,256,0,st>>>(x,w,y,eps,a,stride);
}

inline void norm(Profile p,int m,cudaStream_t st,const float *x,const float *w,float *y,
                 int groups,int width,int stride,float eps) {
    dim3 grid(groups,m);
    if(p==Profile::Qwen40 && width==Qwen::width && groups==4 && stride==4*width)
        norm4<Qwen><<<grid,256,0,st>>>(x,w,y,eps);
    else if(p==Profile::Flash48 && width==Flash::width && groups==4 && stride==4*width)
        norm4<Flash><<<grid,256,0,st>>>(x,w,y,eps);
    else k_group_rmsnorm<<<grid,256,0,st>>>(x,w,y,groups,width,stride,eps);
}
inline void route(Profile p,int m,cudaStream_t st,const float *x,int e,int k,int stride,
                  int *ids,float *w,const uint8_t *const *slots=nullptr,unsigned *masks=nullptr) {
    if(p==Profile::Qwen40 && e==Qwen::experts && k==Qwen::routes && stride==e)
        router<Qwen><<<m,256,0,st>>>(x,ids,w,slots,masks);
    else if(p==Profile::Flash48 && e==Flash::experts && k==Flash::routes && stride==e)
        router<Flash><<<m,256,0,st>>>(x,ids,w,slots,masks);
    else k_moe_router_topk<<<m,256,0,st>>>(x,e,k,stride,ids,w,slots,masks);
}
inline void group(Profile p,cudaStream_t st,const int *ids,const float *w,
                  const uint8_t *const *slots,GpuHitDesc *out,int used,int count) {
    if(p==Profile::Qwen40 && used==Qwen::routes && count<=128)
        group_hits<Qwen><<<1,128,0,st>>>(ids,w,slots,out,count);
    else if(p==Profile::Flash48 && used==Flash::routes && count<=160)
        group_hits<Flash><<<1,160,0,st>>>(ids,w,slots,out,count);
    else k_route_union<<<1,160,0,st>>>(ids,w,slots,out,used,count);
}
} // namespace wizza::qwen4::geometry
