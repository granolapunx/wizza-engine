#pragma once
// Each CTA owns exactly one activation quantization group. Grouping is by
// physical expert address, while writes keep each token's original top-k slot.
// Input and output quant buffers must be disjoint until all CTAs finish.
template<int Q,int M,bool Signed>
__device__ __forceinline__ void fused_up_tile(
    W w,const float *x,const Act *in,float *y,Act *out,const ExpGroups *groups,
    int g,int first,int count,float *tile,const uint2 *lut) {
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int tid[M],expert[M];
#pragma unroll
    for(int t=0;t<M;++t){
        const int slot=first+min(t,count-1);
        tid[t]=groups->rows[g][slot];
        expert[t]=groups->ks[g][slot];
    }
    const auto base=groups->up[g];
#pragma unroll 1
    for(int part=warp;part<32;part+=8){
        const int r=blockIdx.x*32+part;
        float accum[M]={};
        if(base){
            const byte_t *row=base+size_t(r)*w.bytes;
            if constexpr(Q==0 || Q==1 || Q==30 || Q==43){
#pragma unroll 4
                for(int j=lane;j<D;j+=32){
                    float v=Q==0 ? ((const float*)row)[j] :
                            Q==1 ? float(((const half*)row)[j]) :
                            Q==30 ? __uint_as_float(unsigned(((const uint16_t*)row)[j])<<16) :
                                    fast_fp8(row[j]);
#pragma unroll
                    for(int t=0;t<M;t++) accum[t]+=v*x[tid[t]*P+j];
                }
            } else if constexpr(Q==13 || Q==14 || Q==18 || Q==21 || Q==29 || Q==39){
                const float *src[M];
#pragma unroll
                for(int t=0;t<M;t++) src[t]=x+tid[t]*P;
                mixed_rows<Q,true>(w,row,src,accum,lane);
            } else if(lane<D/32){
                static_assert(D==768);
                const Act *a[M];
#pragma unroll
                for(int t=0;t<M;t++) a[t]=in+tid[t]*2048+lane;
                dot32_m<Q,M,Signed>(row,lane,a,accum,lut);
            }
        }
#pragma unroll
        for(int t=0;t<M;++t){
            const float v=sum(accum[t]);
            if(!lane && t<count) {
                if(out) tile[t*32+part]=v;
                else {
                    float z=fmaxf(0.f,16.f*tanhf(v/16.f));
                    y[tid[t]*P+expert[t]*F+r]=z*z;
                }
            }
        }
    }
    if(out){
        __syncthreads();
        if(warp<count){
            float z=fmaxf(0.f,16.f*tanhf(tile[threadIdx.x]/16.f));
            quant_warp_write(z*z,out+tid[warp]*2048+expert[warp]*(F/32)+blockIdx.x,lane);
        }
        __syncthreads();
    }
}
template<int Q,bool Signed=false>
__global__ void fused_up_kernel(W w,const float *x,const Act *in,float *y,Act *out,
                                const ExpGroups *groups,const uint2 *lut){
    int g=blockIdx.y;
    if(g>=groups->count) return;
    __shared__ float tile[128];
    int n=groups->deg[g];
    for(int b=0;b<n;b+=4){
        int m=min(4,n-b);
        if(m>=3) fused_up_tile<Q,4,Signed>(w,x,in,y,out,groups,g,b,m,tile,lut);
        else if(m==2) fused_up_tile<Q,2,Signed>(w,x,in,y,out,groups,g,b,2,tile,lut);
        else fused_up_tile<Q,1,Signed>(w,x,in,y,out,groups,g,b,1,tile,lut);
    }
}

// Compile the up format once. The down consumer selects FP32 or the exact
// Act layout here, then runs its own existing projection without requantizing.
#define NEMO_FUSION_TYPES(M) \
    M(0) M(1) M(2) M(3) M(6) M(7) M(8) M(10) M(11) M(12) M(13) M(14) \
    M(16) M(17) M(18) M(19) M(20) M(21) M(22) M(23) M(29) M(30) M(34) M(35) \
    M(39) M(40) M(41) M(42) M(43) M(143)
inline bool fusion_type(int type){
#define VALID(T) case T:
    switch(type){ NEMO_FUSION_TYPES(VALID) return true; default:return false; }
#undef VALID
}
inline bool fusion_pair(W up,W down){
    return !up.tiled && !down.tiled && up.n==D && up.m==F && down.n==F && down.m==D &&
           fusion_type(up.type) && fusion_type(down.type);
}
inline void launch_fused_up(W w,const float *x,const Act *a,float *y,Act *out,
                            const ExpGroups *groups,int rows,const uint2 *lut,cudaStream_t stream){
    dim3 grid(F/32,rows*K);
    if(w.type==16 && lut){
        fused_up_kernel<16,true><<<grid,256,0,stream>>>(w,x,a,y,out,groups,lut);
        return;
    }
#define DISPATCH(T) case T: fused_up_kernel<T><<<grid,256,0,stream>>>(w,x,a,y,out,groups,nullptr); break;
    switch(w.type){
        NEMO_FUSION_TYPES(DISPATCH)
        default:throw runtime_error("unsupported fused expert format");
    }
#undef DISPATCH
}
#undef NEMO_FUSION_TYPES

// Populate temporary probe slots from resident weights only. Do not touch
// router state, cache ages, the KV loan pool or any user activations.
__global__ void fusion_input(float *x){
    int j=threadIdx.x+blockIdx.x*256;
    x[blockIdx.z*P+j]=float((j*71+blockIdx.z*47)%251)/64.f-1.9375f;
}
__global__ void fusion_slots(const byte_t **slots,const byte_t *pool,int count,int pitch,int offset,int n){
    int j=threadIdx.x;
    if(j>=n*K)return;
    int t=j/K,k=j%K;
    int idx=(k+(k<3?0:t*(K-3)))%count;
    auto p=pool+size_t(idx)*pitch;
    slots[t*2*K+k]=p;
    slots[t*2*K+K+k]=p+offset;
}
__global__ void fusion_compare(const int *a,const int *b,int size,int stride,int *bad){
    int j=blockIdx.x*256+threadIdx.x;
    if(j<size && a[blockIdx.y*stride+j]!=b[blockIdx.y*stride+j])atomicExch(bad,1);
}
