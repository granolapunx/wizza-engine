// Muse prefill. One warp computes 16 GQA query heads for one token.
// Online softmax over 16 keys. FP32 normalization and PV accumulation.
// FP16 MMA changes rounding. Kept opt-in until target-logit parity holds.
#pragma once
__device__ __forceinline__ unsigned muse_fp_pair(float a,float b) {
    return unsigned(__half_as_ushort(__float2half_rn(a))) | (unsigned(__half_as_ushort(__float2half_rn(b)))<<16);
}
__device__ __forceinline__ void muse_mma16(float *d,const unsigned *a,unsigned b0,unsigned b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
        : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
#endif
}

__global__ void muse_tc_prefill(const float *q,const float *gate,
    const half *ks,const half *vs,half *const *kp,half *const *vp,
    int8_t *const *k8,int8_t *const *v8,half *const *sc_k,half *const *sc_v,
    float *fp,Act *out,const int *pos,int rows,int window,int ring,
    int q8,float scale,int write_fp) {
#if __CUDA_ARCH__ >= 800
    __shared__ alignas(16) half key[16][136], val[16][136];
    __shared__ float result[4][16][128];
    const int i=threadIdx.x,w=i>>5,l=i&31,g=l>>2,j=l&3;
    const int kv=blockIdx.y,t0=4*blockIdx.x,t=t0+w;
    const int base=*pos,at=base+t,start=window?max(0,at-window+1):0;
    const int lo=window?max(0,base+t0-window+1):0,hi=base+min(rows,t0+4);
    unsigned aq[8][4];
#pragma unroll
    for(int u=0;u<8;++u){
#pragma unroll
        for(int z=0;z<4;++z){
            int col=16*u+2*j+(z/2)*8;
            const float *a=q+size_t(min(t,rows-1))*P+(16*kv+g+(z%2)*8)*128+col;
            aq[u][z]=muse_fp_pair(a[0]*scale,a[1]*scale);
        }
    }
    float mxv[2]={-1.e30f,-1.e30f},den[2]={},acc[16][4]={};
    for(int k0=lo;k0<hi;k0+=16){
        for(int idx=i;idx<256;idx+=128){
            int row=idx/16,col=(idx%16)*8,p=k0+row;
            if(p>=hi){
                *reinterpret_cast<uint4*>(key[row]+col)=make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(val[row]+col)=make_uint4(0,0,0,0);
                continue;
            }
            int pg=p>>KV_PAGE_SHIFT;
            int h=2*(ring?p%ring:p&KV_PAGE_MASK)+kv;
            int off=h*128+col;
            if(q8){
                int sc=h*4+col/32;
                load_kv8_to_sh(key[row]+col,nullptr,k8[pg]+off,sc_k[pg][sc],1);
                load_kv8_to_sh(val[row]+col,nullptr,v8[pg]+off,sc_v[pg][sc],1);
            }else{
                *reinterpret_cast<uint4*>(key[row]+col)=__ldg(reinterpret_cast<const uint4*>((ring?ks:kp[pg])+off));
                *reinterpret_cast<uint4*>(val[row]+col)=__ldg(reinterpret_cast<const uint4*>((ring?vs:vp[pg])+off));
            }
        }
        __syncthreads();
        float scores[2][4]={};
#pragma unroll
        for(int u=0;u<8;++u){
#pragma unroll
            for(int h=0;h<2;++h){
                const unsigned *b=reinterpret_cast<const unsigned*>(key[g+8*h]+16*u+2*j);
                muse_mma16(scores[h],aq[u],b[0],b[4]);
            }
        }
        unsigned prob[4];
#pragma unroll
        for(int r=0;r<2;++r){
            float a=mxv[r],s[4];
#pragma unroll
            for(int z=0;z<4;++z){
                int p=k0+8*(z/2)+2*j+z%2;
                s[z]=(p>=start && p<=at && p<hi)?scores[z/2][2*r+z%2]:-INFINITY;
                a=fmaxf(a,s[z]);
            }
            a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,1));
            a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,2));
            float alpha=expf(mxv[r]-a);
            mxv[r]=a;
            float total=0;
#pragma unroll
            for(int z=0;z<4;++z){s[z]=expf(s[z]-a);total+=s[z];}
            total+=__shfl_xor_sync(0xffffffff,total,1);
            total+=__shfl_xor_sync(0xffffffff,total,2);
            den[r]=den[r]*alpha+total;
            prob[r]=muse_fp_pair(s[0],s[1]);
            prob[r+2]=muse_fp_pair(s[2],s[3]);
#pragma unroll
            for(int h=0;h<16;++h){
                acc[h][2*r]*=alpha;
                acc[h][2*r+1]*=alpha;
            }
        }
#pragma unroll
        for(int h=0;h<16;++h){
            int c=8*h+g;
            unsigned b0=muse_fp_pair(val[2*j][c],val[2*j+1][c]);
            unsigned b1=muse_fp_pair(val[2*j+8][c],val[2*j+9][c]);
            muse_mma16(acc[h],prob,b0,b1);
        }
        __syncthreads();
    }
    if(t>=rows)return;
#pragma unroll
    for(int h=0;h<16;++h)
#pragma unroll
        for(int z=0;z<4;++z)
            result[w][g+8*(z/2)][8*h+2*j+z%2]=acc[h][z]/den[z/2];
    __syncwarp();
    for(int k=0;k<64;++k){
        int off=(kv*64+k)*32+l;
        float v=result[w][k/4][32*(k%4)+l]*sig(gate[size_t(t)*P+off]);
        if(write_fp)fp[size_t(t)*P+off]=v;
        quant_warp_write(v,out+size_t(kv*64+k)*ACT_T_STRIDE+t,l);
    }
#endif
}
