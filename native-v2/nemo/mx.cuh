// Wizza Nano: load an entire 17-byte MX block with five aligned words.
// A row length divisible by four guarantees the last read is in bounds.
// The scale is applied before the FMA, with the scalar warp reduction order.
__device__ __forceinline__ float mx_block_dot(const unsigned *row,int j,const float *x,float acc) {
    const unsigned *b=row+4*j+(j>>2);
    unsigned r[5],v[4];
#pragma unroll
    for(int i=0;i<5;i++) r[i]=b[i];
    int shift=8*(j&3);
    float d=e8m0_to_fp32_half((r[0]>>shift)&255);
#pragma unroll
    for(int i=0;i<4;i++)v[i]=__funnelshift_rc(r[i],r[i+1],shift+8);
#pragma unroll
    for(int k=0;k<2;k++) {
#pragma unroll
        for(int i=0;i<4;i++) {
            unsigned p=v[i]>>(4*k);
            unsigned pick=(p&7)|((p>>4)&0x70)|((p>>8)&0x700)|((p>>12)&0x7000);
            unsigned mags=__byte_perm(0x03020100,0x0c080604,pick);
            unsigned mask=~__vcmpeq4(p&0x08080808u,0);
            unsigned values=__vsub4(mags^mask,mask);
            float4 act=reinterpret_cast<const float4*>(x)[4*k+i];
            acc=fmaf(act.x,d*int8_t(values),acc);
            acc=fmaf(act.y,d*int8_t(values>>8),acc);
            acc=fmaf(act.z,d*int8_t(values>>16),acc);
            acc=fmaf(act.w,d*int8_t(values>>24),acc);
        }
    }
    return acc;
}

