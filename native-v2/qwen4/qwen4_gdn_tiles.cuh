#pragma once

// A warp owns 32 value columns for the lifetime of the tile. Reuse the 128
// state elements across rows and keep the reference per-column FMA order.
// The four column blocks communicate only through the gated output epilogue.
namespace wizza::qwen4 {
__global__ void gdn_columns(const float *qkv,const float *alpha,const float *beta,
                            const float *a,const float *bias,const float *src,
                            float *dst,float *out,int kh,int vh,int rows,int pitch) {
    const int h=blockIdx.x, lane=threadIdx.x, col=blockIdx.y*32+lane;
    const int base=h*16384+col;
    float state[128];
    __shared__ float q[128],k[128];
#pragma unroll
    for(int i=0;i<128;++i) state[i]=src[base+i*128];
    for(int r=0;r<rows;++r) {
        auto x=qkv+r*pitch;
        float qsum=0,ksum=0;
#pragma unroll
        for(int z=0;z<128;z+=32) {
            int i=lane+z, ix=(h%kh)*128+i;
            float u=x[ix],v=x[kh*128+ix];
            q[i]=u; k[i]=v;
            qsum+=quant::d_warp_sum(u*u);
            ksum+=quant::d_warp_sum(v*v);
        }
        float fq=rsqrtf(__shfl_sync(0xffffffff,qsum,0)+1e-6f)*rsqrtf(float(pitch/(2*kh+vh)));
        float fk=rsqrtf(__shfl_sync(0xffffffff,ksum,0)+1e-6f);
#pragma unroll
        for(int i=lane;i<128;i+=32) { q[i]*=fq; k[i]*=fk; }
        __syncwarp();
        float decay=expf(a[h]*d_softplus(alpha[r*vh+h]+bias[h]));
        float b=d_sigmoid(beta[r*vh+h]);
        float acc=0;
#pragma unroll
        for(int i=0;i<128;++i) {
            state[i]*=decay;
            acc=fmaf(state[i],k[i],acc);
        }
        float delta=(x[(2*kh+h)*128+col]-acc)*b;
        float o=0;
#pragma unroll
        for(int i=0;i<128;++i) {
            state[i]=fmaf(k[i],delta,state[i]);
            o=fmaf(state[i],q[i],o);
        }
        out[(r*vh+h)*128+col]=o;
        __syncwarp();
    }
#pragma unroll
    for(int i=0;i<128;++i) dst[base+i*128]=state[i];
}

// High-occupancy 4-warp cooperative GDN recurrence (32 state rows/warp -> 0 local-memory spill!).
// Launch with grid = dim3(vh, 4), block = 128. Exact FP32 math across all rows in one launch.
__global__ void gdn_columns_fast(const float *__restrict__ qkv, const float *__restrict__ alpha,
                                 const float *__restrict__ beta, const float *__restrict__ a,
                                 const float *__restrict__ bias, const float *__restrict__ src,
                                 float *__restrict__ dst, float *__restrict__ out,
                                 int kh, int vh, int rows, int pitch) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int col = blockIdx.y * 32 + lane;
    const int i0 = wid * 32;
    const int base = h * 16384 + col;
    const float q_scale = rsqrtf(float(pitch / (2 * kh + vh)));
    const float ah = a[h];
    const float bh = bias[h];
    const int kh_off = (h % kh) * 128;
    const int v_off = (2 * kh + h) * 128 + col;

    float state[32];
    __shared__ float sq[128], sk[128];
    __shared__ float s_norm[8];
    __shared__ float s_red[4][33];

#pragma unroll
    for (int j = 0; j < 32; ++j) state[j] = src[base + (i0 + j) * 128];

    for (int r = 0; r < rows; ++r) {
        const float *x = qkv + size_t(r) * pitch;
        float u = x[kh_off + tid];
        float v = x[kh * 128 + kh_off + tid];
        float qs = quant::d_warp_sum(u * u);
        float ks = quant::d_warp_sum(v * v);
        if (lane == 0) { s_norm[wid] = qs; s_norm[4 + wid] = ks; }
        __syncthreads();
        float fq = rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f) * q_scale;
        float fk = rsqrtf(s_norm[4] + s_norm[5] + s_norm[6] + s_norm[7] + 1e-6f);
        sq[tid] = u * fq;
        sk[tid] = v * fk;
        __syncthreads();

        float decay = expf(ah * d_softplus(alpha[size_t(r) * vh + h] + bh));
        float b = d_sigmoid(beta[size_t(r) * vh + h]);
        float acc_p = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            state[j] *= decay;
            acc_p = fmaf(state[j], sk[i0 + j], acc_p);
        }
        s_red[wid][lane] = acc_p;
        __syncthreads();
        float acc = (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane]);
        float delta = (x[v_off] - acc) * b;

        float o_p = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            state[j] = fmaf(sk[i0 + j], delta, state[j]);
            o_p = fmaf(state[j], sq[i0 + j], o_p);
        }
        s_red[wid][lane] = o_p;
        __syncthreads();
        if (wid == 0) {
            out[(size_t(r) * vh + h) * 128 + col] =
                (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane]);
        }
    }
#pragma unroll
    for (int j = 0; j < 32; ++j) dst[base + (i0 + j) * 128] = state[j];
}

__global__ void gdn_gate(float *o,const float *z,const float *weight,float eps) {
    __shared__ float sums[4];
    int i=threadIdx.x, at=blockIdx.x*128+i;
    float x=o[at];
    float part=quant::d_warp_sum(x*x);
    if(!(i&31)) sums[i>>5]=part;
    __syncthreads();
    float inv=rsqrtf((sums[0]+sums[1]+sums[2]+sums[3])/128.f+eps);
    o[at]=(x*inv*weight[i])*d_sigmoid(z[at]);
}
}
