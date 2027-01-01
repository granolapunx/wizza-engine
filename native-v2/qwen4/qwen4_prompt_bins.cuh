#pragma once
namespace wizza::qwen4 {
// Batch adjacent router packets even if GDN/QSA must advance in smaller units.
// Only the experts run out of token order. Preserve the original per-row
// accumulation order independently of the scatter order in each bucket.
struct PromptBins {
    static constexpr int tile=512;
    int *ids,*order,*inverse;
    float *scores,*shared,*shared_gate,*inj,*mid,*parts;
    quant::QAct32 *input,*hidden;
    GpuHitDesc *groups;
    bool bind(runtime::SpanArena &pool,int h,int c,int f,int k,int e) {
        auto a=pool;
        int n=tile*k;
        ids=a.get<int>(n);order=a.get<int>(n);inverse=a.get<int>(n);
        scores=a.get<float>(n);shared=a.get<float>(tile*h);
        shared_gate=a.get<float>(tile);inj=a.get<float>(tile*c);
        input=a.get<quant::QAct32>(tile*(h/32));
        hidden=a.get<quant::QAct32>(n*(f/32));
        mid=a.get<float>(n*f);parts=a.get<float>(n*h);
        groups=a.get<GpuHitDesc>(n/8+e);
        if(a.offset>a.limit) return false;
        pool=a;
        return true;
    }
};
__global__ void save_packet(PromptBins b,int r,int h,int c,int used,const int *ids,
                             const float *w,const quant::QAct32 *x,int pitch,
                             const float *s,const float *g,const float *inj) {
    int j=threadIdx.x+blockIdx.x*blockDim.x,m=blockIdx.y;
    if(j<h) b.shared[(r+m)*h+j]=s[m*h+j];
    if(j<h/32) b.input[(r+m)*(h/32)+j]=x[m*pitch+j];
    if(j<c) b.inj[(r+m)*c+j]=inj[m*c+j];
    if(!j) b.shared_gate[r+m]=g[m];
    if(j>=used) return;
    int i=m*used+j;
    b.ids[r*used+i]=ids[i]; b.scores[r*used+i]=w[i];
    int first=i;
    for(int a=0;a<i;++a) if(ids[a]==ids[i]){first=a;break;}
    int rank=0;
    for(int a=0;a<used;++a){
        int id=ids[m*used+a];
        for(int t=0;t<first;++t) if(ids[t]==id){++rank;break;}
    }
    b.order[(r+m)*used+rank]=r*used+i;
}
__global__ void bucket_packet(PromptBins b,int n,int experts,const uint8_t *const *slots) {
    __shared__ int count[512],begin[512],group[512];
    int t=threadIdx.x;
    count[t]=0;
    __syncthreads();
    for(int i=t;i<n;i+=512) atomicAdd(&count[b.ids[i]],1);
    __syncthreads();
    if(t<experts){
        int token=0,head=0;
        for(int i=0;i<t;++i) { token+=count[i];head+=(count[i]+7)/8; }
        begin[t]=token;group[t]=head;
        for(int j=0;j<count[t];j+=8){
            auto &x=b.groups[head+j/8];
            x.base=slots[t];x.cnt=min(8,count[t]-j);x.mid_off=token+j;
        }
    }
    __syncthreads();
    count[t]=0;
    if(!t)b.groups[0].total=n;
    __syncthreads();
    for(int i=t;i<n;i+=512){
        int id=b.ids[i], local=atomicAdd(&count[id],1);
        b.inverse[i]=begin[id]+local;
        b.groups[group[id]+local/8].rows[local%8]=i/8;
    }
}
template<int Type>
__global__ void project_packet(PromptBins b,size_t offset,int pitch,int f,int h) {
    const auto &d=b.groups[blockIdx.y];
    int row=blockIdx.x*8+(threadIdx.x>>4), lane=threadIdx.x&15;
    if(!d.cnt || row>=h) return;
    const quant::QAct32 *act[8];
    float sum[8]={};
    #pragma unroll
    for(int j=0;j<8;++j)
        act[j]=b.hidden+(d.mid_off+min(j,d.cnt-1))*(f/32);
    quant::warp_gemv_row_dp4a<Type,8>(d.base+offset+size_t(row)*pitch,f,act,sum,lane);
    #pragma unroll
    for(int j=0;j<8;++j){
        float v=sum[j];
        #pragma unroll
        for(int step=8;step;step>>=1) v+=__shfl_xor_sync(0xffffffff,v,step);
        if(!lane && j<d.cnt) b.parts[(d.mid_off+j)*h+row]=v;
    }
}
__global__ void merge_packet(PromptBins b,float *state,int h,int c) {
    int j=blockIdx.x*blockDim.x+threadIdx.x,r=blockIdx.y;
    if(j>=h)return;
    float x=0.f;
    #pragma unroll
    for(int k=0;k<8;++k){
        int i=b.order[r*8+k];
        x+=b.scores[i]*b.parts[b.inverse[i]*h+j];
    }
    x+=b.shared_gate[r]*b.shared[r*h+j];
    for(int a=0;a<c;++a)
        state[(r*c+a)*h+j]+=(2.f*d_sigmoid(b.inj[r*c+a]/float(c)))*x;
}
}
