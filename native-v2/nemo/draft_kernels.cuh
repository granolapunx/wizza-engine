// DFlash2 draft. Only the target commits tokens or advances the recurrent state.
constexpr int B = 8; // max target rows per exact verification transaction
constexpr int MAX_DRAFT = 8;
constexpr int R = 1 + MAX_DRAFT; // anchor plus proposed tokens
static_assert(R<=16, "draft checkpoint block size");
__global__ void temporal(const float *x, const float *base, const float *dyn, float *out, int side, Act *qout = nullptr) {
    int i = threadIdx.x + blockIdx.x * 256, t = blockIdx.y;
    float r = 0;
    for (int k = 0; k <= t && k < 4; ++k)
        r += x[(t - k) * P + i] *
             (base[(side * 4 + k) * E + i] + dyn[t * P + side * 768 + k * 192 + i / 16]);
    if (side)
        out[t * P + i] += r;
    else {
        out[t * P + i] = r;
        if (qout) quant_warp_write(r, qout + t * 2048 + (i >> 5), i & 31);
    }
}
__global__ void swiglu(float *u, const float *g, Act *qout = nullptr) {
    int i = blockIdx.x * 256 + threadIdx.x;
    u += blockIdx.z * P; g += blockIdx.z * P;
    float v = u[i] * silu(g[i]);
    u[i] = v;
    if (qout) quant_warp_write(v, qout + blockIdx.z * 2048 + (i >> 5), i & 31);
}
// Normalize per head. Layers 0..3 use NeoX RoPE and a sliding window.
__global__ void dn(float *x, const float *scale, const int *step, int delta, bool rope) {
    x += blockIdx.z * P;
    if (delta) delta+=blockIdx.z;
    else step+=blockIdx.z;
    int i = threadIdx.x, j = blockIdx.x * 128;
    float a = x[j + i];
    a *= rsqrtf(blocksum(a * a) / 128 + 1e-6f) * scale[i];
    __shared__ float t[128];
    t[i] = a;
    __syncthreads();
    if (rope) {
        float angle = (*step + delta) * powf(10000.f, -float(i % 64) / 64);
        a = cosf(angle) * a + sinf(angle) * (i < 64 ? -t[i + 64] : t[i - 64]);
    }
    x[j + i] = a;
}
__global__ void inject_kv(half *kv, int cap, const int *step, const float *k, const float *v) {
    int i = blockIdx.x * 256 + threadIdx.x;
    step+=blockIdx.z; k+=blockIdx.z*P; v+=blockIdx.z*P;
    kv[size_t(*step % cap) * 2048 + i] = __float2half(i < 1024 ? k[i] : v[i - 1024]);
}
// Q8_0 draft L4 KV layout: 2176 bytes/tok = [0..1023] K int8, [1024..2047] V int8, [2048..2175] 64 half scales.
constexpr size_t DKV4_Q8_BYTES = 2176;
// Layer 4 only. The target KV format is independent. The compressed
// history is linear so only its unused tail can be lent to experts.
constexpr int DKV_RECENT = 4096;
constexpr size_t DKV4_Q4_BYTES = 1152;
__device__ __forceinline__ int draft_q4(float x, half scale) {
    int q = float(scale) ? __float2int_rn(__fdiv_rn(x, float(scale))) : 0;
    return max(-7,min(7,q)) + 8;
}
__global__ void inject_kv_q8(byte_t *kv, byte_t *cold, int cap, const int *step, const float *k, const float *v) {
    int g = blockIdx.x; // 0..31 (32 groups of 32 for 1024-dim K and V)
    int lane = threadIdx.x; // 0..31
    int tok_pos = step[blockIdx.z];
    const float *kb = k + blockIdx.z * P + g * 32;
    const float *vb = v + blockIdx.z * P + g * 32;
    byte_t *row = kv + size_t(tok_pos % cap) * DKV4_Q8_BYTES;
    half *sc = reinterpret_cast<half *>(row + 2048);

    float kv_i = kb[lane];
    float kd = mx(fabsf(kv_i)) / 127.f;
    half kdh = __float2half(kd);
    float kdf = float(kdh);
    int kq = kdf ? __float2int_rn(__fdiv_rn(kv_i, kdf)) : 0;
    kq = max(-127, min(127, kq));
    row[g * 32 + lane] = byte_t(int8_t(kq));
    if (!lane) sc[g] = kdh;

    float vv_i = vb[lane];
    float vd = mx(fabsf(vv_i)) / 127.f;
    half vdh = __float2half(vd);
    float vdf = float(vdh);
    int vq = vdf ? __float2int_rn(__fdiv_rn(vv_i, vdf)) : 0;
    vq = max(-127, min(127, vq));
    row[1024 + g * 32 + lane] = byte_t(int8_t(vq));
    if (!lane) sc[32 + g] = vdh;
    if (cold) {
        auto c = cold + size_t(tok_pos) * DKV4_Q4_BYTES;
        half k4 = __float2half(mx(fabsf(kv_i)) / 7.f);
        half v4 = __float2half(mx(fabsf(vv_i)) / 7.f);
        int a = draft_q4(kv_i,k4), b = draft_q4(vv_i,v4);
        int ka = __shfl_down_sync(0xffffffff,a,16), vb4 = __shfl_down_sync(0xffffffff,b,16);
        if (lane < 16) {
            c[g*16+lane] = byte_t(a | (ka<<4));
            c[512+g*16+lane] = byte_t(b | (vb4<<4));
        }
        if (!lane) {
            auto scales = reinterpret_cast<half *>(c+1024);
            scales[g] = k4;
            scales[32+g] = v4;
        }
    }
}
__device__ __forceinline__ float draft_read4(const byte_t *row, int g, int lane) {
    int bits = row[16*g + (lane & 15)];
    int val = ((bits >> ((lane >> 4)*4)) & 15) - 8;
    return float(val)*float(reinterpret_cast<const half *>(row+1024)[g]);
}
template<bool Mixed>
__global__ void df_attention_q8(const byte_t *cache, const byte_t *cold, int cap, const int *step, const float *q,
                                const float *k, const float *v, float *out, bool local) {
    int h = blockIdx.x, t = blockIdx.y, f = h / 3 * 128, j = threadIdx.x, w = j / 32, lane = j % 32;
    int gb = f >> 5; // 0, 4, 8, ...
    int pos = *step + 1, first = max(0, pos - cap + (local ? t + 1 : 0));
    float query[4], acc[4] = {}, hi = -INFINITY, denom = 0;
#pragma unroll
    for (int a = 0; a < 4; ++a) query[a] = q[t * P + h * 128 + lane + 32 * a];
    int i = first + w;
    for (; i + 24 < pos; i += 32) {
        float keys[4][4], vals[4][4];
#pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
            int token = i + tt * 8;
            if (Mixed && token < pos - DKV_RECENT) {
                auto src = cold + size_t(token)*DKV4_Q4_BYTES;
#pragma unroll
                for (int a=0; a<4; ++a) {
                    keys[tt][a] = draft_read4(src,gb+a,lane);
                    vals[tt][a] = draft_read4(src,gb+32+a,lane);
                }
                continue;
            }
            const byte_t *row = cache + size_t(Mixed ? token % DKV_RECENT : token % cap) * DKV4_Q8_BYTES;
            const half *sc = reinterpret_cast<const half *>(row + 2048);
#pragma unroll
            for (int a = 0; a < 4; ++a) {
                float dk = float(sc[gb + a]);
                float dv = float(sc[32 + gb + a]);
                keys[tt][a] = float(int8_t(row[f + a * 32 + lane])) * dk;
                vals[tt][a] = float(int8_t(row[1024 + f + a * 32 + lane])) * dv;
            }
        }
#pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
            float dot = 0;
#pragma unroll
            for (int a = 0; a < 4; ++a) dot += query[a] * keys[tt][a];
            float score = sum(dot) * 0.08838834764831845f;
            float nm = fmaxf(hi, score), scale = expf(hi - nm), weight = expf(score - nm);
            denom = denom * scale + weight;
#pragma unroll
            for (int a = 0; a < 4; ++a) acc[a] = acc[a] * scale + weight * vals[tt][a];
            hi = nm;
        }
    }
    for (; i < pos + int(gridDim.y); i += 8) {
        // At most 24 prefix rows remain here, all recent.
        const byte_t *row = (i < pos) ? (cache + size_t(Mixed ? i % DKV_RECENT : i % cap) * DKV4_Q8_BYTES) : nullptr;
        const half *sc = row ? reinterpret_cast<const half *>(row + 2048) : nullptr;
        float dot = 0;
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            float kv_val = row ? float(int8_t(row[f + a * 32 + lane])) * float(sc[gb + a])
                               : k[(i - pos) * P + f + lane + 32 * a];
            dot += query[a] * kv_val;
        }
        float score = sum(dot) * 0.08838834764831845f;
        float nm = fmaxf(hi, score), scale = expf(hi - nm), weight = expf(score - nm);
        denom = denom * scale + weight;
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            float value = row ? float(int8_t(row[1024 + f + a * 32 + lane])) * float(sc[32 + gb + a])
                              : v[(i - pos) * P + f + lane + 32 * a];
            acc[a] = acc[a] * scale + weight * value;
        }
        hi = nm;
    }
    __shared__ float values[8][128], m[8], z[8];
    if (!lane) { m[w] = hi; z[w] = denom; }
#pragma unroll
    for (int a = 0; a < 4; ++a) values[w][lane + 32 * a] = acc[a];
    __syncthreads();
    if (j < 128) {
        float mxv = m[0], r = 0, d = 0;
#pragma unroll
        for (int a = 1; a < 8; ++a) mxv = fmaxf(mxv, m[a]);
#pragma unroll
        for (int a = 0; a < 8; ++a) {
            float s = expf(m[a] - mxv);
            d += s * z[a]; r += s * values[a][j];
        }
        out[t * P + h * 128 + j] = r / d;
    }
}
__global__ void pairwise(const float *gate, const float *prev, const float *next, float *score) {
    int j = threadIdx.x, t = blockIdx.x;
    float x = blocksum(gate[j] * prev[j] * next[t * 256 + j]);
    if (!j)
        score[t] = x;
}
// Draft-only attention. Position is read on device so replaying a captured
// graph at another position cannot freeze the rotary angle or KV length.
__global__ void df_attention(const half *cache,int cap,const int *step,const float *q,
                             const float *k,const float *v,float *out,bool local) {
    int h=blockIdx.x, t=blockIdx.y, f=h/3*128, j=threadIdx.x, w=j/32, lane=j%32;
    int pos=*step+1, first=max(0,pos-cap+(local?t+1:0));
    // Eight warps process disjoint positions with an online softmax. The
    // drafter may propose different ids; every accepted id is target-checked.
    float query[4], acc[4]={}, hi=-INFINITY, denom=0;
#pragma unroll
    for (int a=0;a<4;++a) query[a]=q[t*P+h*128+lane+32*a];
    // Stage four independent cache loads before updating the online
    // softmax in its original order. Preserve the sliding window boundary.
    int i=first+w;
    for(;i+24<pos;i+=32) {
        float keys[4][4],vals[4][4];
#pragma unroll
        for(int t=0;t<4;t++) {
            int idx=(i+t*8)%cap*2048+f+lane;
#pragma unroll
            for(int a=0;a<4;a++) {
                keys[t][a]=float(cache[idx+a*32]);
                vals[t][a]=float(cache[idx+1024+a*32]);
            }
        }
#pragma unroll
        for(int t=0;t<4;t++) {
            float dot=0;
#pragma unroll
            for(int a=0;a<4;a++) dot+=query[a]*keys[t][a];
            float score=sum(dot)*0.08838834764831845f;
            float nm=fmaxf(hi,score), scale=expf(hi-nm), weight=expf(score-nm);
            denom=denom*scale+weight;
#pragma unroll
            for(int a=0;a<4;a++) acc[a]=acc[a]*scale+weight*vals[t][a];
            hi=nm;
        }
    }
    for(;i<pos+int(gridDim.y);i+=8) {
        int idx=i%cap*2048+f+lane;
        float dot=0;
#pragma unroll
        for(int a=0;a<4;++a)
            dot+=query[a]*(i<pos?float(cache[idx+a*32]):k[(i-pos)*P+f+lane+32*a]);
        float score=sum(dot)*0.08838834764831845f;
        float nm=fmaxf(hi,score), scale=expf(hi-nm), weight=expf(score-nm);
        denom=denom*scale+weight;
#pragma unroll
        for(int a=0;a<4;++a) {
            float value=i<pos?float(cache[idx+1024+32*a]):v[(i-pos)*P+f+lane+32*a];
            acc[a]=acc[a]*scale+weight*value;
        }
        hi=nm;
    }
    __shared__ float values[8][128],m[8],z[8];
    if(!lane){ m[w]=hi; z[w]=denom; }
#pragma unroll
    for(int a=0;a<4;++a) values[w][lane+32*a]=acc[a];
    __syncthreads();
    if(j<128) {
        float mxv=m[0], r=0,d=0;
#pragma unroll
        for(int a=1;a<8;++a) mxv=fmaxf(mxv,m[a]);
#pragma unroll
        for(int a=0;a<8;++a) {
            float s=expf(m[a]-mxv);
            d+=s*z[a]; r+=s*values[a][j];
        }
        out[t*P+h*128+j]=r/d;
    }
}

// Three exact 1024 -> 32 reductions per row. Prefer lower vocabulary
// indices on ties and carry ids alongside ordered floating-point scores.
using Key = unsigned long long;
// Warp-local descending bitonic network. Low vocabulary ids win ties.
__device__ inline Key rank_stage(Key a, int distance, bool high) {
    Key b=__shfl_xor_sync(0xffffffff,a,distance);
    return high==(b>a)?b:a;
}
__device__ inline Key rank_merge(Key a, Key b, int lane) {
    // Mirror the second sorted list, then discard its lower half.
    Key r=__shfl_xor_sync(0xffffffff,b,31);
    a=r>a?r:a;
#pragma unroll
    for(int d=16;d;d/=2) a=rank_stage(a,d,!(lane&d));
    return a;
}
template<bool first, int count>
__global__ void draft_rank(const float *logits,const Key *input,Key *output,int *ids) {
    __shared__ Key winners[128];
    int t=blockIdx.y, x=threadIdx.x, lane=x&31;
    Key top=0;
#pragma unroll 1
    for(int i=0;i<8;++i) {
        int id=blockIdx.x*1024+i*128+x;
        Key a;
        if constexpr(first) a=(Key(ordered(logits[t*V+id]))<<32)|unsigned(V-id);
        else a=id<count?input[t*count+id]:0;
#pragma unroll
        for(int size=2;size<=32;size*=2) {
#pragma unroll
            for(int d=size/2;d;d/=2) a=rank_stage(a,d,bool(lane&d)==bool(lane&size));
        }
        top=i?rank_merge(top,a,lane):a;
    }
    winners[x]=top;
    __syncthreads();
    if(x<32) {
        for(int w=1;w<4;w++) top=rank_merge(top,winners[32*w+x],x);
        if(ids) ids[t*32+x]=V-unsigned(top);
        else output[(t*gridDim.x+blockIdx.x)*32+x]=top;
    }
}
__global__ void draft_choice(const float *logits,const int *ids,const float *bonus,const int *global_ids,int *winner, float *prob) {
    int i=threadIdx.x;
    float value=logits[ids[i]]+bonus[i];
    int topid=maxloc(value,i);
    float peak=mx(value);
    float confidence=1.0f/sum(expf(value-peak));
    if(!i) { *winner=global_ids[topid]; *prob=confidence; }
}
__global__ void stamp_position(int *step,int n) {
    *step+=n-1;
}
__global__ void scatter_taps(const float *src,float *x) {
    int j=blockIdx.x*256+threadIdx.x;
    x[blockIdx.y*P+j]=src[blockIdx.y*5*E+j];
}

// Retain the dense core and gather likely continuations from every remaining
// region of the vocabulary. Never apply this map to the verifier or sampler.
constexpr int CORE=32768, EXTRA=32768;
static_assert((V-CORE)==28*(EXTRA/4));
// DFlash only. Keep all head lanes on one physical 32-row K-quant
// stripe. A warp chooses the most promising tile among seven neighbours.
// This gives 32K dynamic IDs plus the fixed 32K core. Target scoring and
// the final sampler continue to read every row in the vocabulary.
__global__ void shortlist_draft_tiles(const float *logits,int *map) {
    const int group=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x&31;
    const int base=CORE+group*224;
    float best=-INFINITY;
    int which=0;
#pragma unroll
    for(int i=0;i<7;++i){
        float v=logits[blockIdx.z*V+base+i*32+lane];
        if(v>best){best=v;which=i;}
    }
    int tile=maxloc(best,which);
    if(unsigned(tile)>=7u)tile=0;
    map[blockIdx.z*EXTRA+group*32+lane]=base+32*tile+lane;
}
__global__ void shortlist_draft(const float *logits,int *map) {
    int group=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    int id=CORE+group*28+lane;
    float v=lane<28 ? logits[blockIdx.z*V+id] : -INFINITY;
#pragma unroll
    for(int i=0;i<4;i++) {
        int winner=maxloc(v,id);
        if(winner<CORE || winner>=V) winner=CORE+group*28+i;
        if(lane==0) map[blockIdx.z*EXTRA+4*group+i]=winner;
        if(winner==id) v=-INFINITY;
    }
}
__global__ void map_choices(const int *choices, const int *map, int *global_ids) {
    int i=blockIdx.x*32+threadIdx.x;
    int id=choices[i];
    global_ids[i]=id<CORE?id:map[id-CORE];
}


// One warp group per selector vector. Each thread decodes one scalar.
__global__ void selector_vectors(W w,const int *ids,float *dst) {
    int r=blockIdx.x,i=threadIdx.x,n=width(w.type);
    auto src=w.p+size_t(ids[r])*w.bytes+(i/n)*(w.bytes/(256/n));
    dst[r*256+i]=coefficient(w.type,src,i%n,n);
}

struct DraftKV { W w[10]; };
template<int M>
__global__ void project_draft_kv_m(DraftKV matrices,const Act *act,float *out) {
    int projection=blockIdx.y;
    int row=blockIdx.x*8+threadIdx.x/32;
    int lane=threadIdx.x%32;
    const W &w=matrices.w[projection];
    const byte_t *src=w.p+size_t(row)*w.bytes;
    float acc[M]={};
    for(int j=lane;j<E/32;j+=32) {
        const Act *ptrs[M];
#pragma unroll
        for(int t=0;t<M;t++) ptrs[t]=act+t*2048+j;
        dot32_m<2,M>(src,j,ptrs,acc);
    }
#pragma unroll
    for(int t=0;t<M;t++) {
        float v=sum(acc[t]);
        if(!lane) out[t*P+projection*1024+row]=v;
    }
}
__global__ void project_draft_kv(DraftKV matrices,const Act *act,float *out) {
    int projection=blockIdx.y;
    int row=blockIdx.x*8+threadIdx.x/32;
    int lane=threadIdx.x%32;
    const W &w=matrices.w[projection];
    const byte_t *src=w.p+size_t(row)*w.bytes;
    float acc=0;
    for(int j=lane;j<E/32;j+=32)
        acc+=dot32<2>(src,j,act[blockIdx.z*2048+j]);
    acc=sum(acc);
    if(!lane) out[blockIdx.z*P+projection*1024+row]=acc;
}

// The four draft rows share the same IQ2_S codebook entry, scale and
// sign mask per block. Preserve the dot32 accumulation in each row.
template<int M>
__global__ void draft_iq2s4(W w,const Act *a,float *y) {
    int r=blockIdx.x*8+threadIdx.x/32;
    if(r>=w.m) return;
    int lane=threadIdx.x%32;
    auto row=reinterpret_cast<const block_iq2_s*>(w.p+size_t(r)*w.bytes);
    float acc[M]={};
    for(int j=lane;j<w.n/32;j+=32) {
        const auto &b=row[j/8];
        int u=j&7;
        float bd=float(b.d)*.25f;
        unsigned qh_u=b.qh[u], sc_u=b.scales[u];
        float d0=bd*(.5f+(sc_u&15u)), d1=bd*(.5f+((sc_u>>4)&15u));
        float s[M]={};
#pragma unroll
        for(int i=0;i<4;i++) {
            unsigned idx=b.qs[4*u+i]|(((qh_u>>(2*i))&3u)<<8);
            unsigned signs=b.qs[32+4*u+i];
            float d=(i<2)?d0:d1;
            const unsigned *g=reinterpret_cast<const unsigned*>(iq2s_grid+idx);
            unsigned m0=~__vcmpeq4(0,(signs*0x01010101u)&0x08040201u);
            unsigned m1=~__vcmpeq4(0,((signs>>4)*0x01010101u)&0x08040201u);
            int w0=int(__vsub4(g[0]^m0,m0));
            int w1=int(__vsub4(g[1]^m1,m1));
#pragma unroll
            for(int t=0;t<M;t++) {
                const int *q=a[2048*t+j].q+2*i;
                int z=__dp4a(w1,q[1],__dp4a(w0,q[0],0));
                s[t]+=z*d;
            }
        }
#pragma unroll
        for(int t=0;t<M;t++) acc[t]+=s[t]*a[2048*t+j].scale;
    }
#pragma unroll
    for(int t=0;t<M;t++) {
        float v=sum(acc[t]);
        if(!lane) y[t*P+r]=v;
    }
}

