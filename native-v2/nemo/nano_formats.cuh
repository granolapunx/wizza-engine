// Wizza Nano. GGUF storage views for the specialized projections.
// Format constants are data, kept separate from the compute paths.
#pragma once
#include "gguf_numbers.cuh"
struct block_q8_0 { half d; int8_t qs[32]; };
struct block_q4_0 { half d; uint8_t qs[16]; };
struct block_mxfp4 { uint8_t e, qs[16]; };
struct block_q6_K { uint8_t ql[128],qh[64]; int8_t scales[16]; half d; };
struct block_q5_K { struct {half d,dmin;} data; uint8_t scales[12],qh[32],qs[128]; };
struct block_iq2_xxs { half d; uint16_t qs[32]; };
struct block_iq2_xs { half d; uint16_t qs[32]; uint8_t scales[8]; };
struct block_iq2_s { half d; uint8_t qs[64],qh[8],scales[8]; };
struct block_iq3_s { half d; uint8_t qs[64],qh[8],signs[32],scales[4]; };
static_assert(sizeof(block_q8_0)==34 && sizeof(block_q4_0)==18 && sizeof(block_mxfp4)==17);
static_assert(sizeof(block_q6_K)==210 && sizeof(block_q5_K)==176);
static_assert(sizeof(block_iq2_xxs)==66 && sizeof(block_iq2_xs)==74 && sizeof(block_iq2_s)==82 && sizeof(block_iq3_s)==110);
__device__ inline float fp16_to_fp32(half v){return float(v);}
__device__ inline float fp16_to_fp32(uint16_t bits){return float(__ushort_as_half(bits));}
__device__ inline float e8m0_to_fp32_half(unsigned e){
    return __uint_as_float(e>1 ? (e-1)<<23 : 1u<<(21+e));
}
__device__ inline unsigned sign_byte(unsigned s){return s|((__popc(s)&1)<<7);}
__device__ inline uint64_t sign_lanes(unsigned s){
    unsigned b=sign_byte(s);
    auto spread=[](unsigned nibble){return ~__vcmpeq4(0,(nibble*0x01010101u)&0x08040201u);};
    return uint64_t(spread(b)) | (uint64_t(spread(b>>4))<<32);
}
__device__ inline void get_scale_min_k4(int g,const uint8_t *s,uint8_t *a,uint8_t *b){
    const int lane=g&3;
    const unsigned low=s[lane], high=s[4+lane], both=s[8+lane];
    *a=g<4 ? low&63 : (both&15)|((low>>6)<<4);
    *b=g<4 ? high&63 : (both>>4)|((high>>6)<<4);
}
__device__ inline unsigned nano16(const byte_t *p){return p[0]+(unsigned(p[1])<<8);}
__device__ inline unsigned nano32(const byte_t *p){return nano16(p)|(nano16(p+2)<<16);}
__device__ inline float nano_half(const byte_t *p){return fp16_to_fp32(uint16_t(nano16(p)));}
__device__ inline int nibble(unsigned v,int which){return (v>>(4*(which&1)))&15;}
__device__ inline float nano_fp8(unsigned v){
    int exp=(v>>3)&15;
    float magnitude=ldexpf(float((v&7)+(exp?8:0)),max(exp,1)-10);
    return (v&128)?-magnitude:magnitude;
}
static __device__ const signed char nano_nl[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};

// Decode a coefficient from its logical coordinate. Only the generic
// projection and input embeddings need the scalar path.
__device__ float coefficient(int ty,const byte_t *p,int i,int width) {
    const int g=i/32, lane=i%32, u=i/16, k=i&15;
    switch(ty) {
    case 0:return __uint_as_float(nano32(p));
    case 1:return nano_half(p);
    case 30:return __uint_as_float(nano16(p)<<16);
    case 43:return nano_fp8(*p);
    case 8:return nano_half(p)*int(int8_t(p[i+2]));
    case 2:case 3:case 6:case 7:{
        int header=(ty&1)?4:2;
        int v=nibble(p[header+(ty>=6?4:0)+k],u);
        if(ty>=6) v+=((nano32(p+header)>>i)&1)*16;
        if(ty&1) return nano_half(p)*v+nano_half(p+2);
        return nano_half(p)*(v-(ty>=6?16:8));
    }
    case 10:case 11:{
        int index=(g/4)*32+lane;
        int raw=(p[(ty==10?16:32)+index]>>(2*(g&3)))&3;
        if(ty==10) return nano_half(p+80)*int(p[u]&15)*raw-nano_half(p+82)*int(p[u]>>4);
        int scale=nibble(p[96+(u&7)],u>>3)+16*((p[104+(u&3)]>>(2*(u>>2)))&3);
        int q=raw-((p[lane]&(1<<g))?0:4);
        return nano_half(p+108)*(scale-32)*q;
    }
    case 12:case 13:{
        uint8_t a,b;
        get_scale_min_k4(g,p+4,&a,&b);
        int v=nibble(p[(ty==13?48:16)+32*(g/2)+lane],g);
        if(ty==13) v+=16*((p[16+lane]>>g)&1);
        return nano_half(p)*a*v-nano_half(p+2)*b;
    }
    case 14:{
        int lo=nibble(p[64*(g/4)+32*(g&1)+lane],g/2);
        int hi=(p[128+32*(g/4)+lane]>>(2*(g&3)))&3;
        return nano_half(p+208)*int(int8_t(p[192+u]))*(lo+16*hi-32);
    }
    case 16:case 17:case 22:{
        const int oct=i/8, sub=lane/8;
        unsigned scale,sign;
        uint64_t grid;
        if(ty==16) {
            const byte_t *r=p+2+8*g;
            unsigned meta=nano32(r+4);
            grid=iq2xxs_grid[r[sub]];
            scale=meta>>28;
            sign=sign_byte((meta>>(7*sub))&127);
        } else if(ty==17) {
            unsigned word=nano16(p+2+2*oct);
            grid=iq2xs_grid[word&511];
            scale=nibble(p[66+g],sub/2);
            sign=sign_byte(word>>9);
        } else {
            int code=p[2+oct]+256*((p[66+g]>>(2*sub))&3);
            grid=iq2s_grid[code];
            sign=p[34+oct];
            scale=nibble(p[74+g],sub/2);
        }
        int value=(grid>>(8*(i&7)))&255;
        return nano_half(p)*(.5f+scale)*.25f*((sign>>(i&7))&1?-value:value);
    }
    case 18:case 21:{
        unsigned word,sign;
        float scale;
        if(ty==18){
            unsigned m=nano32(p+66+4*g);
            word=iq3xxs_grid[p[2+i/4]];
            sign=sign_byte((m>>(7*(lane/8)))&127);
            scale=(.5f+(m>>28))*.5f;
        } else {
            word=iq3s_grid[p[2+i/4]+256*((p[66+g]>>(lane/4))&1)];
            sign=p[74+i/8];
            scale=1+2*nibble(p[106+g/2],g);
        }
        int value=(word>>(8*(i&3)))&255;
        return nano_half(p)*scale*((sign>>(i&7))&1?-value:value);
    }
    case 19:case 29:{
        unsigned code,polarity;
        float scale;
        if(ty==19){
            unsigned m=nano16(p+34+2*g);
            scale=nano_half(p)*(1+2*((m>>12)&7));
            code=p[2+i/8]+256*((m>>(3*(lane/8)))&7);
            polarity=m>>15;
        } else {
            unsigned bits=0;
            for(int h=0;h<4;h++) bits|=(p[49+h*2]>>4)<<(4*h);
            int m=nibble(p[32+u],i/8);
            code=p[i/8]+256*(m&7);
            polarity=m>>3;
            int sub=(nano16(p+48+2*(u/4))>>(3*(u%4)))&7;
            scale=fp16_to_fp32(uint16_t(bits))*(1+sub*2);
        }
        int coeff=int8_t(iq1s_grid[code]>>(8*(i&7)));
        return scale*(coeff+(polarity?-.125f:.125f));
    }
    case 20:case 23:{
        int scale=1;
        if(ty==23) scale=nibble(p[4+g/2],g)+16*((nano16(p+2)>>(2*g))&3)-32;
        int value=nibble(p[(ty==23?8:2)+g*16+k],u);
        return nano_half(p)*scale*nano_nl[value];
    }
    case 34:case 143:{
        const int tail=width/64, len=width==256?48:24;
        int pos=i, offset=0;
        for(int span=width/8;span>tail;span/=2){
            if(pos<5*span){
                int v=p[offset+pos%span];
                for(int j=0;j<pos/span;j++) v=uint8_t(v*3);
                return nano_half(p+len+tail)*(int((v*3)>>8)-1);
            }
            offset+=span;pos-=5*span;
            if(offset==len) break;
        }
        int v=p[len+pos%tail];
        for(int j=0;j<pos/tail;j++)v=uint8_t(v*3);
        return nano_half(p+len+tail)*(int((3*v)>>8)-1);
    }
    case 35:return nano_half(p+64)*(int((p[32*(g/4)+lane]>>(2*(g&3)))&3)-1);
    case 39:case 40:{
        int block=ty==39?32:16;
        int code=nibble(p[(ty==39?1:4)+(i/block)*(block/2)+i%(block/2)],(i*2)/block);
        int mag=(0xc8643210u>>(4*(code&7)))&15;
        float scale=ty==39?e8m0_to_fp32_half(*p):((p[i/block]==127)?0.f:nano_fp8(p[i/block])*.5f);
        return scale*((code&8)?-mag:mag);
    }
    case 41:return nano_half(p)*(((p[2+i/8]>>(i&7))&1)?1.f:-1.f);
    case 42:return nano_half(p)*(float((p[2+i/4]>>(2*(i%4)))&3)-1.f);
    default:asm("trap;"); return 0;
    }
}
__device__ void decode_block(int ty,const byte_t *src,float *out,int n){
    for(int i=0;i<n;i++) out[i]=coefficient(ty,src,i,n);
}

