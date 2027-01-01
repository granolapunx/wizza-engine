#pragma once
#include <vector>

namespace wizza::qwen4 {
// A fixed footprint lets all request vocabularies replay the same graph.
// Mask stale slots before ranking. Only committed IDs enter this bank.
__global__ void mask_draft_tail(float *logits,int stride,int base,const int *used) {
    int j=threadIdx.x+blockIdx.x*blockDim.x+base;
    if(j<stride && j>=base+*used) logits[blockIdx.y*stride+j]=__int_as_float(0xff800000u);
}

struct ContextRows {
    static constexpr int capacity=1024;
    int base=0, used=0, sent=0;
    int *device=nullptr;
    std::vector<int> ids;
    std::vector<unsigned char> seen;
    std::vector<uint8_t> rows;
    const uint8_t *pred=nullptr,*succ=nullptr;
    void release() {
        if(device) cudaFree(device);
        device=nullptr; base=used=sent=0;
    }
    bool init(const std::vector<int>& listed,int vocab,const uint8_t *p,const uint8_t *s) {
        if(listed.empty() || listed.size()+capacity>=size_t(vocab)) return false;
        size_t free=0,total=0;
        // Preserve the selector reserve plus space for IDs and cudaMalloc rounding.
        const size_t needed=(196ull<<20)+(listed.size()+capacity)*292ull;
        if(cudaMemGetInfo(&free,&total)!=cudaSuccess || free<needed) return false;
        base=int(listed.size());
        ids=listed;
        ids.resize(base+capacity+1,0);
        seen.assign(vocab,0);
        for(int id:listed) {
            if(unsigned(id)>=unsigned(vocab)) return false;
            seen[id]=1;
        }
        rows.resize(capacity*288);
        pred=p; succ=s;
        if(cudaMalloc(&device,ids.size()*sizeof(int))!=cudaSuccess ||
           cudaMemcpy(device,ids.data(),ids.size()*sizeof(int),cudaMemcpyHostToDevice)!=cudaSuccess) {
            release(); cudaGetLastError(); return false;
        }
        return true;
    }
    void note(int id) {
        if(!device || unsigned(id)>=seen.size() || seen[id] || used==capacity) return;
        seen[id]=1;
        ids[base+used++]=id;
    }
    void begin(const int *prompt,int n,const int *code,int nc) {
        if(!device) return;
        for(int i=0;i<used;i++) seen[ids[base+i]]=0;
        used=0; sent=-1;
        for(int i=n-1;i>=0 && used<512;--i) note(prompt[i]);
        for(int i=0;i<nc && used<768;++i) note(code[i]);
    }
    bool upload(uint8_t *tables,int stride,cudaStream_t st) {
        if(!device || sent==used) return true;
        const int first=sent<0 ? 0:sent;
        for(int i=first;i<used;++i) {
            size_t offset=size_t(ids[base+i])*144;
            memcpy(rows.data()+i*144,pred+offset,144);
            memcpy(rows.data()+(capacity+i)*144,succ+offset,144);
        }
        auto copy=[&](void *dst,const void *src,size_t bytes) {
            return !bytes || cudaMemcpyAsync(dst,src,bytes,cudaMemcpyHostToDevice,st)==cudaSuccess;
        };
        ids[base+capacity]=used;
        if(!copy(device+base+first,ids.data()+base+first,(used-first)*sizeof(int)) ||
           !copy(device+base+capacity,ids.data()+base+capacity,sizeof(int))) return false;
        for(int side=0;side<2;++side)
            if(!copy(tables+(side*stride+base+first)*144,rows.data()+(side*capacity+first)*144,(used-first)*144)) return false;
        sent=used;
        return true;
    }
};
}
