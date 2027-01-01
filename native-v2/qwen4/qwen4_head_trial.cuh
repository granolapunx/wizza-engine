#pragma once
#include <array>
#include <algorithm>
#include <cstring>

namespace wizza::qwen4 {
// Measure actual activations, shape and quant on this device. The dense path
// owns the output until the alternative wins and matches every ID and score.
struct HeadTrial {
    struct Series {
        int k=0, count=0;
        bool enabled=false;
        float dense[5]{},compact[5]{};
    } by_width[9]{};
    cudaEvent_t a=nullptr,b=nullptr,c=nullptr;
    int *ids=nullptr;
    float *scores=nullptr;
    bool init() {
        if(cudaEventCreate(&a)==cudaSuccess && cudaEventCreate(&b)==cudaSuccess &&
           cudaEventCreate(&c)==cudaSuccess && cudaMalloc(&ids,512*sizeof(int))==cudaSuccess &&
           cudaMalloc(&scores,512*sizeof(float))==cudaSuccess) return true;
        destroy(); cudaGetLastError(); return false;
    }
    void destroy() {
        if(a) cudaEventDestroy(a);
        if(b) cudaEventDestroy(b);
        if(c) cudaEventDestroy(c);
        if(ids) cudaFree(ids);
        if(scores) cudaFree(scores);
        a=b=c=nullptr; ids=nullptr; scores=nullptr;
    }
    Series &arm(int rows,int k) {
        auto &t=by_width[rows];
        if(t.k!=k) { t=Series{}; t.k=k; }
        return t;
    }
    template<class Head,class Act,class Log>
    bool check(Head &head,Act *acts,int stride,int rows,int k,int *ref,float *vals,cudaStream_t st,Log &log) {
        auto &t=arm(rows,k);
        if(cudaEventRecord(b,st)!=cudaSuccess ||
           !head.topk(acts,stride,rows,k,ids,scores,k,st) ||
           cudaEventRecord(c,st)!=cudaSuccess) return false;
        int got[512],want[512];
        float v[512],w[512];
        const size_t bytes=rows*k*sizeof(int);
        if(cudaMemcpyAsync(got,ids,bytes,cudaMemcpyDeviceToHost,st)!=cudaSuccess ||
           cudaMemcpyAsync(want,ref,bytes,cudaMemcpyDeviceToHost,st)!=cudaSuccess ||
           cudaMemcpyAsync(v,scores,bytes,cudaMemcpyDeviceToHost,st)!=cudaSuccess ||
           cudaMemcpyAsync(w,vals,bytes,cudaMemcpyDeviceToHost,st)!=cudaSuccess ||
           cudaStreamSynchronize(st)!=cudaSuccess) return false;
        if(memcmp(got,want,bytes) || memcmp(v,w,bytes)) {
            log.logf("INFO","Head M=%d K=%d dense retained: shortlist mismatch",rows,k);
            t.count=5; return true;
        }
        if(cudaEventElapsedTime(t.dense+t.count,a,b)!=cudaSuccess ||
           cudaEventElapsedTime(t.compact+t.count,b,c)!=cudaSuccess) return false;
        if(++t.count==5) {
            std::sort(t.dense,t.dense+5);
            std::sort(t.compact,t.compact+5);
            t.enabled=t.compact[2]<.97f*t.dense[2];
            log.logf("INFO","Head M=%d K=%d exact probes=5 dense=%.3f compact=%.3f selected=%s",
                rows,k,t.dense[2],t.compact[2],t.enabled?"compact":"dense");
        }
        return true;
    }
};
}
