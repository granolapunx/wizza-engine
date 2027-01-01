// Compare both CUDA paths with identical mapped misses and device hits.
#include "wizza/kernels/elementwise.hpp"
#include "wizza/kernels/s2_expert_grouped.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
using namespace wizza::kernels;
static void ok(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr,"%s\n",cudaGetErrorString(e)); std::exit(2); }
}
int main() {
    constexpr int max_rows=64, max_n=2048, nf=max_rows*max_n;
    float *src,*mapped,*hit,*normal,*fused;
    int *order,*count;
    ok(cudaHostAlloc((void**)&src,nf*sizeof(float),cudaHostAllocMapped));
    ok(cudaHostGetDevicePointer((void**)&mapped,src,0));
    ok(cudaMalloc((void**)&normal,nf*sizeof(float)));
    ok(cudaMalloc((void**)&fused,nf*sizeof(float)));
    ok(cudaMalloc((void**)&hit,nf*sizeof(float)));
    ok(cudaMalloc((void**)&order,max_rows*sizeof(int)));
    ok(cudaMalloc((void**)&count,sizeof(int)));
    std::mt19937 gen(1618);
    std::vector<float> ref(nf),out(nf),resident(nf);
    for(int i=0;i<nf;++i) {
        src[i]=i%7==0 ? -0.f : float(int(gen()%12345)-6000);
        resident[i]=i%9==0 ? -0.f : float(int(gen()%54321)-26000);
    }
    ok(cudaMemcpy(hit,resident.data(),nf*sizeof(float),cudaMemcpyHostToDevice));
    int tests=0;
    for(int rows=16;rows<=max_rows;rows+=8) {
        std::vector<int> idx(rows);
        std::iota(idx.begin(),idx.end(),0);
        for(int n:{4,252,1024,max_n}) for(int c=0;c<=rows;++c) {
            std::shuffle(idx.begin(),idx.end(),gen);
            ok(cudaMemcpy(count,&c,sizeof(int),cudaMemcpyHostToDevice));
            ok(cudaMemcpy(order,idx.data(),rows*sizeof(int),cudaMemcpyHostToDevice));
            copy_rows_from_mapped(normal,mapped,rows,n,order,count,nullptr);
            moe_hit_add(normal,hit,order,count,rows,n,nullptr);
            if (!stage_expert_rows(fused,mapped,hit,rows,n,order,count,nullptr)) return 3;
            const auto bytes=size_t(rows)*n*sizeof(float);
            ok(cudaMemcpy(ref.data(),normal,bytes,cudaMemcpyDeviceToHost));
            ok(cudaMemcpy(out.data(),fused,bytes,cudaMemcpyDeviceToHost));
            if (std::memcmp(ref.data(),out.data(),bytes)) return 4;
            ++tests;
        }
    }
    if(stage_expert_rows(fused+1,mapped,hit,16,2048,order,count,nullptr) ||
       stage_expert_rows(fused,mapped,hit,16,127,order,count,nullptr)) return 5;
    ok(cudaFree(count));ok(cudaFree(order));ok(cudaFree(fused));ok(cudaFree(normal));ok(cudaFree(hit));
    ok(cudaFreeHost(src));
    std::printf("PASS %d bitwise CUDA staging comparisons and 2 fallback checks\n",tests);
}
