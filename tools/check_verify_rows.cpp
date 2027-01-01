// Link against wizza_kernels and cudart. Run once per WIZZA_V3_WARP_PLAN value.
#include "wizza/kernels/elementwise.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_OK(f) do { const auto st=(f); if (st!=cudaSuccess) { \
    std::fprintf(stderr,"%s: %s\n",#f,cudaGetErrorString(st)); return 2; } } while (0)
int main() {
    constexpr int maxRows=128, width=2048, bytes=maxRows*width*sizeof(float);
    float *src=nullptr,*mapped=nullptr,*dest=nullptr;
    int *hits=nullptr,*count=nullptr;
    unsigned *flag=nullptr;
    CUDA_OK(cudaHostAlloc(&src,bytes,cudaHostAllocMapped));
    CUDA_OK(cudaHostGetDevicePointer(&mapped,src,0));
    CUDA_OK(cudaMalloc(&dest,bytes));
    CUDA_OK(cudaMalloc(&hits,maxRows*sizeof(int)));
    CUDA_OK(cudaMalloc(&count,sizeof(int)));
    CUDA_OK(cudaMalloc(&flag,sizeof(unsigned)));
    const unsigned ready=33;
    CUDA_OK(cudaMemcpy(flag,&ready,sizeof(ready),cudaMemcpyHostToDevice));
    std::vector<float> expected(maxRows*width),got(maxRows*width);
    for(int i=0;i<width*maxRows;++i) src[i]=float(i+1);
    int cases=0;
    for(int rows:{1,8,16,24,31,32,33,40,48,56,64,80,96,128}) {
        std::vector<int> ids(rows);
        for(int i=0;i<rows;++i) ids[i]=(i*17+1)%rows;
        CUDA_OK(cudaMemcpy(hits,ids.data(),rows*sizeof(int),cudaMemcpyHostToDevice));
        const auto n=rows*width*sizeof(float);
        for(int h=0;h<=rows;++h) {
            CUDA_OK(cudaMemcpy(count,&h,sizeof(int),cudaMemcpyHostToDevice));
            std::memcpy(expected.data(),src,n);
            for(int i=0;i<h;++i) std::memset(expected.data()+ids[i]*width,0,width*sizeof(float));
            for(int wait:{0,1}) {
                CUDA_OK(cudaMemset(dest,0xff,n));
                if(wait) wizza::kernels::copy_rows_from_mapped_after(flag,ready,dest,mapped,rows,width,hits,count,nullptr);
                else wizza::kernels::copy_rows_from_mapped(dest,mapped,rows,width,hits,count,nullptr);
                CUDA_OK(cudaGetLastError());
                CUDA_OK(cudaMemcpy(got.data(),dest,n,cudaMemcpyDeviceToHost));
                if(std::memcmp(got.data(),expected.data(),n)!=0) {
                    std::fprintf(stderr,"mismatch rows %d, hits %d wait %d\n",rows,h,wait);
                    return 1;
                }
                ++cases;
            }
        }
    }
    CUDA_OK(cudaFreeHost(src)); CUDA_OK(cudaFree(dest)); CUDA_OK(cudaFree(hits));
    CUDA_OK(cudaFree(count)); CUDA_OK(cudaFree(flag));
    std::printf("%d mapped copies bitwise correct (ordinary + pre-signaled wait)\n",cases);
}
