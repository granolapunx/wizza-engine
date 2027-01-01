#define WIZZA_Q4_REGISTER_LUT 1
#include "qwen4_kernels.cuh"
#include "qwen4_qsa_scan.cuh"
#include <algorithm>
#include <random>
#include <numeric>
#include <vector>
#include <cstring>
#include <cstdio>
using namespace wizza::qwen4;
static void check(cudaError_t e){if(e){fprintf(stderr,"%s\n",cudaGetErrorString(e));exit(1);}}
template<class T>T *mem(int n){T *t;check(cudaMallocManaged(&t,n*sizeof(T)));return t;}
int main(){
    std::mt19937 gen(12);
    auto randf=[&](){return float(int(gen()%4096)-2048)/1024;};
    constexpr int m=8,heads=16,k=2,n=m*heads*256;
    float *q=mem<float>(n),*g=mem<float>(n),*a=mem<float>(n),*b=mem<float>(n);
    half *K=mem<half>(k*256*4096),*V=mem<half>(k*256*4096);
    int *ids=mem<int>(512*m);
    for(int i=0;i<n;i++){q[i]=randf();g[i]=randf();}
    for(int i=0;i<k*256*4096;i++){K[i]=__float2half(randf());V[i]=__float2half(randf());}
    for(int i=0;i<m;i++){std::iota(ids+i*512,ids+(i+1)*512,0);std::shuffle(ids+i*512,ids+(i+1)*512,gen);}
    cudaEvent_t x,y;check(cudaEventCreate(&x));check(cudaEventCreate(&y));
    for(int pos:{0,15,124,511,1024,2040,2045,2048,3150}) {
        auto sel=pos+8>2048?ids:nullptr;
        int num=sel?512:0;
        auto scratch=mem<float>(m*heads*2080);
        auto run=[&](bool scan){
            if(scan){
                panel_dot<false><<<dim3(65,heads,m),256>>>(q,K,sel,num,heads,k,QsaPosition(pos),2080,scratch);
                qsa_scan<false><<<dim3(heads,m),256>>>(scratch,g,2080,V,sel,num,b,heads,k,QsaPosition(pos));
            }
            else k_qsa_flash_attn<false><<<dim3(heads,m),256>>>(q,g,K,V,sel,num,512,4,a,heads,k,256,QsaPosition(pos),heads*256);
        };
        run(0);run(1);check(cudaDeviceSynchronize());
        int diff=0;for(int i=0;i<n;i++)diff+=memcmp(a+i,b+i,4)!=0;
        if(diff){fprintf(stderr,"pos %d, mismatched %d\n",pos,diff);return 2;}
        printf("%d exact",pos);
        for(int mode:{0,1}){
            run(mode);check(cudaEventRecord(x));
            for(int i=0;i<30;i++)run(mode);
            check(cudaEventRecord(y));check(cudaEventSynchronize(y));float dt=0;
            check(cudaEventElapsedTime(&dt,x,y));printf(" %.1fus",dt*1000/30);
        }
        puts("");check(cudaFree(scratch));
    }
    puts("All match"); return 0;
}
