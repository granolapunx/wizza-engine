// Validate the two-level reduction against a full sort. Includes ties,
// multiple winners in the same lane, tails, and non-power-of-two sizes.
#include "qwen4_kernels.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
using namespace wizza::qwen4;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"check failed at %d\n",__LINE__); std::abort(); } } while (0)
template<class T> static T *managed(size_t n) {
    T *p=nullptr;
    CHECK(cudaMallocManaged(&p,n*sizeof(T))==cudaSuccess);
    return p;
}
int main() {
    constexpr int rows=8;
    std::mt19937 rng(342);
    int *out=managed<int>(rows*64), *ti=managed<int>(rows*64*VOCAB_SHARDS);
    float *scores=managed<float>(rows*64), *tv=managed<float>(rows*64*VOCAB_SHARDS);
    for(int n:{8193,32768,72058,106299,248320}) {
        float *x=managed<float>(n*rows);
        std::vector<int> ref(n*rows);
        for(int m=0;m<rows;m++) {
            float *p=x+m*n;
            for(int j=0;j<n;j++) p[j]=m==0?0.f:float(int(rng()%10007)-5003)*.001f;
            if (m==1) for(int j=0;j<n;j+=256) p[j]=10.f;
            if (m==2) for(int j=17;j<n;j+=16384) p[j]=9.f;
            if (m==3) p[n-1]=15.f;
            auto first=ref.begin()+m*n;
            std::iota(first,first+n,0);
            std::partial_sort(first,first+64,first+n,[=](int a,int b){
                return p[a]==p[b] ? a<b : p[a]>p[b];
            });
        }
        for(int k:{0,1,16,20,47,64}) {
            select_vocab(nullptr,x,rows,n,k?k:1,out,k?scores:nullptr,64,ti,tv);
            CHECK(cudaDeviceSynchronize()==cudaSuccess);
            for(int m=0;m<rows;m++) for(int i=0;i<(k?k:1);i++) {
                const int target=ref[m*n+i];
                CHECK(out[k?m*64+i:m]==target);
                if(k) CHECK(scores[m*64+i]==x[m*n+target]);
            }
        }
        cudaFree(x);
    }
    cudaFree(out); cudaFree(ti); cudaFree(scores); cudaFree(tv);
    puts("Vocabulary selection: 240 rows match full vocabulary references.");
}
