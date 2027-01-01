#include <cuda_runtime.h>
#include <cassert>
#include <random>
#include <cstdio>
#include <cstring>
#include "wizza/kernels/route_prior.hpp"
#include "wizza/kernels/native_gr_norm.hpp"
namespace reference::kernels {
 void native_gr_rms_norm_weighted_multi(const float*,const float*,float*,int,int,int,float,void*);
}
#define wizza reference
#include "start/native-v2/runtime/src/kernels/cuda/route_prior.cu"
#include "start/native-v2/runtime/src/kernels/cuda/native_gr_norm.cu"
#undef wizza
#include "kernels/cuda/route_prior.cu"
#include "kernels/cuda/native_gr_norm.cu"

template<class T> T* allocate(int n) {
  T* result;
  assert(cudaMallocManaged(&result,sizeof(T)*n)==cudaSuccess);
  return result;
}
int main(){
 std::mt19937 rng(413);
 constexpr int length=16*4*8192;
 auto x=allocate<float>(length),g=allocate<float>(length), a=allocate<float>(length), b=allocate<float>(length);
 auto id=allocate<int>(160), ix=allocate<int>(160),res=allocate<int>(512);
 int nr=0,ng=0;
 for(int i=0;i<length;++i){ x[i]=float(int(rng()%999)-500)/73;g[i]=float(int(rng()%777)-380)/137;}
 for(int t:{1,3,7,8,12,16}) for(int w:{1,32,64,128,192,255,256,257,511,512,1023,1024,1280,2048,2560,4096,4097,8192}){
   reference::kernels::native_gr_rms_norm_weighted_multi(x,g,a,w,4,t,1e-6f,nullptr);
   wizza::kernels::native_gr_rms_norm_weighted_multi(x,g,b,w,4,t,1e-6f,nullptr);
   assert(cudaDeviceSynchronize()==cudaSuccess);
   if(memcmp(a,b,w*t*4*sizeof(float))){printf("RMS discrepancy w=%d t=%d\n",w,t);return 3;}
   ++ng;
 }
 printf("Weighted RMS bitwise parity: %d launches\n",ng);
 for(int t:{1,2,3,4,5,6,7,8,12,16}) for(int n:{256,512}) for(int mode=0;mode<4;++mode) {
   for(int i=0;i<n;++i) res[i]=rng()%2 ? i : -1;
   for(int i=0;i<n*t;++i) x[i]=mode==0?0.f:mode==1?float(i%11):mode==2?float(int(rng()%40)-20):float(int(rng()%65535)-32768)/257;
   for(float lambda:{0.f,1.5f,2.2f}) for(int rank:{0,1,2,4,8,10}) {
     int k=n==256?8:10;
     reference::kernels::route_prior_top10(x,res,lambda,id,a,t,nullptr,n,k,rank);
     wizza::kernels::route_prior_top10(x,res,lambda,ix,b,t,nullptr,n,k,rank);
     assert(cudaDeviceSynchronize()==cudaSuccess);
     if(memcmp(id,ix,t*k*4)||memcmp(a,b,t*k*4)){printf("Route discrepancy t=%d n=%d mode=%d rank=%d\n",t,n,mode,rank);return 4;}
     ++nr;
   }
 }
 printf("Routing IDs and weights bitwise parity: %d launches\n",nr);
}
