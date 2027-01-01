// Standalone CUDA check. No weights or app process required.
#include "qwen4_geometry.cuh"
#include "../runtime/src/transport/route_mailbox.cuh"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>
namespace g=wizza::qwen4::geometry;
using wizza::quant::QAct32;
#define REQUIRE(x) do{if(!(x)){fprintf(stderr,"failed line %d: %s\n",__LINE__,#x);exit(1);}}while(0)
#define CU(x) REQUIRE((x)==cudaSuccess)
template<class T> T *alloc(size_t n){
    T *ptr=nullptr;
    CU(cudaMallocManaged(&ptr,n*sizeof(T)));return ptr;
}
__global__ void count_replay(int *count){atomicAdd(count,1);}
int main(){
    cudaStream_t stream;
    CU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    auto *count=alloc<int>(1);
    *count=0;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CU(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    count_replay<<<1,1,0,stream>>>(count);
    CU(cudaStreamEndCapture(stream,&graph));
    CU(cudaGraphInstantiate(&exec,graph,0));
    wizza::runtime::AsyncGraphLauncher launcher;
    REQUIRE(launcher.init(0));
    for(int n=1;n<=3;++n) {
        launcher.launch(exec,stream);
        CU(launcher.wait());
        std::this_thread::sleep_for(std::chrono::milliseconds(175));
        CU(cudaStreamSynchronize(stream));
        REQUIRE(*count==n);
    }
    launcher.destroy();
    CU(cudaGraphExecDestroy(exec)); CU(cudaGraphDestroy(graph)); CU(cudaFree(count));
    std::mt19937 rng(42);
    constexpr int cols=10240, stride=cols/32+4;
    auto *x=alloc<float>(8*cols),*w=alloc<float>(cols),*a=alloc<float>(8*cols),*b=alloc<float>(8*cols);
    auto *qa=alloc<QAct32>(stride*8),*qb=alloc<QAct32>(stride*8);
    for(int i=0;i<cols;i++)w[i]=float(int(rng()%503)-251)/127.f;
    for(int sample=0;sample<4;++sample) {
        for(int i=0;i<8*cols;i++)x[i]=sample?float(int(rng()%1021)-510)*(.001f*sample):0.f;
        for(auto p:{g::Profile::Qwen40,g::Profile::Flash48}) {
            int h=p==g::Profile::Qwen40?2048:2560;
            for(int m=1;m<=8;++m) {
                g::norm(p,m,stream,x,w,a,4,h,h*4,1e-6f);
                wizza::quant::k_quantize_acts<<<dim3(h*4/256,m),256,0,stream>>>(a,qa,h*4,h*4,stride);
                g::norm_pack(p,m,stream,x,w,b,1e-6f,qb,stride);
                CU(cudaStreamSynchronize(stream));
                REQUIRE(!memcmp(a,b,m*h*4*sizeof(float)));
                for(int j=0;j<m;j++)REQUIRE(!memcmp(qa+j*stride,qb+j*stride,h/8*sizeof(QAct32)));
            }
        }
    }
    CU(cudaFree(x));CU(cudaFree(w));CU(cudaFree(a));CU(cudaFree(b));CU(cudaFree(qa));CU(cudaFree(qb));
    CU(cudaStreamDestroy(stream));
    puts("PASS 3 graph launches with idle gaps, 64 fused norm/activation pairs bitwise");
}
