// Build standalone with nvcc -O3 -std=c++17 -arch=sm_89 test_geometry.cu
#include "qwen4_geometry.cuh"
#include "qwen4_config.cuh"
#include <algorithm>
#include <random>
#include <cstdio>
using namespace wizza::qwen4;
namespace g = wizza::qwen4::geometry;
#define CHECK(x) do { if(!(x)) {fprintf(stderr,"FAIL %s at %d\n",#x,__LINE__); exit(1);} } while(0)
#define CU(x) do {cudaError_t rc=(x);if(rc!=cudaSuccess){fprintf(stderr,"%d %s\n",__LINE__,cudaGetErrorString(rc));exit(2);}}while(0)
template<class T> T *alloc(int n) {
    T *p=nullptr; CU(cudaMallocManaged(&p,sizeof(T)*n));return p;
}
struct Buffers {
    int *ids=alloc<int>(2560);
    unsigned *mask=alloc<unsigned>(256);
    float *w=alloc<float>(2560), *y=alloc<float>(256*10240);
    GpuHitDesc *hits=alloc<GpuHitDesc>(80);
};
static void check_group(Buffers &a,Buffers &b,int n){
    CHECK(a.hits[0].total==b.hits[0].total);
    for(int i=0;i<n;i++){
        auto &h=a.hits[i],&k=b.hits[i];
        CHECK(h.cnt==k.cnt);
        if(!h.cnt) continue;
        CHECK(h.base==k.base && h.mid_off==k.mid_off);
        CHECK(!memcmp(h.rows,k.rows,h.cnt*sizeof(int)));
        CHECK(!memcmp(h.wts,k.wts,h.cnt*sizeof(float)));
    }
}
int main(int argc,char **argv){
    for(int i=1;i<argc;i++){
        wizza::loader::GgufModel model;
        CHECK(model.load(argv[i],true));
        ModelDesc desc;std::string err; CHECK(desc.parse(model,err));
        auto profile=g::resolve(desc,true);
        printf("%s %d layers %d H top %d/%d nextn %d %s\n",g::name(profile),desc.n_layers,desc.H,desc.n_used,desc.n_experts,desc.n_nextn,argv[i]);
        CHECK(profile!=g::Profile::Dynamic);
        CHECK(g::resolve(desc,false)==g::Profile::Dynamic);
        desc.n_used--; CHECK(g::resolve(desc,true)==g::Profile::Dynamic);
    }
    cudaStream_t st; CU(cudaStreamCreate(&st));
    float *logits=alloc<float>(512*256),*x=alloc<float>(10240*256),*weights=alloc<float>(10240);
    auto slots=alloc<const uint8_t*>(512);
    std::mt19937 rng(1234);
    for(int i=0;i<10240*256;i++) x[i]=(int(rng()%8192)-4096)*.012345f;
    for(int i=0;i<10240;i++) weights[i]=(int(rng()%400)-200)*.002341f;
    Buffers a,b;
    constexpr auto ref=g::Profile::Dynamic;
    for(auto p:{g::Profile::Qwen40,g::Profile::Flash48}) {
        int E=p==g::Profile::Qwen40?256:512, K=E==256?8:10, H=E==256?2048:2560;
        for(int m:{1,2,3,4,5,6,7,8,31,256}) {
            auto launch=[&](g::Profile pf,Buffers &buf,int op) {
                if(op==0)g::route(pf,m,st,logits,E,K,E,buf.ids,buf.w,slots,buf.mask);
                if(op==1 && m<=8)g::group(pf,st,buf.ids,buf.w,slots,buf.hits,K,m*K);
                if(op==2)g::norm(pf,m,st,x,weights,buf.y,4,H,4*H,1e-6f);
            };
            for(int variant=0;variant<8;variant++){
                for(int j=0;j<E;j++)slots[j]=variant==0||((variant%3==2)&&j%2)?nullptr:(const uint8_t*)(x+j);
                for(int j=0;j<m*E;j++)logits[j]=variant==0?0.f:variant==1?(j%32? -10000.f:1.f):
                    variant==2?float(j%7):variant==3?(j%E==0?500.f:-500.f):float(int(rng()%2000)-1000)*.0137f;
                for(int op=0;op<3;op++) {launch(ref,a,op);launch(p,b,op);}
                CU(cudaStreamSynchronize(st));
                CHECK(!memcmp(a.ids,b.ids,m*K*sizeof(int)));
                CHECK(!memcmp(a.w,b.w,m*K*sizeof(float)));
                CHECK(!memcmp(a.mask,b.mask,m*sizeof(unsigned)));
                CHECK(!memcmp(a.y,b.y,m*4*H*sizeof(float)));
                if(m<=8)check_group(a,b,m*K);
                if(variant==0) {
                    g::norm(ref,m,st,a.y,weights,a.y,4,H,4*H,1e-6f);
                    g::norm(p,m,st,b.y,weights,b.y,4,H,4*H,1e-6f);
                    g::route(p,m,st,logits,E,K,E,b.ids,b.w);
                    CU(cudaStreamSynchronize(st));
                    CHECK(!memcmp(a.y,b.y,m*4*H*sizeof(float)));
                    CHECK(!memcmp(a.ids,b.ids,m*K*sizeof(int)));
                }
            }
            if(m!=1 && m!=8 && m!=256)continue;
            for(int op=0;op<3;op++){
                if(op==1&&m>8)continue;
                cudaGraphExec_t exec[2];cudaGraph_t graph[2];
                cudaEvent_t start,stop;CU(cudaEventCreate(&start));CU(cudaEventCreate(&stop));
                for(int i=0;i<2;i++){
                    CU(cudaStreamBeginCapture(st,cudaStreamCaptureModeGlobal));
                    for(int j=0;j<64;j++) launch(i?p:ref,b,op);
                    CU(cudaStreamEndCapture(st,&graph[i]));
                    CU(cudaGraphInstantiate(&exec[i],graph[i],nullptr,nullptr,0));
                    CU(cudaGraphLaunch(exec[i],st));CU(cudaStreamSynchronize(st));
                }
                float us[2][9];
                for(int trial=0;trial<9;trial++) for(int arm=0;arm<2;arm++){
                    int i=arm^(trial&1);
                    CU(cudaEventRecord(start,st));
                    for(int j=0;j<5;j++)CU(cudaGraphLaunch(exec[i],st));
                    CU(cudaEventRecord(stop,st));CU(cudaEventSynchronize(stop));
                    float ms; CU(cudaEventElapsedTime(&ms,start,stop));us[i][trial]=ms*1000.f/320;
                }
                for(int i=0;i<2;i++){
                    std::sort(us[i],us[i]+9);CU(cudaGraphExecDestroy(exec[i]));CU(cudaGraphDestroy(graph[i]));
                }
                CU(cudaEventDestroy(start));CU(cudaEventDestroy(stop));
                printf("%s M=%d %s us %.3f -> %.3f\n",g::name(p),m,op==0?"route":op==1?"group":"norm",us[0][4],us[1][4]);
            }
        }
    }
    CU(cudaStreamDestroy(st));
    puts("PASS 160 cases: IDs weights masks descriptors and RMSNorm bitwise");
}
