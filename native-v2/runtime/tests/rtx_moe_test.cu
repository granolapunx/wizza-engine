#include "wizza/core/host_graph_launch.hpp"
#include "../src/kernels/cuda/rtx_resident.cuh"
#include "wizza/core/device_hits_plan.hpp"
#include "wizza/core/graph.hpp"
#include <random>
#include <algorithm>
#include "wizza/kernels/native_moe.hpp"
#include "wizza/core/geometry.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace wizza::kernels;
static void check(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
template<class T> struct Buffer {
    T* dev = nullptr;
    std::vector<T> host;
    explicit Buffer(size_t size): host(size) { check(cudaMalloc(&dev,size*sizeof(T))); }
    ~Buffer() { cudaFree(dev); }
    void send() { check(cudaMemcpy(dev,host.data(),host.size()*sizeof(T),cudaMemcpyHostToDevice)); }
    void read() { check(cudaMemcpy(host.data(),dev,host.size()*sizeof(T),cudaMemcpyDeviceToHost)); }
};

static void verify(cudaStream_t stream, int t, int n, int k, ExpertSource source, bool gate, int pattern) {
    Buffer<float> cpu(t*k*n), gpu(t*k*n), weight(t*k), shared(t*n), output(t*n), logit(t);
    Buffer<int32_t> dst(t*k), count(1);
    Buffer<unsigned> bits(8);
    std::vector<float> ref(t*n);
    int hits = 0;
    for (int row=0; row<t*k; ++row) {
        bool live = pattern == 2 || (pattern == 1 && row%3 != 0);
        if (live) { dst.host[hits++] = row; bits.host[row/32] |= 1u<<(row%32); }
        float w = float(1 + row%7) / 32;
        weight.host[row] = w;
        for (int c=0; c<n; ++c) {
            int i=row*n+c, o=(row/k)*n+c;
            float a = float((i*23)%137-68)/128, b = float((i*11)%47-23)/64;
            float v = a;
            if (source == ExpertSource::split && live) { v = b; a = NAN; }
            if (source == ExpertSource::overlay && live) v += b;
            cpu.host[i] = a;
            gpu.host[i] = live ? b : NAN;
            ref[o] = std::fma(w,v,ref[o]);
        }
    }
    count.host[0] = hits;
    for (int i=0; i<t*n; ++i) {
        shared.host[i] = float((i%33)-16)/32;
        ref[i] += shared.host[i] * (gate ? .5f : 1.f);
    }
    cpu.send(); gpu.send(); shared.send(); weight.send(); logit.send(); dst.send(); count.send();
    bits.send();
    Buffer<float> staging(t*k*n);
    Buffer<uint32_t> ready(1);
    const bool cold=source==ExpertSource::split && t<=8;
    if (cold) {
        ready.host[0]=372;
        ready.send();
        check(cudaMemsetAsync(staging.dev,255,t*k*n*sizeof(float),stream));
        stage_cpu_misses(staging.dev,cpu.dev,t*k,n,bits.dev,ready.dev,372,stream);
        check(cudaStreamSynchronize(stream));
        staging.read();
        for (int i=0;i<t*k*n;++i) {
            bool hit=(bits.host[(i/n)/32]>>((i/n)%32))&1;
            if (hit ? !std::isnan(staging.host[i]) : staging.host[i]!=cpu.host[i])
                throw std::runtime_error("cold transfer touched an invalid row");
        }
    }
    for (int packed=0;packed<2;++packed) {
    reduce_experts(source,{packed && cold ? staging.dev : cpu.dev,weight.dev,shared.dev,output.dev,n,k,t,
        gate ? logit.dev : nullptr,gpu.dev,dst.dev,count.dev,packed ? bits.dev : nullptr},stream);
    check(cudaStreamSynchronize(stream));
    output.read();
    for (int i=0; i<t*n; ++i) {
        if (ref[i] != output.host[i]) {
            std::fprintf(stderr,"source %d t %d n %d k %d index %d expected %g got %g\n",
                         int(source),t,n,k,i,ref[i],output.host[i]);
            throw std::runtime_error("expert reduction mismatch");
        }
    }
    }
}
static void verify_plan(cudaStream_t s,int k) {
    const int experts=k==8 ? 256 : 512;
    constexpr int cap=256;
    Buffer<int> ids(cap),slots(experts),out(8*cap+32);
    Buffer<unsigned long long> offsets(experts);
    Buffer<unsigned> bits(8);
    std::vector<int> expected(out.host.size());
    std::mt19937 rng(48649);
    for (int e=0;e<experts;e++) offsets.host[e]=(experts-e)*640;
    offsets.send();
    const auto* base=reinterpret_cast<const uint8_t*>(ids.dev);
    const auto launch=experts==256 ? wizza::rtx::plan_hits<256> : wizza::rtx::plan_hits<512>;
    int tested=0;
    for (int n : {0,1,7,8,10,16,31,32,33,48,63,64,65,80,95,96,97,120,127,128,129,160,255,256}) {
        for (int rep=0;rep<64;rep++) {
            for (int e=0;e<experts;e++) slots.host[e]=rep==0 || (rep>1 && (rng()%3)) ? e : -1;
            for (int i=0;i<n;i++) {
                int id=int(rng()%experts);
                if (rep==2) id=experts-1;
                if (rep==3) id=i%2 ? -1 : experts;
                if (rep==4) id=i%13;
                if (rep==5) id=i;
                if (rep==6) id=(i%32)*4;
                if (rep>6 && rep%2) id=int(rng()%17);
                ids.host[i]=id;
            }
            std::fill(out.host.begin(),out.host.end(),-1);
            std::fill(expected.begin(),expected.end(),-1);
            ids.send(); slots.send(); out.send();
            const long long capacity=rep%3 ? cap : std::max(n,1);
            wizza::core::build_device_hits_plan(ids.host.data(),n,k,slots.host.data(),experts,
                uintptr_t(base),rep%2 ? offsets.host.data() : nullptr,128,expected.data(),capacity);
            launch(ids.dev,n,k,slots.dev,experts,base,rep%2 ? offsets.dev : nullptr,128,out.dev,capacity,s,bits.dev);
            check(cudaGetLastError());
            check(cudaStreamSynchronize(s));
            out.read();
            bits.read();
            for (int i=0;i<std::max(1,(n+31)/32)*32;i++) {
                const int e=i<n ? ids.host[i] : -1;
                const bool live=unsigned(e)<unsigned(experts) && slots.host[e]>=0;
                if (((bits.host[i/32]>>(i%32))&1u)!=live)
                    throw std::runtime_error("resident bit mismatch");
            }
            if (expected!=out.host) {
                std::fprintf(stderr,"plan mismatch n=%d k=%d case=%d\\n",n,k,rep);
                throw std::runtime_error("Wizza device plan mismatch");
            }
            ++tested;
        }
    }
    std::printf("Wizza expert plans K=%d passed %d cases\n",k,tested);
}

static void verify_capture(cudaStream_t s) {
    Buffer<int> value(1);
    std::string error;
    {
        wizza::core::GraphCapture aborted(s,"abort");
        if (!aborted.begin(error) || aborted.begin(error)) throw std::runtime_error("nested capture");
        check(cudaMemsetAsync(value.dev,3,4,s));
    }
    cudaStreamCaptureStatus status{};
    check(cudaStreamIsCapturing(s,&status));
    if (status!=cudaStreamCaptureStatusNone) throw std::runtime_error("capture did not abort");
    cudaGraphExec_t exec=nullptr;
    {
        wizza::core::GraphCapture c(s,"recovery");
        if (c.finish(error) || !c.begin(error)) throw std::runtime_error("bad graph state");
        check(cudaMemsetAsync(value.dev,1,4,s));
        if (!c.finish(error) || !c.instantiate(exec,error)) throw std::runtime_error(error);
        if (c.instantiate(exec,error)) throw std::runtime_error("double instantiation");
    }
    int device=-1;
    check(cudaGetDevice(&device));
    wizza::core::GraphSubmitter submitter;
    int releases=0;
    for (int i=0; i<1024; ++i) {
        wizza::core::HostGraphLaunch request(submitter,exec,s,device,i!=0,[&] { ++releases; });
        if (i!=12) {
            check(request.finish());
            check(request.finish());
        }
    }
    if (releases!=1 || submitter.pending()) throw std::runtime_error("launch cleanup");
    std::puts("Wizza graph submission passed 1024 replays");
    check(cudaStreamSynchronize(s));
    value.read();
    check(cudaGraphExecDestroy(exec));
    if (value.host[0]!=0x01010101) throw std::runtime_error("bad graph replay");
    std::puts("Wizza graph cleanup and replay passed");
}
int main() {
    cudaStream_t s;
    check(cudaStreamCreate(&s));
    constexpr int k = wizza::core::kCompiledGeometry.n_expert_used;
    verify_capture(s);
    verify_plan(s,k);
    int cases=0;
    for (int t : {1,2,3,4,5,6,7,8,12,16}) for (bool gated : {false,true}) {
        for (auto mode : {ExpertSource::dense,ExpertSource::resident,ExpertSource::split,ExpertSource::overlay})
            for (int pattern : {0,1,2}) {
                verify(s,t,2052,k,mode,gated,pattern);
                cases+=2;
            }
        verify(s,t,259,3,ExpertSource::dense,gated,0);
        cases+=2;
    }
    check(cudaStreamDestroy(s));
    std::printf("Wizza RTX MoE K=%d passed %d cases\n",k,cases);
}

