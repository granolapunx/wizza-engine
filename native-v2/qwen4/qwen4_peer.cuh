#pragma once
// The main GPU runs the existing target kernels. Peer-resident weights remain
// byte-identical. Probe kernel loads (not just the copy engine) before use.
__global__ void peer_read_test(const uint4 *src,uint4 *dst,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) dst[i]=src[i];
}
struct PeerWeights {
    int home=-1, other=-1;
    uint8_t *remote=nullptr, *stage=nullptr;
    size_t capacity=0;
    bool owned=false;
    double gbps=0;
    bool holds(const void *p) const {
        return remote && uintptr_t(p)-uintptr_t(remote)<capacity;
    }
    void release() {
        if(other<0) return;
        if(remote && cudaSetDevice(other)==cudaSuccess) cudaFree(remote);
        cudaSetDevice(home);
        if(stage) cudaFree(stage);
        if(owned) cudaDeviceDisablePeerAccess(other);
        remote=stage=nullptr; other=-1; owned=false; capacity=0;
    }
    bool open(int primary,size_t stride,size_t missing,cudaStream_t st) {
        const char *mode=getenv("WIZZA_Q4_P2P");
        if(!mode || (strcmp(mode,"auto") && strcmp(mode,"1")) || !missing || !stride) return false;
        int count=0;
        if(cudaGetDeviceCount(&count)!=cudaSuccess || count<2) return false;
        home=primary;
        constexpr size_t N=8u<<20;
        for(int i=0;i<count;++i) {
            int can=0;
            if(i==home || cudaDeviceCanAccessPeer(&can,home,i)!=cudaSuccess || !can) continue;
            other=i;
            cudaError_t rc=cudaDeviceEnablePeerAccess(i,0);
            owned=rc==cudaSuccess;
            if(!owned && rc!=cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); release(); continue; }
            cudaGetLastError();
            bool ok=cudaMalloc(&stage,std::max(N,stride))==cudaSuccess && cudaSetDevice(i)==cudaSuccess;
            size_t free=0,total=0;
            ok=ok && cudaMemGetInfo(&free,&total)==cudaSuccess;
            // Preserve at least 1 GiB or 1/4 of the secondary card. Never
            // consume more than half of its free bytes.
            size_t reserve=std::max<size_t>(1ull<<30,total/4);
            capacity=std::min(missing,(free>reserve?std::min(free/2,free-reserve):0)/stride)*stride;
            ok=ok && capacity>=N && cudaMalloc(&remote,capacity)==cudaSuccess &&
                cudaMemset(remote,0x5a,N)==cudaSuccess && cudaDeviceSynchronize()==cudaSuccess;
            if(cudaSetDevice(home)!=cudaSuccess) { release(); return false; }
            if(ok) {
                auto run=[&]{
                    peer_read_test<<<N/(16*256),256,0,st>>>(reinterpret_cast<uint4*>(remote),
                                                           reinterpret_cast<uint4*>(stage),int(N/16));
                };
                run();
                ok=cudaStreamSynchronize(st)==cudaSuccess;
                auto t=std::chrono::steady_clock::now();
                for(int j=0;j<6 && ok;++j) run();
                ok=ok && cudaStreamSynchronize(st)==cudaSuccess;
                double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
                gbps=seconds>0 ? 6*N/seconds/1.e9:0;
                std::vector<uint8_t> check(N);
                ok=ok && cudaMemcpy(check.data(),stage,N,cudaMemcpyDeviceToHost)==cudaSuccess &&
                   std::all_of(check.begin(),check.end(),[](uint8_t b){return b==0x5a;});
                if(ok && gbps>=32.) return true;
            }
            release();
            cudaGetLastError();
        }
        return false;
    }
};
