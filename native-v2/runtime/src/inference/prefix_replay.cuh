#pragma once
#include <cuda_runtime.h>

namespace wizza::runtime {
// Partial commits use stable recurrence buffers. Position is a device input,
// not a captured scalar. Keep the two ping-pong states in separate graphs.
class PrefixReplay {
    struct Entry { cudaGraphExec_t exec=nullptr; unsigned uses=0; bool bypass=false; };
    Entry table[2][17]{};
public:
    PrefixReplay()=default;
    PrefixReplay(const PrefixReplay&)=delete;
    PrefixReplay& operator=(const PrefixReplay&)=delete;
    unsigned long long launches=0;
    template<class Body>
    bool run(cudaStream_t st, bool parity, int count, Body body) {
        if(count<1 || count>16) return false;
        Entry& e=table[parity][count];
        if(e.exec) { ++launches; return cudaGraphLaunch(e.exec,st)==cudaSuccess; }
        if(!e.bypass && ++e.uses>=3) {
            cudaGraph_t graph=nullptr;
            if(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal)==cudaSuccess) {
                body();
                auto status=cudaStreamEndCapture(st,&graph);
                if(status==cudaSuccess && graph) {
                    cudaGraphExec_t exe=nullptr;
                    auto rc=cudaGraphInstantiate(&exe,graph,nullptr,nullptr,0);
                    cudaGraphDestroy(graph);
                    if(rc==cudaSuccess) {
                        e.exec=exe;
                        ++launches;
                        return cudaGraphLaunch(exe,st)==cudaSuccess;
                    }
                    if(rc!=cudaErrorMemoryAllocation) return false;
                } else return false;
            }
            cudaGetLastError();
            e.bypass=true;
        }
        body();
        return cudaPeekAtLastError()==cudaSuccess;
    }
    void clear() {
        for(auto& bank:table) for(auto& e:bank) {
            if(e.exec) cudaGraphExecDestroy(e.exec);
            e={};
        }
    }
};
}
