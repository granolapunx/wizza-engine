#pragma once
#include <cuda_runtime.h>

namespace wizza::runtime {
// Own the dependencies, never own caller storage. The producer publishes
// immutable activations. The two projections can then use disjoint scratch.
class ExpertFork {
    cudaStream_t stream=nullptr;
    cudaEvent_t input=nullptr, output=nullptr;
public:
    bool create() {
        if(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess &&
           cudaEventCreateWithFlags(&input,cudaEventDisableTiming)==cudaSuccess &&
           cudaEventCreateWithFlags(&output,cudaEventDisableTiming)==cudaSuccess) return true;
        clear(); cudaGetLastError(); return false;
    }
    cudaStream_t lane() const {return stream;}
    bool begin(cudaStream_t parent) {
        return cudaEventRecord(input,parent)==cudaSuccess &&
               cudaStreamWaitEvent(stream,input,0)==cudaSuccess;
    }
    bool finish(cudaStream_t parent) {
        return cudaEventRecord(output,stream)==cudaSuccess &&
               cudaStreamWaitEvent(parent,output,0)==cudaSuccess;
    }
    void clear() {
        if(stream) cudaStreamDestroy(stream);
        if(input) cudaEventDestroy(input);
        if(output) cudaEventDestroy(output);
        stream=nullptr; input=nullptr; output=nullptr;
    }
};
}
