#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace wizza::core_v3 {
// Opt-in, two timestamp events. The plugin already synchronizes the stream
// for token selection, so sampling this interval requires no additional wait.
struct HeadEvents {
    cudaEvent_t start=nullptr,end=nullptr;
    uint64_t ns=0,calls=0,rows=0;
    bool armed=false;
    HeadEvents()=default;
    HeadEvents(const HeadEvents&)=delete;
    HeadEvents& operator=(const HeadEvents&)=delete;

    bool enable() {
        if (start && end) return true;
        if (cudaEventCreate(&start)==cudaSuccess && cudaEventCreate(&end)==cudaSuccess)
            return true;
        clear();
        cudaGetLastError();
        return false;
    }
    void begin(cudaStream_t s) {
        armed=start && cudaEventRecord(start,s)==cudaSuccess;
    }
    void finish(cudaStream_t s) {
        if (armed && cudaEventRecord(end,s)!=cudaSuccess) armed=false;
    }
    void collect(int n) {
        if (!armed) return;
        armed=false;
        float ms=0;
        if (cudaEventElapsedTime(&ms,start,end)==cudaSuccess) {
            ns+=uint64_t(double(ms)*1e6+.5);
            rows+=n;
            ++calls;
        }
    }
    void clear() {
        if (start) cudaEventDestroy(start);
        if (end) cudaEventDestroy(end);
        start=end=nullptr;
        armed=false;
    }
};
} // namespace wizza::core_v3
