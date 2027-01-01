// Exhaustive equivalence of the IQ4_XS and IQ4_NL register decoding.
#define WIZZA_Q4_REGISTER_LUT 1
#include "qwen4_kernels.cuh"
#include <cstdio>
#include <cassert>
using namespace wizza;
__global__ void check_lanes(int *bad) {
    unsigned n=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned lo=(n&15)|((n&240)<<4)|((n&3840)<<8)|((n&61440)<<12);
    unsigned bits=lo|((~lo&0x0f0f0f0fu)<<4);
    for(int j=0;j<2;++j) {
        unsigned v=bits>>(4*j);
        unsigned result=quant::d_iq4_lanes(v);
        for(int i=0;i<4;++i) {
            int want=quant::d_iq4nl[(v>>(8*i))&15];
            int got=(signed char)(result>>(8*i));
            if (want!=got) atomicAdd(bad,1);
        }
    }
}
int main() {
    int *bad=nullptr;
    assert(cudaMallocManaged(&bad,sizeof(int))==cudaSuccess);
    *bad=0;
    check_lanes<<<256,256>>>(bad);
    assert(cudaDeviceSynchronize()==cudaSuccess);
    assert(*bad==0);
    puts("PASS IQ4_XS and IQ4_NL packed lanes, both nibble positions, all 65536 combinations");
    return 0;
}
