#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace wizza::rtx {
// Each active expert owns a bit mask per warp. One elected lane publishes
// the mask. The first active row of an expert reserves a contiguous range
// for all its rows, including rows in later warps.
template<int Warps, int Experts>
__global__ void resident_index(const int32_t* ids,int entries,int k,const int32_t* slots,
                               int experts,const uint8_t* base,const unsigned long long* offsets,
                               long long stride,int32_t* plan,long long cap,unsigned* ready) {
    constexpr unsigned full=0xffffffffu;
    constexpr int lanes=32;
    static_assert(Warps<=8 && Experts%lanes==0);
    __shared__ unsigned membership[Warps][Experts];
    __shared__ unsigned prefix[Warps*lanes], totals[Warps];
    const int row=threadIdx.x, lane=row%lanes, warp=row/lanes;
    const int e=row<entries ? ids[row] : -1;
    const int slot=unsigned(e)<unsigned(experts) ? slots[e] : -1;
    const bool active=slot>=0;
    // Row ownership is known before bucketing. Publish it once for all
    // reduction tiles, including inactive rows in the last word.
    if (ready) {
        const auto word=__ballot_sync(full,active);
        if (!lane) ready[warp]=word;
    }
    const unsigned mask=__match_any_sync(full,active ? e : -1);
    const int first_lane=__ffs(mask)-1;
    const unsigned prior=(1u<<lane)-1u;
    int leader=warp*lanes+first_lane;
    int count=__popc(mask), rank=__popc(mask&prior);
    if constexpr (Warps>1) {
#pragma unroll
        for (int i=lane;i<Experts;i+=lanes) membership[warp][i]=0;
        __syncwarp();
        if (active && first_lane==lane) membership[warp][e]=mask;
        __syncthreads();
        if (active) {
#pragma unroll
            for (int other=0;other<Warps;++other) {
                if (other==warp) continue;
                const auto bits=membership[other][e];
                count+=__popc(bits);
                if (other<warp && bits) {
                    leader=min(leader,other*lanes+__ffs(bits)-1);
                    rank+=__popc(bits);
                }
            }
        }
    }
    const bool owner=active && leader==row;
    const unsigned need=owner ? (unsigned(count)<<16)+1u : 0u;
    unsigned end=need;
#pragma unroll
    for (int jump=1;jump<lanes;jump*=2) {
        const auto neighbor=__shfl_up_sync(full,end,jump);
        if (lane>=jump) end+=neighbor;
    }
    unsigned before, total;
    if constexpr (Warps==1) {
        before=__shfl_sync(full,end-need,leader);
        total=__shfl_sync(full,end,31);
    } else {
        prefix[row]=end-need;
        if (lane==31) totals[warp]=end;
        __syncthreads();
        before=prefix[leader];
        total=0;
#pragma unroll
        for (int w=0;w<Warps;++w) {
            if (w<leader/lanes) before+=totals[w];
            total+=totals[w];
        }
    }
    const auto pointers=(6+cap*3)&~1LL;
    auto* starts=plan+4;
    auto* dest=starts+cap+1;
    auto* tok=dest+cap;
    const int first=before>>16;
    if (owner) {
        const int bucket=before&65535;
        const auto delta=offsets ? offsets[slot] : uint64_t(slot)*stride;
        reinterpret_cast<unsigned long long*>(plan+pointers)[bucket]=uintptr_t(base)+delta;
        starts[bucket]=first;
    }
    if (active) {
        dest[first+rank]=row;
        tok[first+rank]=row/k;
    }
    if (row==0) {
        const auto groups=total&65535u;
        plan[0]=groups;
        plan[1]=starts[groups]=plan[pointers+4*cap]=total>>16;
        plan[2]=0;
    }
}

template<int Experts>
inline void plan_hits(const int32_t* ids,int n,int k,const int32_t* slots,int experts,
                      const uint8_t* base,const unsigned long long* offsets,long long stride,
                      int32_t* plan,long long cap,cudaStream_t stream,unsigned* ready) {
    if (n<=32) resident_index<1,Experts><<<1,32,0,stream>>>(ids,n,k,slots,experts,base,offsets,stride,plan,cap,ready);
    else if (n<=64) resident_index<2,Experts><<<1,64,0,stream>>>(ids,n,k,slots,experts,base,offsets,stride,plan,cap,ready);
    else if (n<=96) resident_index<3,Experts><<<1,96,0,stream>>>(ids,n,k,slots,experts,base,offsets,stride,plan,cap,ready);
    else if (n<=128) resident_index<4,Experts><<<1,128,0,stream>>>(ids,n,k,slots,experts,base,offsets,stride,plan,cap,ready);
    else resident_index<8,Experts><<<1,256,0,stream>>>(ids,n,k,slots,experts,base,offsets,stride,plan,cap,ready);
}
}
