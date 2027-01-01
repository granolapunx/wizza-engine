#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>
#include <unordered_map>

#include "dispatch_policy.hpp"

namespace wizza::runtime {
// Replay dense projections and routing on the compute stream. End capture
// before the fork to the transfer stream so each external fence belongs
// to exactly one launch, even as batch width and recurrent state change.
class LayerDispatch {
    struct Node { cudaGraphExec_t graph; uint64_t touch; };
    std::unordered_map<uint64_t, Node> entries;
    uint64_t clock=0;
    // Reduce churn on rare widths. Cache the first hot shapes right
    // away, then require two accesses and evict the oldest shape.
    struct Recent {uint64_t key=0;uint64_t at=0;};
    Recent seen[2048]{};
    bool admit(uint64_t k) {
        if(entries.size()<384) return true;
        uint64_t mix=(k^(k>>27))*0x9e3779b97f4a7c15ULL;
        auto &r=seen[mix>>53];
        bool hot=r.at && r.key==k && clock-r.at<1536;
        r={k,clock};
        if(!hot) return false;
        auto oldest=entries.begin();
        for(auto i=entries.begin();i!=entries.end();++i)
            if(i->second.touch<oldest->second.touch) oldest=i;
        if(clock-oldest->second.touch<448) return false;
        if(oldest->second.graph) cudaGraphExecDestroy(oldest->second.graph);
        entries.erase(oldest);
        return true;
    }
public:
    uint64_t launches=0, direct=0;
    size_t resident() const { return entries.size(); }
    static uint64_t key(unsigned layer,unsigned batch,unsigned bucket,
                        bool taps,bool verify,bool state) {
        return uint64_t(bucket)<<32 | uint64_t(layer)<<16 | uint64_t(batch)<<8 |
               unsigned(taps)*4u | unsigned(verify)*2u | unsigned(state);
    }
    template<class F> bool submit(uint64_t key,cudaStream_t compute,F body,bool *did_capture=nullptr) {
        ++clock;
        auto it=entries.find(key);
        if(it==entries.end()) {
            // Cap residency even on long chats with many QSA buckets.
            if(!admit(key)) { ++direct; body(); return true; }
            if(did_capture) *did_capture=true;
            cudaGraphExec_t exec=nullptr;
            if(cudaStreamBeginCapture(compute,cudaStreamCaptureModeThreadLocal)==cudaSuccess) {
                body();
                cudaGraph_t graph=nullptr;
                if(cudaStreamEndCapture(compute,&graph)==cudaSuccess && graph) {
                    cudaGraphExec_t candidate=nullptr;
                    if(cudaGraphInstantiate(&candidate,graph,nullptr,nullptr,0)==cudaSuccess)
                        exec=candidate;
                    cudaGraphDestroy(graph);
                }
            }
            if(!exec) cudaGetLastError();
            it=entries.emplace(key,Node{exec,clock}).first;
        }
        it->second.touch=clock;
        if(!it->second.graph) { ++direct; body(); return true; }
        if(cudaGraphLaunch(it->second.graph,compute)!=cudaSuccess) return false;
        ++launches;
        return true;
    }
    void clear() {
        for(auto &entry:entries) if(entry.second.graph) cudaGraphExecDestroy(entry.second.graph);
        entries.clear();
    }
};
}
