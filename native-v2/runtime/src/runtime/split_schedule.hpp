#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace wizza::core_v3 {

// Decide where the submitting thread spends the gate phase. Compare the
// same approximate CPU workload and transfer count with both schedules.
// Only measurements from actual execution are used. No inference is replayed.
class SplitSchedule {
    static constexpr int samples=8;
    struct Bucket {
        uint64_t ns[2][samples]{};
        int turns=0;
        bool concurrent=false;
        bool next() const {
            if(turns>=2*samples) return concurrent;
            const unsigned r=unsigned(turns)&3u;
            return r==1 || r==2; // alternate ABBA
        }
        void observe(uint64_t elapsed) {
            if(!elapsed || turns>=2*samples) return;
            ns[int(next())][turns/2]=elapsed;
            if(++turns==2*samples) {
                for(auto &s:ns) std::sort(s,s+samples);
                double a=double(ns[0][3])+ns[0][4];
                double b=double(ns[1][3])+ns[1][4];
                // Prefer serial on ties or a poor upper quartile.
                concurrent=(b < a*.96 && ns[1][5] <= double(ns[0][5])*1.05);
            }
        }
    };
    // Bucket by layer, transfer count and remaining CPU work. Avoid
    // mixing expert types or tiny and heavy miss sets on the same layer.
    Bucket data[64][4][4]{};
public:
    // The optional schedules require evidence at model level before rollout.
    static int setting(const char *s) {
        if(s && !std::strcmp(s,"auto")) return -1;
        return s && !std::strcmp(s,"1") ? 1 : 0;
    }
    static int band(int tasks) {
        return tasks<6?0:tasks<12?1:tasks<24?2:3;
    }
    static bool valid(int layer,int split,int tasks) {
        return layer>=0 && layer<64 && split>=1 && split<=4 && tasks>0;
    }
    bool pick(int layer,int split,int tasks,bool &measure) const {
        measure=false;
        if(!valid(layer,split,tasks)) return false;
        const auto &b=data[layer][split-1][band(tasks)];
        measure=b.turns<2*samples;
        return b.next();
    }
    void record(int layer,int split,int tasks,uint64_t ns) {
        if(valid(layer,split,tasks)) data[layer][split-1][band(tasks)].observe(ns);
    }
};

// Roofline-guarded Auto CPU+GPU Shared Prefill MoE selector (Wave A).
// Dense long prompts (m=14K, avg_rows=275..441) are compute-bound on GPU Tensor Cores
// once PCIe waves land; stealing experts to CPU there is slower. On medium/sparse
// prompts where avg_rows <= 24 and AVX-512 VNNI is available, CPU reads cold/sparse
// experts straight from DDR5 (44 GB/s) without paying PCIe wave overhead or MMA padding.
struct PrefillCpuShare {
    static inline bool should_share(
        bool has_vnni, int n_threads, int m_rows, int n_experts, int n_used,
        double last_bg_dma_ms, double last_moe_ms) {
        if (!has_vnni || n_threads < 4 || m_rows <= 0 || n_experts <= 0 || n_used <= 0)
            return false;
        const double avg_rows = (double(m_rows) * double(n_used)) / double(n_experts);
        if (m_rows > 1024 || avg_rows > 24.0) return false;
        // Prefer sharing whenever DMA dominates (or on cold first layer before timing exists).
        return (last_bg_dma_ms <= 0.0) || (last_bg_dma_ms >= last_moe_ms * 0.85);
    }
};

} // namespace wizza::core_v3
