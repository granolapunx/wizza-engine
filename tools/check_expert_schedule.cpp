// Link against the same CPU kernels and geometry as the worker.
// Run in separate processes to change scheduling flags (read once).
#include "wizza/kernels/cpu/native_expert.hpp"
#include "wizza/kernels/cpu/pool.hpp"
#include <algorithm>
#include <memory>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
using namespace wizza::kernels::cpu;
int main() {
    constexpr int H = 2048, D = 512, M = 9, T = 5;
    unsigned seed = 17;
    auto next = [&]() { seed = seed * 1664525u + 1013904223u; return (seed >> 24); };
    auto pool = std::make_unique<ExpertPool>(5, false, true);
    int nchecks = 0;
    for (int type : {8,12,13,23}) {
        NativeFmt f;
        std::string err;
        if (!native_fmt(type, type, H, D, f, err)) {
            std::fprintf(stderr, "type %d: %s\n", type, err.c_str());
            return 2;
        }
        std::vector<unsigned char> weights(M * f.bytes), acts(T * f.act_bytes), tmp(T * f.h_bytes);
        // Finite positive, small FP16 scales in all formats, varying packed data.
        for (auto& b : weights) b = (unsigned char)(0x20 + (next() & 7));
        std::vector<float> x(H), ref(M*T*H), out(M*T*H), hidden(T*D);
        float* ff[T];
        const void* hq[T];
        for (int t = 0; t < T; ++t) {
            for (auto& elem : x) elem = (int(next()) - 128) * 0.0001f;
            native_quant_act(f, x.data(), acts.data() + t*f.act_bytes);
            ff[t] = hidden.data() + t*D;
            hq[t] = tmp.data() + t*f.h_bytes;
        }
        for (int count : {1,2,4,7,M}) {
            ExpertJobMulti jobs[M]{};
            for (int e = 0; e < count; ++e) {
                auto& job = jobs[e];
                job.nt = 1 + (e*3 + count) % T;
                job.blob = weights.data() + e*f.bytes;
                float* oracle[T]{};
                for (int t = 0; t < job.nt; ++t) {
                    job.nact[t] = acts.data() + t*f.act_bytes;
                    job.out[t] = out.data() + (e*T+t)*H;
                    oracle[t] = ref.data() + (e*T+t)*H;
                }
                native_gu_rows(f, job.blob, job.nact, job.nt, ff, 0, D);
                for (int t = 0; t < job.nt; ++t) native_quant_h(f, ff[t], tmp.data() + t*f.h_bytes);
                native_down_rows(f, job.blob, hq, job.nt, oracle, 0, H);
                for (int t = 0; t < job.nt; ++t)
                    for (int r = 0; r < H; ++r) if (!std::isfinite(oracle[t][r])) return 3;
            }
            for (int repeat = 0; repeat < 12; ++repeat) {
                std::fill(out.begin(), out.end(), -1.0f);
                pool->run_split_multi_native(f, jobs, count);
                for (int e = 0; e < count; ++e) {
                    if (jobs[e].blob != weights.data()+e*f.bytes || jobs[e].nt != 1+(e*3+count)%T) return 4;
                    if (std::memcmp(ref.data()+e*T*H, out.data()+e*T*H, jobs[e].nt*H*sizeof(float))) {
                        std::fprintf(stderr, "output mismatch type %d count %d e %d\n", type, count, e);
                        return 5;
                    }
                }
                ++nchecks;
            }
        }
    }
    std::printf("PASS %d native CPU batches against serial rows\n", nchecks);
}
