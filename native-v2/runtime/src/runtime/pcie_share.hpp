// Wizza Native Runtime v4 — Dynamic PCIe-GPU Cold-Miss Splitter & Zero-Copy ADAPT_FETCH=2
// 100% Wizza clean-room implementation.
//
// Measures real pinned H2D PCIe bandwidth at startup, dynamically tracks live CPU cold-miss
// throughput (GB/s), and computes the optimal fraction of each layer's cold misses to stream
// over PCIe and execute on GPU in parallel with CPU workers!
//
// When a cold miss is routed to PCIe->GPU split, ADAPT_FETCH=2 allows staging it directly into
// an available/evicted permanent VRAM expert cache slot, giving ZERO-COPY cache admission!
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace wizza::runtime {

class PcieShareController {
public:
    double link_gbps = 0.0;
    double cpu_gbps = 24.0; // updated live from measured CPU cold-miss throughput
    double pcie_frac = 0.0;
    bool enabled = false;
    bool adapt_fetch2 = false;
    uint64_t split_count = 0;
    uint64_t direct_admits = 0;

    // Measure real pinned Host->Device PCIe link bandwidth (takes < 8 ms at boot).
    bool init(int device_ord, size_t total_vram_bytes, bool allow_split = true, double init_cpu_gbps = 28.0) {
        enabled = false;
        adapt_fetch2 = false;
        link_gbps = 0.0;
        pcie_frac = 0.0;
        if (!allow_split) return false;

        // Skip PCIe split only on integrated/unified memory devices (e.g. DGX Spark GB10)
        // where CPU & GPU share the same LPDDR5X memory bus.
        int integrated = 0;
        if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device_ord) == cudaSuccess && integrated) {
            return false;
        }

        constexpr size_t kProbeBytes = 16u << 20; // 16 MiB
        void *h_buf = nullptr;
        void *d_buf = nullptr;
        cudaStream_t st = nullptr;
        if (cudaHostAlloc(&h_buf, kProbeBytes, cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(&d_buf, kProbeBytes) != cudaSuccess ||
            cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) {
            if (st) cudaStreamDestroy(st);
            if (d_buf) cudaFree(d_buf);
            if (h_buf) cudaFreeHost(h_buf);
            cudaGetLastError();
            return false;
        }
        memset(h_buf, 0x5A, kProbeBytes);
        // Warmup copy
        cudaMemcpyAsync(d_buf, h_buf, kProbeBytes, cudaMemcpyHostToDevice, st);
        cudaStreamSynchronize(st);

        double best_gbps = 0.0;
        for (int trial = 0; trial < 4; ++trial) {
            auto t0 = std::chrono::steady_clock::now();
            cudaMemcpyAsync(d_buf, h_buf, kProbeBytes, cudaMemcpyHostToDevice, st);
            cudaStreamSynchronize(st);
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (s > 1e-6) {
                double gbps = (double(kProbeBytes) / 1e9) / s;
                if (gbps > best_gbps) best_gbps = gbps;
            }
        }
        cudaStreamDestroy(st);
        cudaFree(d_buf);
        cudaFreeHost(h_buf);

        link_gbps = best_gbps;
        if (link_gbps < 6.0) return false; // Too slow (e.g. PCIe x1/x4) -> CPU only

        // Initial CPU throughput estimate refined live from real verify windows!
        cpu_gbps = std::max(8.0, std::min(120.0, init_cpu_gbps));
        recompute_frac();
        enabled = (pcie_frac >= 0.10);
        // ADAPT_FETCH=2 is especially valuable on <= 16 GiB discrete cards where VRAM cache < 50% of experts
        adapt_fetch2 = enabled && (total_vram_bytes <= (20ULL << 30));
        return enabled;
    }

    // Update EMA of live CPU cold-miss throughput (bytes read / wall seconds) and rebalance `pcie_frac`.
    // Must be fed PURE CPU execution time (never contaminated by overlapped PCIe staging!).
    void observe_cpu_window(uint64_t cpu_expert_bytes, double cpu_seconds) {
        if (!enabled || cpu_expert_bytes < (4u << 20) || cpu_seconds < 1e-4) return;
        double sample_gbps = (double(cpu_expert_bytes) / 1e9) / cpu_seconds;
        sample_gbps = std::max(14.0, std::min(120.0, sample_gbps));
        cpu_gbps = 0.75 * cpu_gbps + 0.25 * sample_gbps;
        recompute_frac();
    }

    // Physics-based layer-local PCIe-GPU cold-miss split selector:
    // Compares CPU-only wall time vs parallel (CPU + PCIe H2D + GPU 3-kernel + cross-stream sync)
    // using live measured `cpu_gbps` and startup-probed `link_gbps`.
    // Automatically outputs 0 on warm low-miss layers (e.g. 4-6 misses on 256E models where CPU finishes
    // faster than WDDM cross-stream sync) and splits ~40-55% on high-miss layers (e.g. 512E Flash Next)!
    int pick_gpu_count(int n_misses, int max_gpu_slots, int n_multi_tok_misses, int M,
                       size_t exp_bytes = (1536u << 10), bool zero_copy_dma = false) const {
        if (!enabled || n_misses <= 2 || max_gpu_slots <= 0 || M <= 1) return 0;
        const double exp_mb = double(exp_bytes) * 1e-6;
        const double cpu_us = (exp_mb / std::max(4.0, cpu_gbps)) * 1000.0;
        const double pcie_us = (exp_mb / std::max(4.0, link_gbps * (zero_copy_dma ? 0.90 : 0.85))) * 1000.0;
        // Single-doorbell batched zero-copy DMA (CUDA 13+) skips CPU memcpy & collapses WDDM interrupts.
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
        const double sync_overhead_us = zero_copy_dma ? 22.0 : 95.0;
#else
        const double sync_overhead_us = zero_copy_dma ? 45.0 : 95.0;
#endif
        const double min_gain_us = (n_multi_tok_misses >= 2) ? 20.0 : 35.0;
        const double t_cpu_all = double(n_misses) * cpu_us;

        double best_t = t_cpu_all;
        int best_k = 0;
        const int lim = std::min(max_gpu_slots, n_misses - 1);
        for (int k = 1; k <= lim; ++k) {
            const double t_gpu = sync_overhead_us + double(k) * pcie_us;
            const double t_cpu = double(n_misses - k) * cpu_us;
            const double t_par = std::max(t_gpu, t_cpu);
            if (t_par < best_t) {
                best_t = t_par;
                best_k = k;
            }
        }
        if (best_k > 0 && best_t < t_cpu_all - min_gain_us) return best_k;
        return 0;
    }

private:
    void recompute_frac() {
        // Optimal balanced split between parallel PCIe H2D+GPU and CPU:
        // Account for ~15% GPU kernel + sync overhead on top of raw PCIe transfer.
        double eff_link = link_gbps * 0.85;
        double raw = eff_link / std::max(1.0, eff_link + cpu_gbps);
        pcie_frac = std::max(0.0, std::min(0.58, raw));
    }
};

} // namespace wizza::runtime
