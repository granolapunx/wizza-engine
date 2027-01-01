// Wizza Native Runtime — Core / GPU Scheduler, Session Lifecycle & Observer Telemetry
// Manages separate compute, DMA transfer, and draft CUDA streams, non-blocking
// inter-stream events, CUDA graph capture cache, session cancellation, and
// Observer telemetry counters.
// 100% Wizza-authored. Zero Strata, zero llama.cpp.
#pragma once

#include "../../include/wizza/runtime_abi.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <atomic>
#include <unordered_map>

namespace wizza {
namespace runtime {

struct StreamSet {
    int32_t      device_ordinal = -1;
    cudaStream_t compute = nullptr;
    cudaStream_t transfer = nullptr;
    cudaStream_t draft = nullptr;
    cudaEvent_t  xfer_ready = nullptr;
    cudaEvent_t  compute_done = nullptr;
    cudaEvent_t  draft_done = nullptr;

    wizza_status_t init(int32_t ord) {
        destroy();
        if (cudaSetDevice(ord) != cudaSuccess) {
            cudaGetLastError();
            return WIZZA_ERR_INVALID_ARG;
        }
        device_ordinal = ord;
        unsigned int flags = cudaStreamNonBlocking;
        if (cudaStreamCreateWithFlags(&compute, flags) != cudaSuccess ||
            cudaStreamCreateWithFlags(&transfer, flags) != cudaSuccess ||
            cudaStreamCreateWithFlags(&draft, flags) != cudaSuccess ||
            cudaEventCreateWithFlags(&xfer_ready, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&compute_done, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&draft_done, cudaEventDisableTiming) != cudaSuccess) {
            destroy();
            return WIZZA_ERR_INTERNAL;
        }
        return WIZZA_OK;
    }

    void wait_transfer_on_compute() const {
        if (xfer_ready && compute) cudaStreamWaitEvent(compute, xfer_ready, 0);
    }

    void sync_all() const {
        if (compute)  cudaStreamSynchronize(compute);
        if (transfer) cudaStreamSynchronize(transfer);
        if (draft)    cudaStreamSynchronize(draft);
    }

    void destroy() {
        if (device_ordinal >= 0) {
            cudaSetDevice(device_ordinal);
            sync_all();
        }
        if (xfer_ready)   cudaEventDestroy(xfer_ready);
        if (compute_done) cudaEventDestroy(compute_done);
        if (draft_done)   cudaEventDestroy(draft_done);
        if (compute)      cudaStreamDestroy(compute);
        if (transfer)     cudaStreamDestroy(transfer);
        if (draft)        cudaStreamDestroy(draft);
        compute = transfer = draft = nullptr;
        xfer_ready = compute_done = draft_done = nullptr;
        device_ordinal = -1;
    }
};

// Keyed CUDA Graph cache (invalidated cleanly on shape/plan change or teardown).
class GraphCache {
public:
    cudaGraphExec_t find(uint64_t key) const {
        auto it = execs_.find(key);
        return it != execs_.end() ? it->second : nullptr;
    }

    void put(uint64_t key, cudaGraphExec_t exec) {
        auto it = execs_.find(key);
        if (it != execs_.end() && it->second) {
            cudaGraphExecDestroy(it->second);
        }
        execs_[key] = exec;
    }

    void clear() {
        for (auto &kv : execs_) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        execs_.clear();
    }

    size_t size() const { return execs_.size(); }

    ~GraphCache() { clear(); }

private:
    std::unordered_map<uint64_t, cudaGraphExec_t> execs_;
};

// Thread-safe session cancellation & Observer telemetry accumulator.
struct SessionControl {
    std::atomic<bool> cancelled{false};
    uint64_t session_id = 0;
    uint32_t context_requested = 0;
    uint32_t context_allocated = 0;
    uint32_t context_used = 0;
    uint32_t prefix_reused_tokens = 0;
    uint32_t verify_rows_active = 1;
    uint32_t draft_window_active = 0;

    void reset_cancel() { cancelled.store(false, std::memory_order_release); }
    void request_cancel() { cancelled.store(true, std::memory_order_release); }
    bool is_cancelled() const { return cancelled.load(std::memory_order_acquire); }
};

struct ObserverCounters {
    uint64_t draft_accepted = 0;
    uint64_t draft_offered = 0;
    uint64_t expert_local_hits = 0;
    uint64_t expert_peer_hits = 0;
    uint64_t expert_misses = 0;
    uint64_t expert_cpu_offloads = 0;
    uint64_t peer_bytes_transferred = 0;
    uint64_t staged_host_bytes = 0;
    double   last_ttft_ms = 0.0;
    double   last_decode_tok_s = 0.0;

    void fill_abi(const SessionControl &sc, wizza_telemetry_t *out) const {
        if (!out) return;
        memset(out, 0, sizeof(*out));
        out->struct_size = sizeof(wizza_telemetry_t);
        out->abi_version = WIZZA_RUNTIME_ABI_VERSION;
        out->context_requested = sc.context_requested;
        out->context_allocated = sc.context_allocated;
        out->context_used = sc.context_used;
        out->prefix_reused_tokens = sc.prefix_reused_tokens;
        out->verify_rows_active = sc.verify_rows_active;
        out->draft_window_active = sc.draft_window_active;
        out->draft_accepted = draft_accepted;
        out->draft_offered = draft_offered;
        out->expert_local_hits = expert_local_hits;
        out->expert_peer_hits = expert_peer_hits;
        out->expert_misses = expert_misses;
        out->expert_cpu_offloads = expert_cpu_offloads;
        out->peer_bytes_transferred = peer_bytes_transferred;
        out->staged_host_bytes = staged_host_bytes;
        out->ttft_ms = last_ttft_ms;
        out->decode_tok_s = last_decode_tok_s;
    }
};

} // namespace runtime
} // namespace wizza
