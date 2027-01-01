// Wizza Native Runtime — Asynchronous Helper-Thread CUDA Graph Launcher
// Prevents instrumented cudaGraphLaunch calls from blocking the host thread that
// services CPU expert doorbells / mapped waits. Includes RAII cancellation hook so
// early errors release device waits before joining the launcher thread.
// 100% Wizza-authored. Zero Strata, zero llama.cpp.
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <functional>
#include <thread>
#include <utility>

namespace wizza::runtime {

class HostGraphLaunch {
public:
    HostGraphLaunch(
        cudaGraphExec_t graph,
        cudaStream_t stream,
        int device_ordinal,
        bool threaded,
        std::function<void()> release_waits = {})
        : stream_(stream), release_waits_(std::move(release_waits)) {
        if (threaded) {
            pending_.store(true, std::memory_order_relaxed);
            worker_ = std::thread([this, graph, device_ordinal]() {
                cudaError_t err = cudaSetDevice(device_ordinal);
                if (err == cudaSuccess) err = cudaGraphLaunch(graph, stream_);
                error_.store(err, std::memory_order_relaxed);
                pending_.store(false, std::memory_order_release);
            });
        } else {
            error_.store(cudaGraphLaunch(graph, stream_), std::memory_order_relaxed);
            finished_ = true;
        }
    }

    HostGraphLaunch(const HostGraphLaunch &) = delete;
    HostGraphLaunch &operator=(const HostGraphLaunch &) = delete;

    ~HostGraphLaunch() {
        if (worker_.joinable() && !finished_ && release_waits_) {
            release_waits_();
        }
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    bool pending() const { return pending_.load(std::memory_order_acquire); }

    cudaError_t status() const {
        return pending() ? cudaSuccess : error_.load(std::memory_order_relaxed);
    }

    cudaError_t query() const {
        if (pending()) return cudaErrorNotReady;
        const cudaError_t err = error_.load(std::memory_order_relaxed);
        if (err != cudaSuccess) return err;
        return cudaStreamQuery(stream_);
    }

    cudaError_t finish() {
        if (worker_.joinable()) {
            worker_.join();
        }
        finished_ = true;
        return error_.load(std::memory_order_relaxed);
    }

private:
    cudaStream_t stream_ = nullptr;
    std::function<void()> release_waits_;
    std::atomic<bool> pending_{false};
    std::atomic<cudaError_t> error_{cudaSuccess};
    std::thread worker_;
    bool finished_ = false;
};

} // namespace wizza::runtime
