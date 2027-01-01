#pragma once
#include <cuda_runtime.h>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <stdexcept>
#include <utility>

namespace wizza::core {
// The verifier owns its CUDA submission thread. There is only one request
// slot. A launch result is consumed before the service loop reuses that slot.
// No worker lock is held while the driver may wait for a CPU expert.
class GraphSubmitter final {
    std::mutex mutex_;
    std::condition_variable wake_, complete_;
    std::thread thread_;
    std::atomic<bool> pending_{false};
    cudaGraphExec_t graph_ = nullptr;
    cudaStream_t stream_ = nullptr;
    cudaError_t result_ = cudaSuccess;
    int device_ = -1;
    bool stop_ = false;

    void work() noexcept {
        int current = -1;
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            wake_.wait(lock,[this] { return stop_ || pending_.load(std::memory_order_relaxed); });
            if (stop_) return;
            const auto device = device_;
            const auto graph = graph_;
            const auto stream = stream_;
            lock.unlock();
            auto status = current == device ? cudaSuccess : cudaSetDevice(device);
            if (status == cudaSuccess) {
                current = device;
                status = cudaGraphLaunch(graph,stream);
            }
            if (status != cudaSuccess) {
                (void)cudaGetLastError();
                current = -1;
            }
            lock.lock();
            result_ = status;
            pending_.store(false,std::memory_order_release);
            complete_.notify_one();
        }
    }
public:
    GraphSubmitter() = default;
    GraphSubmitter(const GraphSubmitter&) = delete;
    GraphSubmitter& operator=(const GraphSubmitter&) = delete;
    ~GraphSubmitter() {
        if (!thread_.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_one();
        thread_.join();
    }
    void submit(cudaGraphExec_t graph,cudaStream_t stream,int device) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (pending_.load(std::memory_order_relaxed))
                throw std::logic_error("overlapping Wizza verify submissions");
            if (!thread_.joinable()) thread_=std::thread(&GraphSubmitter::work,this);
            device_=device;
            stream_=stream;
            graph_=graph;
            pending_.store(true,std::memory_order_release);
        }
        wake_.notify_one();
    }
    bool pending() const noexcept { return pending_.load(std::memory_order_acquire); }
    cudaError_t status() const noexcept { return pending() ? cudaSuccess : result_; }
    cudaError_t finish() {
        if (pending()) {
            std::unique_lock<std::mutex> lock(mutex_);
            complete_.wait(lock,[this]{ return !pending(); });
        }
        return result_;
    }
};

// A service error may leave a graph blocked in a mapped wait. Release those
// waits before joining the outstanding submission, including on exceptions.
class HostGraphLaunch final {
    GraphSubmitter* owner_;
    cudaStream_t stream_;
    std::function<void()> release_;
    cudaError_t result_=cudaSuccess;
public:
    HostGraphLaunch(GraphSubmitter& submitter,cudaGraphExec_t exec,cudaStream_t stream,
                    int device,bool async,std::function<void()> release)
        : owner_(async ? &submitter : nullptr), stream_(stream), release_(std::move(release)) {
        if (owner_) owner_->submit(exec,stream,device);
        else result_=cudaGraphLaunch(exec,stream);
    }
    HostGraphLaunch(const HostGraphLaunch&)=delete;
    HostGraphLaunch& operator=(const HostGraphLaunch&)=delete;
    ~HostGraphLaunch() {
        if (owner_) {
            release_();
            finish();
        }
    }
    cudaError_t status() const noexcept { return owner_ ? owner_->status() : result_; }
    cudaError_t query() const {
        if (owner_ && owner_->pending()) return cudaErrorNotReady;
        const auto rc = status();
        return rc == cudaSuccess ? cudaStreamQuery(stream_) : rc;
    }
    cudaError_t finish() {
        if (owner_) {
            result_=owner_->finish();
            owner_=nullptr;
        }
        return result_;
    }
};
}
