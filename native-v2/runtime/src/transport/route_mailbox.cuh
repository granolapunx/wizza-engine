#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cuda_runtime.h>
#include <mutex>
#include <new>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace wizza::runtime {
// One producer and one consumer. Transfer-stream order protects the route packet.
// Separate cache lines avoid false sharing across the PCIe aperture. No device
// atomic RMW on host memory.
//
// Two modes:
//   1. Zero-spin write-only host signal (`signal_ready` / `wait_ready`):
//      GPU writes a monotonically increasing sequence to pinned mapped host memory
//      and exits immediately (~0.5 us, ZERO GPU spinning, safe on Windows WDDM!).
//      Eliminates 40-48x kernel-mode WDDM `cudaEventSynchronize` calls per verify!
//   2. Trunk mailbox (`submit` / `serve`): opt-in `WIZZA_Q4_MAILBOX=1` full-graph mode.
struct alignas(128) Exchange {
    alignas(64) unsigned ready;
    alignas(64) unsigned done;
    alignas(64) unsigned failed;
};

__global__ void route_signal(volatile Exchange *x, unsigned tag) {
    __threadfence_system();
    x->ready = tag;
    __threadfence_system();
}

__global__ void route_barrier(volatile Exchange *x, unsigned tag, unsigned long long clocks) {
    if (x->failed) return;
    __threadfence_system();
    x->ready = tag;
    __threadfence_system();
    auto t = clock64();
    while (x->done != tag) {
        if (clock64() - t > clocks) { x->failed = 1; __threadfence_system(); return; }
#if __CUDA_ARCH__ >= 700
        __nanosleep(200);
#endif
    }
}

struct RouteMailbox {
    Exchange *host = nullptr, *device = nullptr;
    unsigned long long clocks = 0;
    unsigned seq = 0;

    bool init(int ord) {
#if defined(__x86_64__) || defined(_M_X64)
        int maps = 0, khz = 0;
        if (cudaDeviceGetAttribute(&maps, cudaDevAttrCanMapHostMemory, ord) != cudaSuccess || !maps ||
            cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, ord) != cudaSuccess || khz <= 0) return false;
        clocks = static_cast<unsigned long long>(khz) * 2000ULL;
        if (cudaHostAlloc(&host, sizeof(Exchange), cudaHostAllocMapped) != cudaSuccess) {
            cudaGetLastError(); return false;
        }
        new(host) Exchange{};
        if (cudaHostGetDevicePointer(&device, host, 0) != cudaSuccess) {
            cudaGetLastError(); destroy(); return false;
        }
        seq = 0;
        return true;
#else
        return false;
#endif
    }

    void start() {
        *host = {};
        seq = 0;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }

    // Write-only zero-spin signal on `stream`: returns the sequence tag to wait for.
    unsigned signal_ready(cudaStream_t stream) {
        unsigned tag = ++seq;
        if (tag == 0) {
            // Wrap guard (only after 4 billion layers!)
            cudaStreamSynchronize(stream);
            start();
            tag = ++seq;
        }
        route_signal<<<1, 1, 0, stream>>>(device, tag);
        return tag;
    }

    // User-space spin-wait for `signal_ready(stream)` with periodic CUDA error/timeout check.
    bool wait_ready(cudaStream_t stream, unsigned tag) const {
        const volatile Exchange *x = host;
        unsigned spins = 0;
        auto t0 = std::chrono::steady_clock::time_point{};
        while (x->ready < tag) {
            if (!(++spins & 16383u)) {
                auto st = cudaStreamQuery(stream);
                if (st != cudaErrorNotReady && x->ready < tag) {
                    return st == cudaSuccess && x->ready >= tag;
                }
                if (t0 == std::chrono::steady_clock::time_point{}) {
                    t0 = std::chrono::steady_clock::now();
                } else if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) {
                    return false;
                }
            }
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        return true;
    }

    void submit(cudaStream_t stream, unsigned tag) { route_barrier<<<1, 1, 0, stream>>>(device, tag, clocks); }

    template<class F, class PendingFn>
    bool serve(cudaStream_t st, int n, F handle, PendingFn launch_pending) {
        volatile Exchange *x = host;
        auto t = std::chrono::steady_clock::now();
        unsigned spins = 0;
        for (unsigned i = 1; i <= unsigned(n); ++i) {
            while (x->ready != i) {
                if (x->failed) return false;
                if ((++spins & 8191u) == 0u) {
                    if (!launch_pending()) {
                        auto status = cudaStreamQuery(st);
                        if (status != cudaErrorNotReady && x->ready != i) return false;
                    }
                    if (std::chrono::steady_clock::now() - t > std::chrono::seconds(5)) return false;
                }
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            handle(i - 1);
            std::atomic_thread_fence(std::memory_order_release);
            x->done = i;
        }
        return !x->failed;
    }

    template<class F> bool serve(cudaStream_t st, int n, F handle) {
        return serve(st, n, handle, []() { return false; });
    }

    void abort() {
        if (host) {
            host->failed = 1u;
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
    }

    void destroy() { if (host) cudaFreeHost(host); host = device = nullptr; seq = 0; }
};

// Persistent Async Graph Launcher (Wizza Core v4):
// Launches a whole-model Trunk CUDA Graph (containing `route_barrier` doorbells) from a
// persistent helper thread and immediately issues `cudaStreamQuery` to flush WDDM batching,
// while the main physical-core-pinned host thread enters `RouteMailbox::serve()` with zero
// per-step thread creation and an explicit generation handshake.
class AsyncGraphLauncher {
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    int dev_ord = 0;
    std::atomic<bool> stop_flag{false};
    std::atomic<bool> sleeping{false};
    alignas(64) std::atomic<uint64_t> req_gen{0};
    alignas(64) std::atomic<uint64_t> done_gen{0};
    cudaGraphExec_t cur_exec = nullptr;
    cudaStream_t cur_stream = nullptr;
    cudaError_t cur_err = cudaSuccess;
    uint64_t last_req = 0;

    void loop() {
        cudaSetDevice(dev_ord);
        uint64_t seen = 0;
        while (!stop_flag.load(std::memory_order_acquire)) {
            uint64_t g = req_gen.load(std::memory_order_acquire);
            if (g == seen) {
                int spins = 0;
                while ((g = req_gen.load(std::memory_order_acquire)) == seen) {
                    if (stop_flag.load(std::memory_order_acquire)) return;
                    if (++spins < 120000) {
#if defined(__x86_64__) || defined(_M_X64)
                        _mm_pause();
#else
                        std::this_thread::yield();
#endif
                    } else {
                        std::unique_lock<std::mutex> lk(mu);
                        sleeping.store(true, std::memory_order_seq_cst);
                        // Only a published generation owns cur_exec. A timeout
                        // must never replay a stale graph on an idle model.
                        cv.wait(lk, [&]() {
                            return stop_flag.load(std::memory_order_seq_cst) ||
                                   req_gen.load(std::memory_order_seq_cst) != seen;
                        });
                        sleeping.store(false, std::memory_order_seq_cst);
                        if (stop_flag.load(std::memory_order_acquire)) return;
                        g = req_gen.load(std::memory_order_acquire);
                        break;
                    }
                }
            }
            seen = g;
            cudaError_t rc = cudaGraphLaunch(cur_exec, cur_stream);
            if (rc == cudaSuccess) {
                cudaError_t q = cudaStreamQuery(cur_stream);
                if (q != cudaSuccess && q != cudaErrorNotReady) rc = q;
            }
            cur_err = rc;
            done_gen.store(seen, std::memory_order_release);
        }
    }

public:
    bool init(int device_ord) {
        destroy();
        dev_ord = device_ord;
        stop_flag.store(false, std::memory_order_relaxed);
        req_gen.store(0, std::memory_order_relaxed);
        done_gen.store(0, std::memory_order_relaxed);
        last_req = 0;
        th = std::thread([this]() { loop(); });
        return true;
    }

    bool active() const { return th.joinable(); }
    bool pending() const { return done_gen.load(std::memory_order_acquire) < last_req; }

    void launch(cudaGraphExec_t exec, cudaStream_t stream) {
        cur_exec = exec;
        cur_stream = stream;
        cur_err = cudaSuccess;
        last_req = req_gen.load(std::memory_order_relaxed) + 1;
        req_gen.store(last_req, std::memory_order_seq_cst);
        if (sleeping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(mu);
            cv.notify_one();
        }
    }

    cudaError_t wait() {
        while (done_gen.load(std::memory_order_acquire) < last_req) {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        }
        return cur_err;
    }

    void destroy() {
        if (th.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop_flag.store(true, std::memory_order_release);
            }
            cv.notify_all();
            th.join();
        }
    }

    ~AsyncGraphLauncher() { destroy(); }
};
} // namespace wizza::runtime
