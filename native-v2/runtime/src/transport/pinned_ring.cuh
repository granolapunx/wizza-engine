// Wizza Native Runtime — Event-Guarded Pinned Bounce Ring
// Clean-room Wizza implementation (Windows x64 & Linux x86-64/ARM64).
// Stages pageable host -> device uploads through reusable pinned slots guarded by
// per-slot cudaEvent_t so callers may overwrite source memory immediately upon return
// and avoid mid-inference cudaHostAlloc driver locks.
// 100% Wizza-authored. Zero Strata, zero llama.cpp.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace wizza::transport {

template <int Slots = 4>
class PinnedRing {
public:
    static_assert(Slots >= 2 && Slots <= 16, "PinnedRing Slots must be in [2, 16]");
    static constexpr int kSlots = Slots;

    PinnedRing() = default;
    PinnedRing(const PinnedRing &) = delete;
    PinnedRing &operator=(const PinnedRing &) = delete;
    ~PinnedRing() { release(); }

    bool reserve(size_t slot_bytes) {
        if (slot_bytes == 0) return true;
        int cur = -1;
        if (cudaGetDevice(&cur) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (dev_ < 0) dev_ = cur;
        if (cur != dev_) return false;
        const size_t want = slot_bytes < kMinSlotBytes ? kMinSlotBytes : slot_bytes;
        for (int i = 0; i < kSlots; ++i) {
            Slot &s = slots_[i];
            if (s.pending && s.ev) {
                s.pending = false;
                if (cudaEventSynchronize(s.ev) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return false;
                }
            }
            if (s.cap < want) {
                if (s.ptr) {
                    (void)cudaFreeHost(s.ptr);
                    s.ptr = nullptr;
                    s.cap = 0;
                }
                if (cudaHostAlloc(&s.ptr, want, cudaHostAllocPortable) != cudaSuccess) {
                    (void)cudaGetLastError();
                    s.ptr = nullptr;
                    return false;
                }
                s.cap = want;
            }
            if (!s.ev && cudaEventCreateWithFlags(&s.ev, cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaGetLastError();
                s.ev = nullptr;
                return false;
            }
        }
        return true;
    }

    void *acquire(size_t bytes) {
        if (bytes == 0) return nullptr;
        int cur = -1;
        if (cudaGetDevice(&cur) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        if (dev_ < 0) dev_ = cur;
        if (cur != dev_) return nullptr;
        Slot &s = slots_[next_];
        next_ = (next_ + 1) % kSlots;
        if (s.pending && s.ev) {
            s.pending = false;
            if (cudaEventSynchronize(s.ev) != cudaSuccess) {
                (void)cudaGetLastError();
                return nullptr;
            }
        }
        if (s.cap < bytes) {
            const size_t want = bytes < kMinSlotBytes ? kMinSlotBytes : bytes;
            if (s.ptr) {
                (void)cudaFreeHost(s.ptr);
                s.ptr = nullptr;
                s.cap = 0;
            }
            if (cudaHostAlloc(&s.ptr, want, cudaHostAllocPortable) != cudaSuccess) {
                (void)cudaGetLastError();
                s.ptr = nullptr;
                return nullptr;
            }
            s.cap = want;
        }
        if (!s.ev && cudaEventCreateWithFlags(&s.ev, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            s.ev = nullptr;
            return nullptr;
        }
        acquired_ = &s;
        return s.ptr;
    }

    cudaError_t submit(void *dst_dev, const void *stage_ptr, size_t bytes, cudaStream_t stream) {
        Slot *s = acquired_;
        acquired_ = nullptr;
        const cudaError_t e = cudaMemcpyAsync(dst_dev, stage_ptr, bytes, cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) return e;
        if (s && s->ev && cudaEventRecord(s->ev, stream) == cudaSuccess) {
            s->pending = true;
            return cudaSuccess;
        }
        (void)cudaGetLastError();
        return cudaStreamSynchronize(stream);
    }

    cudaError_t h2d(void *dst_dev, const void *src_host, size_t bytes, cudaStream_t stream) {
        if (bytes == 0) return cudaSuccess;
        void *stage = acquire(bytes);
        if (!stage) {
            const cudaError_t e = cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, stream);
            return e == cudaSuccess ? cudaStreamSynchronize(stream) : e;
        }
        std::memcpy(stage, src_host, bytes);
        return submit(dst_dev, stage, bytes, stream);
    }

    cudaError_t d2h_sync(void *dst_host, const void *src_dev, size_t bytes, cudaStream_t stream) {
        if (bytes == 0) return cudaSuccess;
        void *stage = acquire(bytes);
        acquired_ = nullptr;
        const cudaError_t e = cudaMemcpyAsync(stage ? stage : dst_host, src_dev, bytes,
                                              cudaMemcpyDeviceToHost, stream);
        const cudaError_t se = (e == cudaSuccess) ? cudaStreamSynchronize(stream) : e;
        if (se == cudaSuccess && stage) std::memcpy(dst_host, stage, bytes);
        return se;
    }

    void release() {
        for (int i = 0; i < kSlots; ++i) {
            Slot &s = slots_[i];
            if (s.pending && s.ev) (void)cudaEventSynchronize(s.ev);
            if (s.ev) (void)cudaEventDestroy(s.ev);
            if (s.ptr) (void)cudaFreeHost(s.ptr);
            s = Slot{};
        }
        (void)cudaGetLastError();
        acquired_ = nullptr;
        next_ = 0;
        dev_ = -1;
    }

private:
    static constexpr size_t kMinSlotBytes = 64u << 10;
    struct Slot {
        void *ptr = nullptr;
        size_t cap = 0;
        cudaEvent_t ev = nullptr;
        bool pending = false;
    };
    Slot slots_[kSlots]{};
    Slot *acquired_ = nullptr;
    int next_ = 0;
    int dev_ = -1;
};

} // namespace wizza::transport
