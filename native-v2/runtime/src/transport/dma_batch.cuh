// Wizza Native Runtime — Batched Host-to-Device DMA Submission
// Clean-room Wizza implementation (Windows x64 & Linux x86-64/ARM64).
// On CUDA 13.0+, submits 2..128 independent pinned H2D copies in one cudaMemcpyBatchAsync
// call (collapsing WDDM completion interrupts from N -> 1), caching Windows device aliases
// via cudaHostGetDevicePointer. Falls back cleanly to cudaMemcpyAsync loop on CUDA 12.x,
// single copies, >128 blobs, or if the driver declines the batch.
// 100% Wizza-authored. Zero Strata, zero llama.cpp.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <unordered_map>

namespace wizza::transport {

namespace detail {

struct ArenaAlias {
    const uint8_t *base = nullptr;
    size_t size = 0;
    const uint8_t *dev_alias = nullptr;
};

inline std::mutex &alias_mutex() {
    static std::mutex mu;
    return mu;
}

inline ArenaAlias *arena_aliases() {
    static ArenaAlias slots[8];
    return slots;
}

inline bool register_arena_alias(const void *base, size_t size) {
    if (!base || !size) return false;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
    void *alias = nullptr;
    if (cudaHostGetDevicePointer(&alias, const_cast<void *>(base), 0) != cudaSuccess || !alias) {
        (void)cudaGetLastError();
        return false;
    }
    std::lock_guard<std::mutex> lk(alias_mutex());
    ArenaAlias *slots = arena_aliases();
    for (int i = 0; i < 8; ++i) {
        if (slots[i].base == static_cast<const uint8_t *>(base)) {
            slots[i].size = size;
            slots[i].dev_alias = static_cast<const uint8_t *>(alias);
            return true;
        }
    }
    for (int i = 0; i < 8; ++i) {
        if (!slots[i].base) {
            slots[i].base = static_cast<const uint8_t *>(base);
            slots[i].size = size;
            slots[i].dev_alias = static_cast<const uint8_t *>(alias);
            return true;
        }
    }
    return false;
#else
    (void)base; (void)size;
    return false;
#endif
}

inline void unregister_arena_alias(const void *base) {
    if (!base) return;
    std::lock_guard<std::mutex> lk(alias_mutex());
    ArenaAlias *slots = arena_aliases();
    for (int i = 0; i < 8; ++i) {
        if (slots[i].base == static_cast<const uint8_t *>(base)) slots[i] = {};
    }
}

inline cudaError_t cached_host_alias(const void *ptr, const void **out_alias) {
    // O(1) fast path for registered contiguous expert arenas:
    // avoids 60,000+ cudaHostGetDevicePointer driver calls and global map inserts!
    const uint8_t *p = static_cast<const uint8_t *>(ptr);
    {
        std::lock_guard<std::mutex> lk(alias_mutex());
        const ArenaAlias *slots = arena_aliases();
        for (int i = 0; i < 8; ++i) {
            if (slots[i].base && p >= slots[i].base && size_t(p - slots[i].base) < slots[i].size) {
                *out_alias = slots[i].dev_alias + (p - slots[i].base);
                return cudaSuccess;
            }
        }
    }
    static std::unordered_map<const void *, const void *> cache;
    {
        std::lock_guard<std::mutex> lk(alias_mutex());
        auto it = cache.find(ptr);
        if (it != cache.end()) {
            *out_alias = it->second;
            return cudaSuccess;
        }
    }
    void *alias = nullptr;
    const cudaError_t err = cudaHostGetDevicePointer(&alias, const_cast<void *>(ptr), 0);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return err;
    }
    std::lock_guard<std::mutex> lk(alias_mutex());
    cache.emplace(ptr, alias);
    *out_alias = alias;
    return cudaSuccess;
}

} // namespace detail

inline bool register_arena_alias(const void *base, size_t size) {
    return detail::register_arena_alias(base, size);
}

inline void unregister_arena_alias(const void *base) {
    detail::unregister_arena_alias(base);
}

// Submit `n` independent pinned H2D copies (`dst[i] <- src[i]`, `bytes[i]`).
// Ordering relative to prior/subsequent stream ops matches sequential cudaMemcpyAsync.
inline cudaError_t copy_blobs_batched(
    void *const *dst,
    const void *const *src,
    const size_t *bytes,
    size_t n,
    cudaStream_t stream,
    bool prefer_overlap = true) {
    if (n == 0) return cudaSuccess;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
    constexpr size_t kMaxBatch = 128;
    if (n >= 2 && n <= kMaxBatch) {
        const void *srcs[kMaxBatch] = {};
        void *dsts[kMaxBatch] = {};
        size_t sizes[kMaxBatch] = {};
        bool aliased = true;
        for (size_t i = 0; i < n; ++i) {
            if (!bytes[i]) {
                dsts[i] = dst[i];
                srcs[i] = src[i];
                sizes[i] = 0;
                continue;
            }
            if (detail::cached_host_alias(src[i], &srcs[i]) != cudaSuccess) {
                aliased = false;
                break;
            }
            dsts[i] = dst[i];
            sizes[i] = bytes[i];
        }
        if (aliased) {
            cudaMemcpyAttributes attr{};
            attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
#if CUDART_VERSION >= 13040
            if (prefer_overlap) attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
#else
            (void)prefer_overlap;
#endif
            size_t fail_idx = 0;
            const cudaError_t err = cudaMemcpyBatchAsync(
                dsts, srcs, sizes, n, &attr, &fail_idx, 1, stream);
            if (err == cudaSuccess) return cudaSuccess;
            (void)cudaGetLastError();
        }
    }
#else
    (void)prefer_overlap;
#endif
    for (size_t i = 0; i < n; ++i) {
        if (!bytes[i]) continue;
        const cudaError_t err = cudaMemcpyAsync(
            dst[i], src[i], bytes[i], cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

inline cudaError_t copy_uniform_blobs_batched(
    uint8_t *dst_base,
    const uint8_t *const *src_ptrs,
    size_t count,
    size_t blob_bytes,
    cudaStream_t stream,
    bool prefer_overlap = true) {
    if (count == 0 || blob_bytes == 0) return cudaSuccess;
    constexpr size_t kMaxBatch = 128;
    if (count == 1 || count > kMaxBatch) {
        for (size_t i = 0; i < count; ++i) {
            const cudaError_t err = cudaMemcpyAsync(
                dst_base + i * blob_bytes, src_ptrs[i], blob_bytes,
                cudaMemcpyHostToDevice, stream);
            if (err != cudaSuccess) return err;
        }
        return cudaSuccess;
    }
    void *dsts[kMaxBatch] = {};
    const void *srcs[kMaxBatch] = {};
    size_t sizes[kMaxBatch] = {};
    for (size_t i = 0; i < count; ++i) {
        dsts[i] = dst_base + i * blob_bytes;
        srcs[i] = src_ptrs[i];
        sizes[i] = blob_bytes;
    }
    return copy_blobs_batched(dsts, srcs, sizes, count, stream, prefer_overlap);
}

} // namespace wizza::transport
