// Wizza Native Runtime — Real Hopper/Blackwell (SM 90+) Programmatic Dependent Launch (PDL)
// Uses cudaLaunchKernelEx + cudaLaunchAttributeProgrammaticStreamSerialization on CUDA 12.3+
// when the device is SM 90+ and the kernel binary actually contains SM 90+ machine code.
// Provides WIZZA_PDL_RESTRICT so the compiler cannot hoist activation reads ahead of pdl_wait().
// Zero-overhead ordinary kernel launch fallback on Turing/Ampere/Ada (SM 75..89).
// 100% Wizza-authored. Zero Strata, zero llama.cpp.
#pragma once

#include <cuda_runtime.h>

#include <mutex>
#include <unordered_map>
#include <utility>

namespace wizza::runtime {

// Never place WIZZA_PDL_RESTRICT on a __global__ signature (host stub parity).
// Use on local activation/output pointer aliases inside kernels that call pdl_wait().
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
#define WIZZA_PDL_RESTRICT __restrict__
#else
#define WIZZA_PDL_RESTRICT
#endif

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

inline bool &pdl_scope_enabled() {
    static thread_local bool on = false;
    return on;
}

struct PdlScopeGuard {
    bool prev;
    explicit PdlScopeGuard(bool enable) : prev(pdl_scope_enabled()) {
        pdl_scope_enabled() = enable;
    }
    ~PdlScopeGuard() { pdl_scope_enabled() = prev; }
    PdlScopeGuard(const PdlScopeGuard &) = delete;
    PdlScopeGuard &operator=(const PdlScopeGuard &) = delete;
};

inline bool pdl_device_supported(int dev_ord = -1) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12030)
    if (dev_ord < 0) {
        if (cudaGetDevice(&dev_ord) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    }
    if (dev_ord < 0 || dev_ord >= 64) return false;
    static int cache[64] = {}; // 0=unknown, 1=no, 2=yes
    if (cache[dev_ord] != 0) return cache[dev_ord] == 2;
    int major = 0;
    const bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev_ord) == cudaSuccess) &&
                    (major >= 9);
    if (!ok) (void)cudaGetLastError();
    cache[dev_ord] = ok ? 2 : 1;
    return ok;
#else
    (void)dev_ord;
    return false;
#endif
}

inline bool pdl_kernel_ready(const void *kernel_fn) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12030)
    if (!kernel_fn || !pdl_device_supported()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    struct Key {
        const void *fn;
        int dev;
        bool operator==(const Key &o) const { return fn == o.fn && dev == o.dev; }
    };
    struct Hash {
        size_t operator()(const Key &k) const {
            return (reinterpret_cast<size_t>(k.fn) * 11400714819323198485ull) ^ size_t(k.dev);
        }
    };
    static std::mutex mu;
    static std::unordered_map<Key, bool, Hash> cache;
    const Key key{kernel_fn, dev};
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
    }
    cudaFuncAttributes attr{};
    bool ok = false;
    if (cudaFuncGetAttributes(&attr, kernel_fn) == cudaSuccess) {
        // Require binaryVersion >= 90 (or PTX >= 90) so griddepcontrol.wait is real.
        ok = (attr.binaryVersion >= 90) || (attr.ptxVersion >= 90);
    } else {
        (void)cudaGetLastError();
    }
    std::lock_guard<std::mutex> lk(mu);
    cache.emplace(key, ok);
    return ok;
#else
    (void)kernel_fn;
    return false;
#endif
}

// Launch `kernel` with CUDA 12.3+ Programmatic Stream Serialization on SM 90+
// when `pdl_scope_enabled()` is active and the kernel carries SM 90+ code.
// Otherwise issues an ordinary <<<...>>> launch with zero overhead.
template <typename... KArgs, typename... Args>
inline void launch_pdl(
    void (*kernel)(KArgs...),
    dim3 grid,
    dim3 block,
    size_t smem,
    cudaStream_t stream,
    Args &&...args) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12030)
    if (pdl_scope_enabled() && pdl_kernel_ready(reinterpret_cast<const void *>(kernel))) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1]{};
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        (void)cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
        return;
    }
#endif
    kernel<<<grid, block, smem, stream>>>(std::forward<Args>(args)...);
}

} // namespace wizza::runtime
