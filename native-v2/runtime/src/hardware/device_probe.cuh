// Wizza Native Runtime — Core / Hardware Discovery & Directed P2P Probe
// 100% Wizza-authored CUDA module (Windows x64 & Linux x86-64). Zero Strata, zero llama.cpp.
#pragma once

#include "../../include/wizza/runtime_abi.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <algorithm>
#include <chrono>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace wizza {
namespace hw {

static inline void format_uuid(const cudaUUID_t &u, char out[64]) {
    const uint8_t *b = reinterpret_cast<const uint8_t *>(u.bytes);
    snprintf(
        out, 64,
        "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
}

// Dynamic NVML physical VRAM query (zero static link dependency: KERNEL32-only on Windows!).
// On Windows WDDM, `cudaMemGetInfo` can over-report free VRAM by >1 GiB when Chrome/Electron/DWM
// hold graphics surfaces. Combining `min(cudaMemGetInfo, nvmlDeviceGetMemoryInfo)` prevents
// WDDM from silently paging weights/KV/DFlash2 to system RAM over PCIe!
struct NvmlMemInfo {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

static inline bool query_nvml_free_by_pci(const char *pci_bus_id, size_t *out_free, size_t *out_total) {
    using fn_init = int (*)(void);
    using fn_by_pci = int (*)(const char *, void **);
    using fn_mem = int (*)(void *, NvmlMemInfo *);
    struct NvmlState {
        bool tried = false;
        bool ok = false;
        fn_by_pci by_pci = nullptr;
        fn_mem get_mem = nullptr;
    };
    static NvmlState st{};
    if (!st.tried) {
        st.tried = true;
#ifdef _WIN32
        HMODULE h = LoadLibraryA("nvml.dll");
        if (!h) h = LoadLibraryA("C:\\Windows\\System32\\nvml.dll");
        if (h) {
            auto p_init = reinterpret_cast<fn_init>(GetProcAddress(h, "nvmlInit_v2"));
            st.by_pci   = reinterpret_cast<fn_by_pci>(GetProcAddress(h, "nvmlDeviceGetHandleByPciBusId_v2"));
            st.get_mem  = reinterpret_cast<fn_mem>(GetProcAddress(h, "nvmlDeviceGetMemoryInfo"));
            if (p_init && st.by_pci && st.get_mem && p_init() == 0) st.ok = true;
        }
#else
        void *h = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) h = dlopen("libnvidia-ml.so", RTLD_LAZY | RTLD_LOCAL);
        if (h) {
            auto p_init = reinterpret_cast<fn_init>(dlsym(h, "nvmlInit_v2"));
            st.by_pci   = reinterpret_cast<fn_by_pci>(dlsym(h, "nvmlDeviceGetHandleByPciBusId_v2"));
            st.get_mem  = reinterpret_cast<fn_mem>(dlsym(h, "nvmlDeviceGetMemoryInfo"));
            if (p_init && st.by_pci && st.get_mem && p_init() == 0) st.ok = true;
        }
#endif
    }
    if (!st.ok || !pci_bus_id || !pci_bus_id[0]) return false;
    void *dev = nullptr;
    if (st.by_pci(pci_bus_id, &dev) != 0 || !dev) return false;
    NvmlMemInfo mem{};
    if (st.get_mem(dev, &mem) != 0 || mem.total == 0 || mem.free > mem.total) return false;
    if (out_free)  *out_free  = static_cast<size_t>(mem.free);
    if (out_total) *out_total = static_cast<size_t>(mem.total);
    return true;
}

static inline bool query_physical_free_vram(int cuda_ord, size_t *out_free, size_t *out_total) {
    size_t cu_free = 0, cu_total = 0;
    if (cudaMemGetInfo(&cu_free, &cu_total) != cudaSuccess) {
        cudaGetLastError();
        cu_free = 0;
        cu_total = 0;
    }
    cudaDeviceProp prop{};
    char pci[32] = {};
    size_t nv_free = 0, nv_total = 0;
    bool nv_ok = false;
    if (cudaGetDeviceProperties(&prop, cuda_ord) == cudaSuccess) {
        snprintf(pci, sizeof(pci), "%08x:%02x:%02x.0", prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
        nv_ok = query_nvml_free_by_pci(pci, &nv_free, &nv_total);
    } else {
        cudaGetLastError();
    }
    if (nv_ok) {
        if (out_free)  *out_free  = (cu_free > 0) ? std::min(cu_free, nv_free) : nv_free;
        if (out_total) *out_total = (cu_total > 0) ? cu_total : nv_total;
        return true;
    }
    if (out_free)  *out_free  = cu_free;
    if (out_total) *out_total = cu_total;
    return false;
}

static inline wizza_status_t enumerate_visible_devices(
    wizza_device_info_t *out_devs,
    uint32_t max_devs,
    uint32_t *out_count) {
    if (!out_count) return WIZZA_ERR_INVALID_ARG;
    *out_count = 0;

    int n = 0;
    cudaError_t err = cudaGetDeviceCount(&n);
    if (err != cudaSuccess || n <= 0) {
        cudaGetLastError();
        return WIZZA_OK;
    }

    uint32_t limit = static_cast<uint32_t>(n);
    if (out_devs && limit > max_devs) limit = max_devs;

    int prev_dev = -1;
    cudaGetDevice(&prev_dev);

    for (uint32_t i = 0; i < limit; ++i) {
        if (!out_devs) continue;
        wizza_device_info_t &info = out_devs[i];
        memset(&info, 0, sizeof(info));
        info.struct_size = sizeof(wizza_device_info_t);
        info.cuda_ordinal = static_cast<int32_t>(i);
        info.nvml_index = -1;
        info.numa_node = -1;
        info.display_attached = -1;

        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, static_cast<int>(i)) != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        info.sm_version = prop.major * 10 + prop.minor;
        info.vram_total_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
        format_uuid(prop.uuid, info.uuid);
        snprintf(
            info.pci_bus_id, sizeof(info.pci_bus_id),
            "%04x:%02x:%02x.0",
            prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
        snprintf(info.name, sizeof(info.name), "%s", prop.name);
        info.pcie_gen = -1;
        info.pcie_width = -1;

        if (cudaSetDevice(static_cast<int>(i)) == cudaSuccess) {
            size_t free_b = 0, total_b = 0;
            query_physical_free_vram(static_cast<int>(i), &free_b, &total_b);
            if (total_b > 0) {
                info.vram_free_bytes = static_cast<uint64_t>(free_b);
                info.vram_total_bytes = static_cast<uint64_t>(total_b);
            }
        }
        cudaGetLastError();
    }

    if (prev_dev >= 0) cudaSetDevice(prev_dev);
    *out_count = limit;
    return WIZZA_OK;
}

static inline uint32_t pattern_word(uint32_t idx, uint32_t seed) {
    uint32_t x = idx ^ (seed * 0x9e3779b9u);
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

// Directed P2P probe: verifies CUDA peer capability AND performs an actual
// checksum-verified payload transfer (4 KiB latency + 16 MiB bandwidth).
// Never assumes NVLink from bandwidth or GPU name alone.
static inline wizza_status_t probe_directed_peer(
    int32_t src_ord,
    int32_t dst_ord,
    wizza_peer_link_t *out_link) {
    if (!out_link) return WIZZA_ERR_INVALID_ARG;
    memset(out_link, 0, sizeof(*out_link));
    out_link->struct_size = sizeof(wizza_peer_link_t);
    out_link->src_ordinal = src_ord;
    out_link->dst_ordinal = dst_ord;
    out_link->can_access_peer = -1;
    out_link->nvlink_confirmed = -1;
    out_link->copy_verified = 0;
    out_link->transport_kind = WIZZA_TRANSPORT_UNKNOWN;
    out_link->bw_gib_s_16m = -1.0;
    out_link->latency_us_4k = -1.0;

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || src_ord < 0 || dst_ord < 0 ||
        src_ord >= count || dst_ord >= count) {
        cudaGetLastError();
        return WIZZA_ERR_INVALID_ARG;
    }

    if (src_ord == dst_ord) {
        out_link->can_access_peer = 1;
        out_link->nvlink_confirmed = 0;
        out_link->copy_verified = 1;
        out_link->transport_kind = WIZZA_TRANSPORT_LOCAL;
        int prev_dev = -1;
        cudaGetDevice(&prev_dev);
        if (cudaSetDevice(src_ord) == cudaSuccess) {
            constexpr size_t kLargeBytes = 16u * 1024u * 1024u;
            constexpr size_t kSmallBytes = 4096u;
            void *a = nullptr, *b = nullptr;
            cudaStream_t st = nullptr;
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            if (cudaMalloc(&a, kLargeBytes) == cudaSuccess &&
                cudaMalloc(&b, kLargeBytes) == cudaSuccess &&
                cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
                cudaEventCreate(&e0) == cudaSuccess &&
                cudaEventCreate(&e1) == cudaSuccess) {
                cudaMemsetAsync(a, 0x5A, kLargeBytes, st);
                cudaMemcpyAsync(b, a, kLargeBytes, cudaMemcpyDeviceToDevice, st); // warmup
                cudaStreamSynchronize(st);
                cudaEventRecord(e0, st);
                for (int r = 0; r < 8; ++r) cudaMemcpyAsync(b, a, kLargeBytes, cudaMemcpyDeviceToDevice, st);
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                float ms_lg = 0.0f;
                cudaEventElapsedTime(&ms_lg, e0, e1);
                if (ms_lg > 0.0f) {
                    // D2D reads + writes 16 MiB per copy; report payload GiB/s consistent with P2P probe
                    out_link->bw_gib_s_16m = (8.0 * double(kLargeBytes) / double(1ULL << 30)) / (double(ms_lg) * 1e-3);
                }
                cudaEventRecord(e0, st);
                for (int r = 0; r < 64; ++r) cudaMemcpyAsync(b, a, kSmallBytes, cudaMemcpyDeviceToDevice, st);
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                float ms_sm = 0.0f;
                cudaEventElapsedTime(&ms_sm, e0, e1);
                if (ms_sm > 0.0f) out_link->latency_us_4k = (double(ms_sm) * 1000.0) / 64.0;
            }
            if (e0) cudaEventDestroy(e0);
            if (e1) cudaEventDestroy(e1);
            if (st) cudaStreamDestroy(st);
            if (a) cudaFree(a);
            if (b) cudaFree(b);
            cudaGetLastError();
        }
        if (prev_dev >= 0) cudaSetDevice(prev_dev);
        return WIZZA_OK;
    }

    int can_access = 0;
    if (cudaDeviceCanAccessPeer(&can_access, src_ord, dst_ord) != cudaSuccess) {
        cudaGetLastError();
        out_link->can_access_peer = 0;
        out_link->transport_kind = WIZZA_TRANSPORT_HOST_STAGING;
        return WIZZA_OK;
    }
    out_link->can_access_peer = can_access ? 1 : 0;
    if (!can_access) {
        out_link->transport_kind = WIZZA_TRANSPORT_HOST_STAGING;
        return WIZZA_OK;
    }

    int prev_dev = -1;
    cudaGetDevice(&prev_dev);

    constexpr size_t kLargeBytes = 16u * 1024u * 1024u;
    constexpr size_t kSmallBytes = 4096u;
    void *d_src = nullptr;
    void *d_dst = nullptr;
    bool enabled_here = false;
    cudaStream_t stream = nullptr;

    auto cleanup = [&]() {
        if (stream) { cudaSetDevice(src_ord); cudaStreamDestroy(stream); }
        if (d_src)  { cudaSetDevice(src_ord); cudaFree(d_src); }
        if (d_dst)  { cudaSetDevice(dst_ord); cudaFree(d_dst); }
        if (enabled_here) {
            cudaSetDevice(src_ord);
            cudaDeviceDisablePeerAccess(dst_ord);
        }
        cudaGetLastError();
        if (prev_dev >= 0) cudaSetDevice(prev_dev);
    };

    if (cudaSetDevice(src_ord) != cudaSuccess ||
        cudaMalloc(&d_src, kLargeBytes) != cudaSuccess ||
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        cleanup();
        out_link->transport_kind = WIZZA_TRANSPORT_HOST_STAGING;
        return WIZZA_OK;
    }
    if (cudaSetDevice(dst_ord) != cudaSuccess ||
        cudaMalloc(&d_dst, kLargeBytes) != cudaSuccess) {
        cleanup();
        out_link->transport_kind = WIZZA_TRANSPORT_HOST_STAGING;
        return WIZZA_OK;
    }

    cudaSetDevice(src_ord);
    cudaError_t pe = cudaDeviceEnablePeerAccess(dst_ord, 0);
    if (pe == cudaSuccess) {
        enabled_here = true;
    } else if (pe == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
    } else {
        cleanup();
        out_link->transport_kind = WIZZA_TRANSPORT_HOST_STAGING;
        return WIZZA_OK;
    }

    // Checksum-verified 64 KiB round-trip pattern check before trusting P2P.
    constexpr size_t kCheckWords = 16384u;
    constexpr size_t kCheckBytes = kCheckWords * sizeof(uint32_t);
    std::vector<uint32_t> h_in(kCheckWords), h_out(kCheckWords, 0u);
    const uint32_t seed = static_cast<uint32_t>((src_ord + 1) * 131 + (dst_ord + 1) * 17);
    for (size_t i = 0; i < kCheckWords; ++i) h_in[i] = pattern_word(static_cast<uint32_t>(i), seed);

    bool ok = true;
    if (cudaMemcpy(d_src, h_in.data(), kCheckBytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpyPeerAsync(d_dst, dst_ord, d_src, src_ord, kCheckBytes, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess ||
        cudaSetDevice(dst_ord) != cudaSuccess ||
        cudaMemcpy(h_out.data(), d_dst, kCheckBytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        ok = false;
    }
    if (ok) {
        for (size_t i = 0; i < kCheckWords; ++i) {
            if (h_out[i] != h_in[i]) { ok = false; break; }
        }
    }
    if (!ok) {
        cleanup();
        out_link->copy_verified = 0;
        out_link->transport_kind = WIZZA_TRANSPORT_HOST_STAGING;
        return WIZZA_OK;
    }

    // Warmup + monotonic cross-device timing for 4 KiB latency & 16 MiB bandwidth.
    cudaSetDevice(src_ord);
    cudaMemcpyPeerAsync(d_dst, dst_ord, d_src, src_ord, kLargeBytes, stream);
    cudaStreamSynchronize(stream);

    auto t0 = std::chrono::steady_clock::now();
    constexpr int kSmallIters = 16;
    for (int it = 0; it < kSmallIters; ++it) {
        cudaMemcpyPeerAsync(d_dst, dst_ord, d_src, src_ord, kSmallBytes, stream);
        cudaStreamSynchronize(stream);
    }
    auto t1 = std::chrono::steady_clock::now();
    double us_4k = std::chrono::duration<double, std::micro>(t1 - t0).count() / kSmallIters;

    auto t2 = std::chrono::steady_clock::now();
    constexpr int kLargeIters = 4;
    for (int it = 0; it < kLargeIters; ++it) {
        cudaMemcpyPeerAsync(d_dst, dst_ord, d_src, src_ord, kLargeBytes, stream);
    }
    cudaStreamSynchronize(stream);
    auto t3 = std::chrono::steady_clock::now();
    double sec_16m = std::chrono::duration<double>(t3 - t2).count();
    double gib_s = sec_16m > 0.0
        ? (static_cast<double>(kLargeBytes) * kLargeIters / (1024.0 * 1024.0 * 1024.0)) / sec_16m
        : -1.0;

    out_link->copy_verified = 1;
    out_link->latency_us_4k = us_4k;
    out_link->bw_gib_s_16m = gib_s;
    // P2P copy passed; leave nvlink_confirmed=-1 until NVML confirms both bridge endpoints.
    out_link->transport_kind = WIZZA_TRANSPORT_PCIE_P2P;

    cleanup();
    return WIZZA_OK;
}

} // namespace hw
} // namespace wizza
