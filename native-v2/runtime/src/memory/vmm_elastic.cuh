#pragma once
// Wizza Native Runtime Core v3 — Elastic CUDA Virtual Memory Management (VMM)
// 100% Wizza-owned clean-room C++17/CUDA. Zero `cuda.lib` link dependency!
//
// Dynamically resolves CUDA Driver VMM entry points (`cuMemAddressReserve`, `cuMemCreate`,
// `cuMemMap`, `cuMemSetAccess`, `cuMemUnmap`, `cuMemRelease`, `cuMemAddressFree`) via
// `cudaGetDriverEntryPoint` so `wizza_runtime.dll` / `qwen4.dll` remain KERNEL32-only on
// Windows and portable across Linux drivers!
//
// Key Benefit: Reserves a contiguous virtual address range (e.g. 256K KV cache or elastic
// expert pool) once at load time, then physically backs/unbacks 2 MiB pages dynamically as
// context grows/shrinks — pointer addresses NEVER change, so CUDA Graphs remain 100% valid!
// Automatically falls back to standard contiguous `cudaMalloc` when VMM is unavailable (WDDM).
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace wizza {
namespace core_v3 {

struct VmmDriverApi {
    using CUresult = int;
    using CUdeviceptr = unsigned long long;
    using CUmemGenericAllocationHandle = unsigned long long;

    struct CUmemLocation {
        int type; // 1 = CU_MEM_LOCATION_TYPE_DEVICE
        int id;
    };
    struct CUmemAllocationProp {
        int type;           // 1 = CU_MEM_ALLOCATION_TYPE_PINNED
        int requestedHandleTypes;
        CUmemLocation location;
        void *win32HandleMetaData;
        struct { unsigned char compressionType; unsigned char gpuDirectRDMACapable; unsigned short usage; unsigned char reserved[4]; } allocFlags;
    };
    struct CUmemAccessDesc {
        CUmemLocation location;
        int flags; // 3 = CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    };

    using fn_granularity = CUresult (*)(size_t *, const CUmemAllocationProp *, int);
    using fn_reserve     = CUresult (*)(CUdeviceptr *, size_t, size_t, CUdeviceptr, unsigned long long);
    using fn_free_addr   = CUresult (*)(CUdeviceptr, size_t);
    using fn_create      = CUresult (*)(CUmemGenericAllocationHandle *, size_t, const CUmemAllocationProp *, unsigned long long);
    using fn_release     = CUresult (*)(CUmemGenericAllocationHandle);
    using fn_map         = CUresult (*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
    using fn_unmap       = CUresult (*)(CUdeviceptr, size_t);
    using fn_set_access  = CUresult (*)(CUdeviceptr, size_t, const CUmemAccessDesc *, size_t);

    fn_granularity p_gran = nullptr;
    fn_reserve     p_res  = nullptr;
    fn_free_addr   p_free = nullptr;
    fn_create      p_cre  = nullptr;
    fn_release     p_rel  = nullptr;
    fn_map         p_map  = nullptr;
    fn_unmap       p_unm  = nullptr;
    fn_set_access  p_acc  = nullptr;
    bool loaded = false;

    bool load(int device_ord) {
        if (loaded) return true;
        auto get_sym = [](const char *name, void **out) -> bool {
#if CUDART_VERSION >= 12000
            cudaDriverEntryPointQueryResult st{};
            if (cudaGetDriverEntryPoint(name, out, cudaEnableDefault, &st) == cudaSuccess &&
                st == cudaDriverEntryPointSuccess && *out != nullptr) return true;
#elif CUDART_VERSION >= 11030
            if (cudaGetDriverEntryPoint(name, out, cudaEnableDefault) == cudaSuccess && *out != nullptr) return true;
#endif
            cudaGetLastError();
            return false;
        };
        void *s_attr = nullptr;
        if (!get_sym("cuDeviceGetAttribute", &s_attr)) return false;
        using fn_dev_attr = CUresult (*)(int *, int, int);
        int vmm_supported = 0;
        // 102 == CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED
        if (reinterpret_cast<fn_dev_attr>(s_attr)(&vmm_supported, 102, device_ord) != 0 || !vmm_supported) {
            return false;
        }
        void *s0 = nullptr, *s1 = nullptr, *s2 = nullptr, *s3 = nullptr;
        void *s4 = nullptr, *s5 = nullptr, *s6 = nullptr, *s7 = nullptr;
        if (!get_sym("cuMemGetAllocationGranularity", &s0) ||
            !get_sym("cuMemAddressReserve", &s1) ||
            !get_sym("cuMemAddressFree", &s2) ||
            !get_sym("cuMemCreate", &s3) ||
            !get_sym("cuMemRelease", &s4) ||
            !get_sym("cuMemMap", &s5) ||
            !get_sym("cuMemUnmap", &s6) ||
            !get_sym("cuMemSetAccess", &s7)) {
            return false;
        }
        p_gran = reinterpret_cast<fn_granularity>(s0);
        p_res  = reinterpret_cast<fn_reserve>(s1);
        p_free = reinterpret_cast<fn_free_addr>(s2);
        p_cre  = reinterpret_cast<fn_create>(s3);
        p_rel  = reinterpret_cast<fn_release>(s4);
        p_map  = reinterpret_cast<fn_map>(s5);
        p_unm  = reinterpret_cast<fn_unmap>(s6);
        p_acc  = reinterpret_cast<fn_set_access>(s7);
        loaded = true;
        return true;
    }
};

class ElasticVmmRegion {
public:
    int device_ord = 0;
    bool using_vmm = false;
    void *base_ptr = nullptr;
    size_t reserved_bytes = 0;
    size_t committed_bytes = 0;
    size_t granularity = 2u << 20; // typically 2 MiB

    ~ElasticVmmRegion() { destroy(); }

    static size_t align_up(size_t x, size_t a) { return (x + a - 1u) & ~(a - 1u); }

    bool reserve(int dev_ord, size_t max_bytes, size_t initial_commit_bytes = 0) {
        destroy();
        device_ord = dev_ord;
        cudaSetDevice(device_ord);

        if (api_.load(device_ord)) {
            VmmDriverApi::CUmemAllocationProp prop{};
            prop.type = 1;          // CU_MEM_ALLOCATION_TYPE_PINNED
            prop.location.type = 1; // CU_MEM_LOCATION_TYPE_DEVICE
            prop.location.id = device_ord;
            size_t gran = 0;
            if (api_.p_gran(&gran, &prop, 0 /*MIN*/) == 0 && gran > 0) {
                granularity = gran;
                const size_t res_sz = align_up(max_bytes, granularity);
                VmmDriverApi::CUdeviceptr ptr = 0;
                if (api_.p_res(&ptr, res_sz, 0, 0, 0) == 0 && ptr != 0) {
                    using_vmm = true;
                    base_ptr = reinterpret_cast<void *>(ptr);
                    reserved_bytes = res_sz;
                    committed_bytes = 0;
                    if (initial_commit_bytes > 0 && !ensure_committed(initial_commit_bytes)) {
                        destroy();
                        return false;
                    }
                    return true;
                }
            }
        }

        // Safe fallback on WDDM / non-VMM drivers: allocate full requested size via cudaMalloc
        const size_t fallback_sz = align_up(max_bytes, 256u);
        if (cudaMalloc(&base_ptr, fallback_sz) != cudaSuccess) {
            cudaGetLastError();
            base_ptr = nullptr;
            return false;
        }
        using_vmm = false;
        reserved_bytes = fallback_sz;
        committed_bytes = fallback_sz;
        return true;
    }

    bool ensure_committed(size_t needed_bytes) {
        if (!base_ptr) return false;
        if (needed_bytes <= committed_bytes) return true;
        if (!using_vmm) return needed_bytes <= reserved_bytes;

        const size_t target = align_up(needed_bytes, granularity);
        if (target > reserved_bytes) return false;

        VmmDriverApi::CUmemAllocationProp prop{};
        prop.type = 1;
        prop.location.type = 1;
        prop.location.id = device_ord;
        VmmDriverApi::CUmemAccessDesc access{};
        access.location = prop.location;
        access.flags = 3; // READWRITE

        while (committed_bytes < target) {
            const size_t chunk = std::min(granularity, target - committed_bytes);
            VmmDriverApi::CUmemGenericAllocationHandle h = 0;
            if (api_.p_cre(&h, chunk, &prop, 0) != 0) return false;
            const auto va = reinterpret_cast<VmmDriverApi::CUdeviceptr>(base_ptr) + committed_bytes;
            if (api_.p_map(va, chunk, 0, h, 0) != 0) {
                api_.p_rel(h);
                return false;
            }
            if (api_.p_acc(va, chunk, &access, 1) != 0) {
                api_.p_unm(va, chunk);
                api_.p_rel(h);
                return false;
            }
            chunks_.push_back({va, chunk, h});
            committed_bytes += chunk;
        }
        return true;
    }

    // Reclaim tail physical pages back to the GPU allocator (without invalidating lower pointers!).
    bool shrink_to(size_t keep_bytes) {
        if (!using_vmm || !base_ptr) return true;
        const size_t target = align_up(keep_bytes, granularity);
        while (!chunks_.empty() && committed_bytes > target) {
            const auto &back = chunks_.back();
            if (committed_bytes - back.bytes < target) break;
            api_.p_unm(back.va, back.bytes);
            api_.p_rel(back.handle);
            committed_bytes -= back.bytes;
            chunks_.pop_back();
        }
        return true;
    }

    void destroy() {
        if (!base_ptr) return;
        if (using_vmm) {
            for (auto it = chunks_.rbegin(); it != chunks_.rend(); ++it) {
                api_.p_unm(it->va, it->bytes);
                api_.p_rel(it->handle);
            }
            chunks_.clear();
            api_.p_free(reinterpret_cast<VmmDriverApi::CUdeviceptr>(base_ptr), reserved_bytes);
        } else {
            cudaFree(base_ptr);
        }
        base_ptr = nullptr;
        reserved_bytes = 0;
        committed_bytes = 0;
        using_vmm = false;
    }

private:
    struct MappedChunk {
        VmmDriverApi::CUdeviceptr va;
        size_t bytes;
        VmmDriverApi::CUmemGenericAllocationHandle handle;
    };
    VmmDriverApi api_{};
    std::vector<MappedChunk> chunks_;
};

} // namespace core_v3
} // namespace wizza
