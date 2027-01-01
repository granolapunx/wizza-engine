// Wizza RTX expert reduction. A warp handles one contiguous tile of a token.
// CPU miss buffers may contain uninitialised rows. Never touch a GPU-owned
// slot in those buffers, even when its routing probability rounds to zero.
#include "wizza/kernels/native_moe.hpp"
#ifndef WIZZA_NEMO_LATENT_MOE
#include "wizza/core/geometry.hpp"
#endif
#include <cuda_runtime.h>
#include <atomic>
#include <climits>
#include <stdexcept>

namespace wizza::kernels {
namespace {
#ifdef WIZZA_NEMO_LATENT_MOE
constexpr int routes = 10;
#else
constexpr int routes = core::kCompiledGeometry.n_expert_used;
#endif
static_assert(routes > 0 && routes <= 16);
std::atomic<bool> active{false};

using Mode = ExpertSource;
using Job = ExpertReduction;
constexpr unsigned full = 0xffffffffu;

// A uniform mask per warp eliminates shared-memory initialisation, atomics
// and the two block barriers. Duplicated or out-of-window IDs are harmless.
__device__ __forceinline__ unsigned live_rows(const Job& job, int token) {
    if (job.row_bits) {
        const unsigned row=unsigned(token)*routes;
        const unsigned shift=row%32;
        unsigned v=job.row_bits[row/32]>>shift;
        // K=10 can put a token on both sides of a word boundary.
        if (shift+routes>32) v |= job.row_bits[row/32+1]<<(32-shift);
        return v & ((1u<<routes)-1u);
    }
    const int limit = *job.count;
    unsigned bits = 0;
    for (int index = threadIdx.x % 32; index < limit; index += 32) {
        const unsigned row = unsigned(job.dst[index]) - unsigned(token * routes);
        if (row < routes) bits |= 1u << row;
    }
#if __CUDA_ARCH__ >= 800
    return __reduce_or_sync(full,bits);
#else
#pragma unroll
    for (int step=1; step<32; step*=2)
        bits |= __shfl_xor_sync(full, bits, step);
    return bits;
#endif
}

template<int lanes> struct alignas(lanes * sizeof(float)) Tile { float x[lanes]; };

template<int lanes, int K, Mode mode>
__global__ void collect(Job j) {
    using V = Tile<lanes>;
    const int token = blockIdx.y;
    const int count = K ? K : j.k;
    const int pitch = j.width / lanes;
    const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned device = 0;
    if constexpr (mode == Mode::split || mode == Mode::overlay)
        device = live_rows(j, token);
    if (col >= pitch) return;
    const int64_t out = int64_t(token) * pitch + col;
    V acc{};
#pragma unroll
    for (int slot = 0; slot < (K ? K : 16); ++slot) {
        if constexpr (!K) if (slot == count) break;
        const int expert = token * count + slot;
        const int64_t index = int64_t(expert) * pitch + col;
        const float w = j.weights[expert];
        const bool hit = (device & (1u << slot)) != 0;
        const auto* base = mode == Mode::split && hit ? j.hits : j.parts;
        V row = reinterpret_cast<const V*>(base)[index];
        if constexpr (mode == Mode::overlay) {
            if (hit) {
                V add = reinterpret_cast<const V*>(j.hits)[index];
#pragma unroll
                for (int l=0; l<lanes; ++l) row.x[l] += add.x[l];
            }
        }
#pragma unroll
        for (int l=0; l<lanes; ++l) {
            float value = row.x[l];
            if (mode == Mode::resident || (mode == Mode::split && hit))
                value = __fadd_rn(0.f, value);
            acc.x[l] = slot ? __fmaf_rn(value, w, acc.x[l]) : __fmul_rn(value, w);
        }
    }
    if (j.shared) {
        const V sh = reinterpret_cast<const V*>(j.shared)[out];
        float gain = 1.f;
        if (j.gate) gain = __fdividef(1.f, 1.f + __expf(-j.gate[token]));
#pragma unroll
        for (int l=0; l<lanes; ++l)
            acc.x[l] += j.gate ? __fmul_rn(sh.x[l], gain) : sh.x[l];
    }
    reinterpret_cast<V*>(j.output)[out] = acc;
}

// Hit rows stay in the expert output until reduction. Row zero always
// participates in the host handshake, even on a fully resident window.
// Other hit blocks can retire before the CPU publishes its last store.
__global__ void gather_cold(float4* dst, const float4* src, int stride,
                            const unsigned* bits, const volatile uint32_t* ready, uint32_t ticket) {
    const unsigned r=blockIdx.x;
    const bool local=(bits[r/32]>>(r%32))&1u;
    if (local && r) return;
    if (!threadIdx.x) {
        while (*ready<ticket) __nanosleep(64);
        __threadfence_system();
    }
    __syncthreads();
    if (local) return;
    for (int i=threadIdx.x;i<stride;i+=blockDim.x) {
        const auto offset=size_t(r)*stride+i;
        dst[offset]=src[offset];
    }
}

bool wide(const Job& j) {
    const auto bits = uintptr_t(j.parts) | uintptr_t(j.hits) | uintptr_t(j.shared) | uintptr_t(j.output);
    return !(bits & 15) && !(j.width & 3) && j.k == routes;
}
template<Mode mode>
void submit(const Job& j, cudaStream_t s) {
    constexpr int threads = 128;
    if (wide(j)) {
        const dim3 grid((j.width/4 + threads-1)/threads, j.tokens);
        collect<4,routes,mode><<<grid,threads,0,s>>>(j);
    } else {
        if constexpr (mode == Mode::split || mode == Mode::overlay)
            throw std::invalid_argument("unaligned RTX expert plan");
        else {
            const dim3 grid((j.width + threads-1)/threads, j.tokens);
            collect<1,0,mode><<<grid,threads,0,s>>>(j);
        }
    }
}
} // namespace

void stage_cpu_misses(float* dest, const float* src, int rows, int width,
                      const unsigned* bits, const uint32_t* flag, uint32_t ticket, void* stream) {
    if (!flag || !bits || !stream || !dest || !src || width<4 || width%4 ||
        ((uintptr_t(dest)|uintptr_t(src))&15) || rows<1 || rows>8*routes)
        throw std::invalid_argument("invalid Wizza cold expert tile");
    gather_cold<<<rows,128,0,static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<float4*>(dest),reinterpret_cast<const float4*>(src),
        width/4,bits,flag,ticket);
    const auto status=cudaGetLastError();
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void reduce_experts(ExpertSource mode, const ExpertReduction& j, void* stream) {
    if (!stream || !j.parts || !j.output || !j.weights || (j.gate && !j.shared) ||
        j.tokens < 1 || j.tokens > 65535 || j.k < 1 || j.k > 16 ||
        j.width < 1 || j.width > INT_MAX)
        throw std::invalid_argument("invalid RTX reduction shape or buffers");
    if ((mode == Mode::split || mode == Mode::overlay) &&
        (!j.hits || !j.count || !j.dst || !j.shared || j.tokens > 16))
        throw std::invalid_argument("incomplete RTX expert plan");
    const auto s = static_cast<cudaStream_t>(stream);
    switch (mode) {
        case Mode::dense: submit<Mode::dense>(j,s); break;
        case Mode::resident: submit<Mode::resident>(j,s); break;
        case Mode::overlay: submit<Mode::overlay>(j,s); break;
        case Mode::split: submit<Mode::split>(j,s); break;
        default: throw std::invalid_argument("unknown RTX expert source");
    }
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void native_moe_combine_set_enabled(bool on) { active.store(on,std::memory_order_relaxed); }
bool native_moe_combine_enabled() { return active.load(std::memory_order_relaxed); }

bool native_moe_combine_hits_supported(const float* p, const float* sh, const float* y,
                                       int64_t n, int64_t k, int t) {
    return p && sh && y && t >= 1 && t <= 16 && k == routes && n > 0 && n <= INT_MAX &&
           !(n & 3) && !((uintptr_t(p) | uintptr_t(sh) | uintptr_t(y)) & 15);
}

void native_moe_combine(const float* p, const float* w, const float* sh,
                        float* y, int64_t n, int64_t k, void* s) {
    if (n <= 0 || n > INT_MAX || k < 1 || k > 15)
        throw std::invalid_argument("invalid RTX expert dimensions");
    auto check = [&](const float* x, size_t elements) {
        const auto first = uintptr_t(x), out = uintptr_t(y);
        const auto bytes = elements * sizeof(float), size = size_t(n)*sizeof(float);
        if (!first || !out || ((first|out) & 3) || first > UINTPTR_MAX-bytes ||
            out > UINTPTR_MAX-size || (first < out+size && out < first+bytes))
            throw std::invalid_argument("invalid RTX expert span or alias");
    };
    check(p, size_t(n)*k);
    check(w, k);
    if (sh) check(sh,n);
    reduce_experts(Mode::dense,{p,w,sh,y,n,k,1},s);
}

void native_moe_combine_multi(const float* p, const float* w, const float* sh, float* y, int64_t n, int64_t k, int t, void* s) {
    reduce_experts(Mode::dense,{p,w,sh,y,n,k,t,nullptr},s);
}

void native_moe_combine_multi_hits(const float* p, const float* w, const float* sh, float* y, int64_t n, int64_t k, int t, void* s) {
    reduce_experts(Mode::resident,{p,w,sh,y,n,k,t,nullptr},s);
}

void native_moe_combine_multi_hits_gated(const float* p, const float* w, const float* sh, const float* gate, float* y, int64_t n, int64_t k, int t, void* s) {
    if (!gate) throw std::invalid_argument("missing expert gate");
    reduce_experts(Mode::resident,{p,w,sh,y,n,k,t,gate},s);
}

void native_moe_combine_multi_hits_added(const float* p, const float* hits, const int32_t* dst, const int32_t* count,
        const float* w, const float* sh, float* y, int64_t n, int64_t k, int t, void* s) {
    reduce_experts(Mode::overlay,{p,w,sh,y,n,k,t,nullptr,hits,dst,count},s);
}

void native_moe_combine_multi_hits_added_gated(const float* p, const float* hits, const int32_t* dst, const int32_t* count,
        const float* w, const float* sh, const float* gate, float* y, int64_t n, int64_t k, int t, void* s) {
    if (!gate) throw std::invalid_argument("missing expert gate");
    reduce_experts(Mode::overlay,{p,w,sh,y,n,k,t,gate,hits,dst,count},s);
}

void native_moe_combine_mapped(const float* p, const float* hits, const int32_t* dst, const int32_t* count,
        const float* w, const float* sh, const float* gate, float* y, int64_t n, int64_t k, int t, void* s) {
    reduce_experts(Mode::split,{p,w,sh,y,n,k,t,gate,hits,dst,count},s);
}
} // namespace wizza::kernels
