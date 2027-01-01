#pragma once

#include "wizza/kernels/verify_kernels.hpp"

namespace wizza::kernels::detail {
constexpr unsigned hint_chunk = 16384;
constexpr unsigned hint_line = 128;
constexpr unsigned hint_lanes = 32;

// On pre-Hopper CUDA, give one contiguous chunk to each warp. All lanes
// traverse the same monotonically increasing range indices. The tail check
// is per line, including the final sub-warp of the final range.
template<class Hint>
#if defined(__CUDACC__)
__host__ __device__ __forceinline__
#else
inline
#endif
void walk_l2_lines(const L2PrefetchSet& s, unsigned chunks, unsigned warp,
                   unsigned warps, unsigned lane, Hint emit) {
    int r = 0;
    for (unsigned c = warp; c < chunks; c += warps) {
        while (r + 1 < s.n && s.first_chunk[r + 1] <= c) ++r;
        const auto off = (unsigned long long)(c - s.first_chunk[r]) * hint_chunk;
        const auto addr = s.ptr[r] + off;
        const auto left = s.bytes[r] - off;
        const unsigned length = left < hint_chunk ? (unsigned)left : hint_chunk;
#if defined(__CUDACC__)
#pragma unroll
#endif
        for (unsigned j = 0; j < hint_chunk; j += hint_lanes * hint_line) {
            const unsigned pos = j + lane * hint_line;
            if (pos < length) emit(addr + pos);
        }
    }
}
}  // namespace wizza::kernels::detail
