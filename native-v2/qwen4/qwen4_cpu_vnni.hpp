// Wizza Native Qwen4 / Flash Next — Runtime-Dispatched AVX-512 VNNI CPU MoE Kernels
// Compiled in a separate translation unit (`qwen4_cpu_vnni.cpp`) with `/arch:AVX512` (MSVC)
// or `-mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mf16c -mfma` (GCC/Clang),
// and strictly gated by runtime CPUID + OS XCR0 detection so AVX2-only & ARM64 hosts never fault.
// 100% Wizza-authored. Zero Strata, zero llama.cpp.
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace wizza {
namespace qwen4 {

// Forward declaration — exact 64-byte cache-line layout defined in qwen4_cpu_moe.hpp.
struct CpuQAct32;

#if defined(WIZZA_HAVE_VNNI_TU) && WIZZA_HAVE_VNNI_TU

// Returns true iff host CPU & OS support AVX-512F/BW/VL/DQ/VNNI + F16C (and WIZZA_CPU_ISA != "avx2").
bool cpu_has_avx512_vnni();
bool cpu_iq_deposit();

// 4-row tiled 512-bit AVX-512 VNNI dot product for C in 1..8 tokens.
// Computes out4[r][c] = dot(w_base + r * row_b, act_ptrs[c]) bit-for-bit identical to AVX2 reference.
// Returns true if `ty` was handled, false to fall back to AVX2/scalar.
bool vnni_dot_4rows(
    int ty, const uint8_t *w_base, size_t row_b, int K,
    const CpuQAct32 *const *act_ptrs, int C, float out4[4][8], unsigned iq_pack=0);

// Single-row 512-bit AVX-512 VNNI dot product (for standalone/tail calls).
bool vnni_dot_1row(
    int ty, const uint8_t *w_row, int K,
    const CpuQAct32 *const *act_ptrs, int C, float *out);

#else

static inline bool cpu_has_avx512_vnni() { return false; }
static inline bool cpu_iq_deposit() { return false; }
static inline bool vnni_dot_4rows(
    int, const uint8_t *, size_t, int,
    const CpuQAct32 *const *, int, float[4][8], unsigned=0) { return false; }
static inline bool vnni_dot_1row(
    int, const uint8_t *, int,
    const CpuQAct32 *const *, int, float *) { return false; }

#endif

} // namespace qwen4
} // namespace wizza
