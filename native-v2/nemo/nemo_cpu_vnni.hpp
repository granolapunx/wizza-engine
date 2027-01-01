// Wizza Native Nemo — Separate AVX-512 VNNI Host Kernel Interface.
// Compiled in its own translation unit with AVX-512F/BW/VL/DQ/VNNI enabled.
// Runtime-gated via CPUID + XCR0 ZMM save check; safe on non-AVX-512 CPUs.
#pragma once

#include <cstdint>

namespace nemo {
namespace vnni {

// Exact layout mirror of nemo::Act in quant_kernels.cuh (40 bytes).
struct alignas(4) ActView {
    float scale;
    short qsum16[2];
    int q[8];
};
static_assert(sizeof(ActView) == 40, "ActView layout mismatch");

// Returns true iff OS + CPU support AVX-512F/DQ/BW/VL/VNNI + F16C
// and WIZZA_CPU_ISA is not forced to "avx2" or "scalar".
bool has_avx512_vnni();

// Evaluates rows [lo, hi) for supported expert types:
//   16 (IQ2_XXS), 17 (IQ2_XS), 22 (IQ2_S), 19 (IQ1_S) using act_buf
//   39 (MXFP4) using xt (AVX2 8-lane transposed input layout)
// Returns true if handled by AVX-512, false if caller should fall back.
bool eval_rows_vnni(int ty, const uint8_t *base, int stride, int n,
                    int lo, int hi, const ActView *act_buf,
                    const float *xt, float *y);

// Transposes a single activation row x[0..n-1] into 8-lane MXFP4 layout.
void transpose_mxfp4_avx512(const float *x, float *xt, int n);

// Quantizes a float activation row x[0..n-1] into ActView[0..n/32-1].
// Matches CpuExperts::quantize_cpu bit-for-bit (FP16 scale rounding, RNE, clamp [-127, 127]).
void quantize_avx512(const float *x, ActView *out, int n);

} // namespace vnni
} // namespace nemo
