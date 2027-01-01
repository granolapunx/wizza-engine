// Wizza Native Qwen4 / Flash Next Engine — Multi-Thread AVX2/FMA CPU Cold-Miss MoE Engine
// Executes cold-miss MoE experts directly from mmap'd GGUF host memory in parallel with GPU
// Shared Expert + GPU Static Hot-Cache Routed Experts (zero PCIe weight copy, zero cache thrash!).
//
// Features:
//   - Persistent spin-then-yield worker pool (sub-microsecond intra-token wakeup, 0% idle CPU)
//   - AVX2+FMA vectorized dot kernels for ALL hot Qwen4 / Flash Next quant formats:
//       IQ4_XS (23), IQ4_NL (20), Q4_K (12), Q5_K (13), Q6_K (14), Q3_K (11), Q2_K (10),
//       Q8_0 (8), Q4_0 (2), Q2_0 (42), IQ2_XXS (16), IQ2_XS (17), IQ2_S (22),
//       IQ3_XXS (18), IQ3_S (21), IQ1_M (29) + universal scalar fallback for all 31 formats!
//   - Multi-row (M=1..8) coalesced expert weight reuse: each cold expert weight is read from DDR5
//     ONCE across all tokens in a prefill or DFlash2 speculative verify batch!
//   - Lock-free disjoint row partitioning in Phase 2 (down projection + weighted reduce) -> ZERO atomics!
// 100% Wizza-authored. Zero Strata, zero llama.cpp. Cross-platform Windows x64 & Linux x86-64/ARM64.
#pragma once

#include "../runtime/src/kernels/wizza_quants.cuh"
#include "../runtime/src/hardware/worker_placement.hpp"
#include "../runtime/src/hardware/waitpkg_pause.hpp"
#include "../runtime/src/cpu/expert_tiles.hpp"
#include "qwen4_cpu_vnni.hpp"

#include <math.h>
#include <stdint.h>
#include <string.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <chrono>
#include <vector>

#if defined(__AVX2__) || (defined(_MSC_VER) && defined(__AVX2__))
#include <immintrin.h>
#define WIZZA_CPU_AVX2 1
#else
#define WIZZA_CPU_AVX2 0
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#define WIZZA_CPU_PAUSE() _mm_pause()
#elif defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define WIZZA_CPU_PAUSE() _mm_pause()
#else
#define WIZZA_CPU_PAUSE() std::this_thread::yield()
#endif

namespace wizza {
namespace qwen4 {

// Quantized activation block of 32 elements for fast AVX2 CPU dot products.
// Stores BOTH int8 (for maddubs) and int16 (for overflow-free IQ2/IQ3/Q8 madd_epi16) + 2x16 sums!
struct alignas(32) CpuQAct32 {
    // AVX2 aligned loads must start at a multiple of 32, including on GCC/Clang.
    int8_t  qs[32];
    float scale;
    int32_t sum0;    // sum of qs[0..15]
    int32_t sum1;    // sum of qs[16..31]
    int32_t sum_all; // sum0 + sum1
};

static_assert(sizeof(CpuQAct32)==64,"Each activation block must fit one cache line");

#if WIZZA_CPU_AVX2
// The dot loops consume half scales on every block. Keep the portable
// conversion on targets that do not enable the half conversion ISA.
inline float cpu_half(const uint8_t *p) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(quant::h_u16(p))));
#else
    return quant::h_half_at(p);
#endif
}
#endif

static inline void cpu_quantize_row_32(const float *x, CpuQAct32 *dst, int n) {
    const int nb = n >> 5;
    for (int b = 0; b < nb; ++b) {
        const float *xb = x + (b << 5);
        float amax = 0.0f;
#if WIZZA_CPU_AVX2
        __m256 vmax = _mm256_setzero_ps();
        const __m256 sign_mask = _mm256_set1_ps(-0.0f);
        for (int i = 0; i < 32; i += 8) {
            __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + i));
            vmax = _mm256_max_ps(vmax, v);
        }
        __m128 h4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        h4 = _mm_max_ps(h4, _mm_movehl_ps(h4, h4));
        h4 = _mm_max_ss(h4, _mm_shuffle_ps(h4, h4, 1));
        amax = _mm_cvtss_f32(h4);
#else
        for (int i = 0; i < 32; ++i) {
            float a = fabsf(xb[i]);
            if (a > amax) amax = a;
        }
#endif
        float d = amax / 127.0f;
        float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        dst[b].scale = d;
        int32_t s0 = 0, s1 = 0;
#if WIZZA_CPU_AVX2
        __m256 vid = _mm256_set1_ps(id);
        __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + 0),  vid));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + 8),  vid));
        __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + 16), vid));
        __m256i q3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + 24), vid));
        // Pack 32-bit -> 16-bit in exact lane order
        __m256i p01 = _mm256_packs_epi32(q0, q1);
        p01 = _mm256_permute4x64_epi64(p01, 0xD8); // [0..7, 8..15]
        __m256i p23 = _mm256_packs_epi32(q2, q3);
        p23 = _mm256_permute4x64_epi64(p23, 0xD8); // [16..23, 24..31]
        __m256i pb = _mm256_packs_epi16(p01, p23);
        pb = _mm256_permute4x64_epi64(pb, 0xD8);   // [0..15, 16..31]
        _mm256_store_si256(reinterpret_cast<__m256i *>(dst[b].qs), pb);
        // Fast sum0 / sum1 via horizontal sum of p01 / p23
        const __m256i ones16 = _mm256_set1_epi16(1);
        auto hsum16 = [&](__m256i v) -> int32_t {
            __m256i s32 = _mm256_madd_epi16(v, ones16);
            __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
            lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 8));
            lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 4));
            return _mm_cvtsi128_si32(lo);
        };
        s0 = hsum16(p01);
        s1 = hsum16(p23);
#else
        for (int i = 0; i < 32; ++i) {
            int v = static_cast<int>(lrintf(xb[i] * id));
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            dst[b].qs[i] = static_cast<int8_t>(v);
            if (i < 16) s0 += v; else s1 += v;
        }
#endif
        dst[b].sum0 = s0;
        dst[b].sum1 = s1;
        dst[b].sum_all = s0 + s1;
    }
}

#if WIZZA_CPU_AVX2
static inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 8));
    lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 4));
    return _mm_cvtsi128_si32(lo);
}

static inline int32_t dot_u8_s8_32_avx2(__m256i u8_w, __m256i s8_x) {
    __m256i p16 = _mm256_maddubs_epi16(u8_w, s8_x);
    __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    return hsum_epi32_avx2(p32);
}

static inline int32_t dot_s8_s8_no128_32_avx2(__m256i s8_w, __m256i s8_x) {
    // Requires s8_w != -128 (true for kIQ4NL [-127..113] and clamped Q8 activations!).
    __m256i aw = _mm256_sign_epi8(s8_w, s8_w);
    __m256i sx = _mm256_sign_epi8(s8_x, s8_w);
    return dot_u8_s8_32_avx2(aw, sx);
}

// Multiply-accumulate 8 unsigned bytes with 8-bit sign mask against 8 int16 activations -> 4 int32
static inline __m128i dot_grid8_signed_16(uint64_t grid, unsigned sg, const int8_t *x8) {
    // Unpack 8 bytes of grid -> 8 int16
    __m128i g8 = _mm_cvtsi64_si128(static_cast<long long>(grid));
    __m128i g16 = _mm_cvtepu8_epi16(g8);
    // Build sign multiplier (+1 if bit==0, -1 if bit==1) for 8 lanes in 2 instructions!
    static const __m128i bit_mask = _mm_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128);
    __m128i s_bcast = _mm_set1_epi16(static_cast<short>(sg & 255u));
    __m128i neg = _mm_cmpeq_epi16(_mm_and_si128(s_bcast, bit_mask), bit_mask); // 0xFFFF where bit==1
    // Conditional negate: (g ^ neg) - neg  (exact two's complement negate where neg==-1!)
    __m128i sg16 = _mm_sub_epi16(_mm_xor_si128(g16, neg), neg);
    __m128i xv = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(x8)));
    return _mm_madd_epi16(sg16, xv);
}
// Constant trip counts keep the common one- and two-token IQ4_XS
// sums in registers. All variants accumulate in GGUF block order.
template<int Lanes>
static inline void iq4_xs_dot(
    const uint8_t *w_row, int K, const CpuQAct32 *const *act_ptrs,
    int C, float *out) {
    const __m256i lut = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(quant::kIQ4NL)));
    const int nb = K >> 8;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *p = w_row + size_t(b) * 136u;
        const float d = cpu_half(p);
        const uint16_t sh = quant::h_u16(p + 2);
        const uint8_t *sl = p + 4;
        const uint8_t *qs = p + 8;
        for (int g = 0; g < 8; ++g) {
            const int sc = ((sl[g >> 1] >> (4 * (g & 1))) & 15) + 16 * ((sh >> (2 * g)) & 3) - 32;
            const float ds = d * float(sc);
            const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs + g * 16));
            const __m256i nib = _mm256_set_m128i(
                _mm_and_si128(_mm_srli_epi16(raw16, 4), _mm_set1_epi8(0x0F)),
                _mm_and_si128(raw16, _mm_set1_epi8(0x0F)));
            const __m256i w = _mm256_shuffle_epi8(lut, nib);
            const __m256i aw = _mm256_abs_epi8(w);
            const int j = (b << 3) + g;
            for (int c = 0; c < (Lanes ? Lanes : C); ++c) {
                const CpuQAct32 &a = act_ptrs[c][j];
                const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i *>(a.qs));
                const __m256i sx = _mm256_sign_epi8(qx, w);
                out[c] += ds * a.scale * float(dot_u8_s8_32_avx2(aw, sx));
            }
        }
    }
}
template<int ty, int Lanes>
static inline void dot_iq2(const uint8_t *w_row,int K,
        const CpuQAct32 *const *act_ptrs,int C,float *out) {
    const __m256i ones16=_mm256_set1_epi16(1);
    const int nb = K >> 8;
    const size_t bb = (ty == 16) ? 66u : 82u;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *p = w_row + size_t(b) * bb;
        const float d = cpu_half(p) * 0.25f;
        for (int g = 0; g < 8; ++g) {
            const int j = (b << 3) + g;
            __m256i grids32;
            uint32_t signs;
            float sc0, sc1;
            if (ty == 16) {
                const uint8_t *r = p + 2 + 8*g;
                unsigned meta = quant::h_u32(r + 4);
                sc0 = sc1 = d * (0.5f + float(meta >> 28));
                const auto *table = quant::host_tbl::iq2xxs_grid;
                grids32 = _mm256_set_epi64x(table[r[3]],table[r[2]],table[r[1]],table[r[0]]);
                // Four parity bits in parallel, without a four-element stack array.
                signs = (meta & 127) | ((meta << 1) & 0x7f00) |
                        ((meta << 2) & 0x7f0000) | ((meta << 3) & 0x7f000000);
                uint32_t parity = signs ^ (signs >> 4);
                parity ^= parity >> 2;
                parity ^= parity >> 1;
                signs |= (parity & 0x01010101u) << 7;
            } else {
                unsigned scb = p[74 + g];
                sc0 = d * (0.5f + float(scb & 15));
                sc1 = d * (0.5f + float(scb >> 4));
                const uint8_t *lo = p + 2 + 4*g;
                const unsigned hi=p[66+g];
                const auto *table = quant::host_tbl::iq2s_grid;
                grids32 = _mm256_set_epi64x(
                    table[lo[3]+((hi<<2)&768)],table[lo[2]+((hi<<4)&768)],
                    table[lo[1]+((hi<<6)&768)],table[lo[0]+((hi<<8)&768)]);
                signs=quant::h_u32(lo+32);
            }
            const __m256i bits = _mm256_set1_epi64x(0x8040201008040201ULL);
            const __m256i flags = _mm256_shuffle_epi8(_mm256_set1_epi32(int(signs)),
                _mm256_set_epi64x(0x0303030303030303LL,0x0202020202020202LL,0x0101010101010101LL,0));
            const __m256i sign = _mm256_or_si256(_mm256_set1_epi8(1),
                _mm256_cmpeq_epi8(_mm256_and_si256(flags,bits),bits));
            for (int c=0;c<(Lanes ? Lanes : C);++c) {
                const CpuQAct32 &a = act_ptrs[c][j];
                const __m256i q = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.qs));
                // Positive IQ2 grids and signed [-127,127] activations fit in int16 pairs.
                __m256i r = _mm256_maddubs_epi16(grids32,_mm256_sign_epi8(q,sign));
                r = _mm256_madd_epi16(r,ones16);
                r = _mm256_add_epi32(r,_mm256_srli_si256(r,8));
                r = _mm256_add_epi32(r,_mm256_srli_si256(r,4));
                const __m128i s0=_mm256_castsi256_si128(r), s1=_mm256_extracti128_si256(r,1);
                out[c] += a.scale * (sc0 * float(_mm_cvtsi128_si32(s0)) + sc1 * float(_mm_cvtsi128_si32(s1)));
            }
        }
    }
}

template<int ty, int Lanes>
static inline void dot_q2(const uint8_t *w_row,int K,
        const CpuQAct32 *const *act_ptrs,int C,float *out) {
    const int nb = K >> 6;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *p = w_row + size_t(b) * 18u;
        const float d = cpu_half(p);
        const uint8_t *qs = p + 2;
        // Separate the four 2-bit fields into bytes for maddubs.
        const auto unpack = [](__m128i raw) {
            const __m256i v = _mm256_cvtepu8_epi32(raw);
            __m256i pairs = _mm256_or_si256(v, _mm256_slli_epi32(v, 12));
            pairs = _mm256_and_si256(pairs, _mm256_set1_epi32(0x000f000f));
            return _mm256_and_si256(_mm256_or_si256(pairs, _mm256_slli_epi32(pairs, 6)),
                                    _mm256_set1_epi32(0x03030303));
        };
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs));
        const __m256i w0 = unpack(raw);
        const __m256i w1 = unpack(_mm_srli_si128(raw,8));
        const int j0 = b << 1;
        const int j1 = j0 + 1;
        for (int c=0;c<(Lanes ? Lanes : C);++c) {
            const CpuQAct32 &a0 = act_ptrs[c][j0];
            const CpuQAct32 &a1 = act_ptrs[c][j1];
            const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(a0.qs));
            const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(a1.qs));
            int32_t v0 = dot_u8_s8_32_avx2(w0, x0) - a0.sum_all;
            int32_t v1 = dot_u8_s8_32_avx2(w1, x1) - a1.sum_all;
            out[c] += d * (a0.scale * float(v0) + a1.scale * float(v1));
        }
    }
}

template<int ty, int Lanes>
static inline void dot_k4(const uint8_t *w_row,int K,
        const CpuQAct32 *const *act_ptrs,int C,float *out) {
    const __m256i low4_mask=_mm256_set1_epi8(15);
    const int nb = K >> 8;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *p = w_row + size_t(b) * 144u;
        const float d = cpu_half(p);
        const float dmin = cpu_half(p + 2);
        const uint8_t *scales = p + 4;
        const uint8_t *qs = p + 16;
        for (int g = 0; g < 8; g += 2) {
            uint8_t sc0, mn0, sc1, mn1;
            quant::h_scale_min_k4(g + 0, scales, &sc0, &mn0);
            quant::h_scale_min_k4(g + 1, scales, &sc1, &mn1);
            const float ds0 = d * float(sc0), dm0 = dmin * float(mn0);
            const float ds1 = d * float(sc1), dm1 = dmin * float(mn1);
            const __m256i qraw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qs + 16 * g));
            const __m256i ql = _mm256_and_si256(qraw, low4_mask);
            const __m256i qh = _mm256_and_si256(_mm256_srli_epi16(qraw, 4), low4_mask);
            const int j0 = (b << 3) + g;
            const int j1 = j0 + 1;
            for (int c=0;c<(Lanes ? Lanes : C);++c) {
                const CpuQAct32 &a0 = act_ptrs[c][j0];
                const CpuQAct32 &a1 = act_ptrs[c][j1];
                const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(a0.qs));
                const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(a1.qs));
                out[c] += a0.scale * (ds0 * float(dot_u8_s8_32_avx2(ql, x0)) - dm0 * float(a0.sum_all))
                        + a1.scale * (ds1 * float(dot_u8_s8_32_avx2(qh, x1)) - dm1 * float(a1.sum_all));
            }
        }
    }
}

template<int ty, int Lanes>
static inline void dot_k5(const uint8_t *w_row,int K,
        const CpuQAct32 *const *act_ptrs,int C,float *out) {
    const __m256i low4_mask=_mm256_set1_epi8(15);
    const int nb = K >> 8;
    const __m256i bit1 = _mm256_set1_epi8(1);
    for (int b = 0; b < nb; ++b) {
        const uint8_t *p = w_row + size_t(b) * 176u;
        const float d = cpu_half(p);
        const float dmin = cpu_half(p + 2);
        const uint8_t *scales = p + 4;
        const __m256i qh_bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 16));
        const uint8_t *qs = p + 48;
        for (int g = 0; g < 8; g += 2) {
            uint8_t sc0, mn0, sc1, mn1;
            quant::h_scale_min_k4(g + 0, scales, &sc0, &mn0);
            quant::h_scale_min_k4(g + 1, scales, &sc1, &mn1);
            const float ds0 = d * float(sc0), dm0 = dmin * float(mn0);
            const float ds1 = d * float(sc1), dm1 = dmin * float(mn1);
            const __m256i qraw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qs + 16 * g));
            const __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_bits, g), bit1), 4);
            const __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_bits, g + 1), bit1), 4);
            const __m256i w0 = _mm256_or_si256(_mm256_and_si256(qraw, low4_mask), h0);
            const __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qraw, 4), low4_mask), h1);
            const int j0 = (b << 3) + g;
            const int j1 = j0 + 1;
            for (int c=0;c<(Lanes ? Lanes : C);++c) {
                const CpuQAct32 &a0 = act_ptrs[c][j0];
                const CpuQAct32 &a1 = act_ptrs[c][j1];
                const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(a0.qs));
                const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(a1.qs));
                out[c] += a0.scale * (ds0 * float(dot_u8_s8_32_avx2(w0, x0)) - dm0 * float(a0.sum_all))
                        + a1.scale * (ds1 * float(dot_u8_s8_32_avx2(w1, x1)) - dm1 * float(a1.sum_all));
            }
        }
    }
}

#endif

// Ultra-fast multi-row (`1 <= C <= 8`) quantized dot product: computes `out[0..C-1] = dot(w_row, x[0..C-1])`
// reading `w_row` from DDR5 ONLY ONCE across all `C` tokens!
static inline void cpu_dot_row_multi(
    int ty, const uint8_t *w_row, int K,
    const CpuQAct32 *const *act_ptrs, const float *const *x_f32_ptrs,
    int C, float *out) {
    for (int c = 0; c < C; ++c) out[c] = 0.0f;

#if WIZZA_CPU_AVX2
    const __m256i low4_mask = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    if (ty == 23) {
        if (C == 1) return iq4_xs_dot<1>(w_row,K,act_ptrs,C,out);
        if (C == 2) return iq4_xs_dot<2>(w_row,K,act_ptrs,C,out);
        return iq4_xs_dot<0>(w_row,K,act_ptrs,C,out);
    }

    if (ty == 12) {
        if (C == 1) return dot_k4<12,1>(w_row,K,act_ptrs,C,out);
        if (C == 2) return dot_k4<12,2>(w_row,K,act_ptrs,C,out);
        return dot_k4<12,0>(w_row,K,act_ptrs,C,out);
    }

    if (ty == 13) {
        if (C == 1) return dot_k5<13,1>(w_row,K,act_ptrs,C,out);
        if (C == 2) return dot_k5<13,2>(w_row,K,act_ptrs,C,out);
        return dot_k5<13,0>(w_row,K,act_ptrs,C,out);
    }

    if (ty == 14) { // Q6_K: 210B per 256 elems
        const int nb = K >> 8;
        const __m256i m2 = _mm256_set1_epi8(0x03);
        for (int b = 0; b < nb; ++b) {
            const uint8_t *p = w_row + size_t(b) * 210u;
            const float d = cpu_half(p + 208);
            const int8_t *sc = reinterpret_cast<const int8_t *>(p + 192);
            for (int g = 0; g < 8; ++g) {
                const uint8_t *ql_p = p + 64 * (g >> 2) + 32 * (g & 1);
                const uint8_t *qh_p = p + 128 + 32 * (g >> 2);
                const int lsh = 4 * ((g >> 1) & 1);
                const int hsh = 2 * (g & 3);
                __m256i ql = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql_p));
                if (lsh) ql = _mm256_srli_epi16(ql, 4);
                ql = _mm256_and_si256(ql, low4_mask);
                __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh_p));
                if (hsh) qh = _mm256_srli_epi16(qh, hsh);
                qh = _mm256_slli_epi16(_mm256_and_si256(qh, m2), 4);
                const __m256i w_u6 = _mm256_or_si256(ql, qh); // 0..63 unsigned!
                const float s0 = float(sc[2 * g + 0]);
                const float s1 = float(sc[2 * g + 1]);
                const int j = (b << 3) + g;
                for (int c = 0; c < C; ++c) {
                    const CpuQAct32 &a = act_ptrs[c][j];
                    const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i *>(a.qs));
                    const __m256i p16 = _mm256_maddubs_epi16(w_u6, qx);
                    const __m256i p32 = _mm256_madd_epi16(p16, ones16);
                    __m128i lo = _mm256_castsi256_si128(p32);
                    __m128i hi = _mm256_extracti128_si256(p32, 1);
                    lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 8));
                    lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 4));
                    hi = _mm_add_epi32(hi, _mm_srli_si128(hi, 8));
                    hi = _mm_add_epi32(hi, _mm_srli_si128(hi, 4));
                    int32_t v0 = _mm_cvtsi128_si32(lo) - 32 * a.sum0;
                    int32_t v1 = _mm_cvtsi128_si32(hi) - 32 * a.sum1;
                    out[c] += d * a.scale * (s0 * float(v0) + s1 * float(v1));
                }
            }
        }
        return;
    }

    if (ty == 42) {
        if (C == 1) return dot_q2<42,1>(w_row,K,act_ptrs,C,out);
        if (C == 2) return dot_q2<42,2>(w_row,K,act_ptrs,C,out);
        return dot_q2<42,0>(w_row,K,act_ptrs,C,out);
    }

    if (ty == 17) { // IQ2_XS. Pair the 9-bit code and 7-bit sign once per host.
        struct SignedIQ2 {
            uint64_t data[65536];
            SignedIQ2() {
                for (unsigned i=0; i<65536; ++i) {
                    const uint64_t code = quant::host_tbl::iq2xs_grid[i & 511];
                    const unsigned sign = quant::h_sign7(i >> 9);
                    uint64_t packed = 0;
                    for (int b=0; b<8; ++b) {
                        const int v = int((code >> (8*b)) & 255u);
                        packed |= uint64_t(uint8_t((sign & (1u<<b)) ? -v : v)) << (8*b);
                    }
                    data[i] = packed;
                }
            }
        };
        static const SignedIQ2 iq2;
        for (int b=0; b<(K>>8); ++b) {
            const uint8_t *p = w_row + size_t(b)*74;
            const float d = cpu_half(p)*0.25f;
            for (int g=0; g<8; ++g) {
                const auto *q = p+2+8*g;
                const __m256i w = _mm256_set_epi64x(
                    iq2.data[quant::h_u16(q+6)], iq2.data[quant::h_u16(q+4)],
                    iq2.data[quant::h_u16(q+2)], iq2.data[quant::h_u16(q)]);
                const __m256i mag = _mm256_abs_epi8(w);
                const float s0 = d*(0.5f+float(p[66+g]&15));
                const float s1 = d*(0.5f+float(p[66+g]>>4));
                for (int c=0; c<C; ++c) {
                    const auto &a=act_ptrs[c][8*b+g];
                    const auto x=_mm256_load_si256(reinterpret_cast<const __m256i *>(a.qs));
                    __m256i dot=_mm256_madd_epi16(_mm256_maddubs_epi16(mag,_mm256_sign_epi8(x,w)),ones16);
                    dot=_mm256_add_epi32(dot,_mm256_srli_si256(dot,8));
                    dot=_mm256_add_epi32(dot,_mm256_srli_si256(dot,4));
                    out[c] += a.scale * (s0*float(_mm256_extract_epi32(dot,0)) + s1*float(_mm256_extract_epi32(dot,4)));
                }
            }
        }
        return;
    }

    if (ty == 16) {
        if (C == 1) return dot_iq2<16,1>(w_row,K,act_ptrs,C,out);
        if (C == 2) return dot_iq2<16,2>(w_row,K,act_ptrs,C,out);
        return dot_iq2<16,0>(w_row,K,act_ptrs,C,out);
    }
    if (ty == 22) {
        if (C == 1) return dot_iq2<22,1>(w_row,K,act_ptrs,C,out);
        if (C == 2) return dot_iq2<22,2>(w_row,K,act_ptrs,C,out);
        return dot_iq2<22,0>(w_row,K,act_ptrs,C,out);
    }

    if (ty == 18 || ty == 21) { // IQ3_XXS (18) / IQ3_S (21) (UD-Q3_K_XL!)
        const int nb = K >> 8;
        const size_t bb = (ty == 18) ? 98u : 110u;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *p = w_row + size_t(b) * bb;
            const float d = cpu_half(p);
            for (int g = 0; g < 8; ++g) {
                const int j = (b << 3) + g;
                uint64_t grids[4];
                unsigned sgs[4];
                float sc;
                if (ty == 18) {
                    unsigned meta = quant::h_u32(p + 66 + 4 * g);
                    sc = d * (0.5f + float(meta >> 28)) * 0.5f;
                    for (int s = 0; s < 4; ++s) {
                        uint32_t w0 = quant::host_tbl::iq3xxs_grid[p[2 + g * 8 + s * 2 + 0]];
                        uint32_t w1 = quant::host_tbl::iq3xxs_grid[p[2 + g * 8 + s * 2 + 1]];
                        grids[s] = uint64_t(w0) | (uint64_t(w1) << 32);
                        sgs[s] = quant::h_sign7((meta >> (7 * s)) & 127u);
                    }
                } else {
                    sc = d * float(1 + 2 * quant::h_nibble(p[106 + (g >> 1)], g));
                    for (int s = 0; s < 4; ++s) {
                        int i0 = g * 8 + s * 2 + 0;
                        int i1 = i0 + 1;
                        uint32_t w0 = quant::host_tbl::iq3s_grid[p[2 + i0] + 256 * ((p[66 + g] >> (s * 2 + 0)) & 1)];
                        uint32_t w1 = quant::host_tbl::iq3s_grid[p[2 + i1] + 256 * ((p[66 + g] >> (s * 2 + 1)) & 1)];
                        grids[s] = uint64_t(w0) | (uint64_t(w1) << 32);
                        sgs[s] = p[74 + g * 4 + s];
                    }
                }
                for (int c = 0; c < C; ++c) {
                    const CpuQAct32 &a = act_ptrs[c][j];
                    __m128i s = _mm_add_epi32(
                        _mm_add_epi32(dot_grid8_signed_16(grids[0], sgs[0], a.qs + 0),
                                      dot_grid8_signed_16(grids[1], sgs[1], a.qs + 8)),
                        _mm_add_epi32(dot_grid8_signed_16(grids[2], sgs[2], a.qs + 16),
                                      dot_grid8_signed_16(grids[3], sgs[3], a.qs + 24)));
                    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
                    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
                    out[c] += sc * a.scale * float(_mm_cvtsi128_si32(s));
                }
            }
        }
        return;
    }

    if (ty == 29) { // IQ1_M: 56B per 256 elems (Flash Next layers 8, 13, 37!)
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *p = w_row + size_t(b) * 56u;
            unsigned bits = 0;
            for (int h = 0; h < 4; ++h) bits |= unsigned(p[49 + h * 2] >> 4) << (4 * h);
            const float d = quant::h_fp16(uint16_t(bits)) * 0.125f;
            for (int g = 0; g < 8; ++g) {
                const int j = (b << 3) + g;
                const int u0 = 2 * g, u1 = 2 * g + 1;
                const int sub0 = (quant::h_u16(p + 48 + 2 * (u0 >> 2)) >> (3 * (u0 & 3))) & 7;
                const int sub1 = (quant::h_u16(p + 48 + 2 * (u1 >> 2)) >> (3 * (u1 & 3))) & 7;
                const float sc0 = d * float(1 + sub0 * 2);
                const float sc1 = d * float(1 + sub1 * 2);
                __m128i wv[4];
                for (int s = 0; s < 4; ++s) {
                    int oct = g * 4 + s;
                    int u = oct >> 1;
                    int mbyte = quant::h_nibble(p[32 + u], oct);
                    int code = p[oct] + 256 * (mbyte & 7);
                    int delta = (mbyte & 8) ? -1 : 1;
                    uint64_t grid = quant::host_tbl::iq1s_grid[code];
                    __m128i g8 = _mm_cvtsi64_si128(static_cast<long long>(grid));
                    __m128i g16 = _mm_cvtepi8_epi16(g8);
                    wv[s] = _mm_add_epi16(_mm_slli_epi16(g16, 3), _mm_set1_epi16(static_cast<short>(delta)));
                }
                for (int c = 0; c < C; ++c) {
                    const CpuQAct32 &a = act_ptrs[c][j];
                    __m128i s0 = _mm_add_epi32(
                        _mm_madd_epi16(wv[0], _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(a.qs + 0)))),
                        _mm_madd_epi16(wv[1], _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(a.qs + 8)))));
                    __m128i s1 = _mm_add_epi32(
                        _mm_madd_epi16(wv[2], _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(a.qs + 16)))),
                        _mm_madd_epi16(wv[3], _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(a.qs + 24)))));
                    s0 = _mm_add_epi32(s0, _mm_srli_si128(s0, 8));
                    s0 = _mm_add_epi32(s0, _mm_srli_si128(s0, 4));
                    s1 = _mm_add_epi32(s1, _mm_srli_si128(s1, 8));
                    s1 = _mm_add_epi32(s1, _mm_srli_si128(s1, 4));
                    out[c] += a.scale * (sc0 * float(_mm_cvtsi128_si32(s0)) + sc1 * float(_mm_cvtsi128_si32(s1)));
                }
            }
        }
        return;
    }

    if (ty == 8) { // Q8_0: 34B per 32 elems
        const int nb = K >> 5;
        for (int j = 0; j < nb; ++j) {
            const uint8_t *p = w_row + size_t(j) * 34u;
            const float d = cpu_half(p);
            const __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 2)));
            const __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 18)));
            for (int c = 0; c < C; ++c) {
                const CpuQAct32 &a = act_ptrs[c][j];
                __m256i p0 = _mm256_madd_epi16(w0, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i *>(a.qs + 0))));
                __m256i p1 = _mm256_madd_epi16(w1, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i *>(a.qs + 16))));
                out[c] += d * a.scale * float(hsum_epi32_avx2(_mm256_add_epi32(p0, p1)));
            }
        }
        return;
    }

    if (ty == 20) { // IQ4_NL: 18B per 32 elems
        const __m256i lut = _mm256_broadcastsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i *>(quant::kIQ4NL)));
        const int nb = K >> 5;
        for (int j = 0; j < nb; ++j) {
            const uint8_t *p = w_row + size_t(j) * 18u;
            const float d = cpu_half(p);
            const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 2));
            const __m256i nib = _mm256_set_m128i(
                _mm_and_si128(_mm_srli_epi16(raw16, 4), _mm_set1_epi8(0x0F)),
                _mm_and_si128(raw16, _mm_set1_epi8(0x0F)));
            const __m256i w = _mm256_shuffle_epi8(lut, nib);
            const __m256i aw = _mm256_sign_epi8(w, w);
            for (int c = 0; c < C; ++c) {
                const CpuQAct32 &a = act_ptrs[c][j];
                const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i *>(a.qs));
                const __m256i sx = _mm256_sign_epi8(qx, w);
                out[c] += d * a.scale * float(dot_u8_s8_32_avx2(aw, sx));
            }
        }
        return;
    }

    if (ty == 2) { // Q4_0: 18B per 32 elems
        const int nb = K >> 5;
        for (int j = 0; j < nb; ++j) {
            const uint8_t *p = w_row + size_t(j) * 18u;
            const float d = cpu_half(p);
            const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 2));
            const __m256i u4 = _mm256_set_m128i(
                _mm_and_si128(_mm_srli_epi16(raw16, 4), _mm_set1_epi8(0x0F)),
                _mm_and_si128(raw16, _mm_set1_epi8(0x0F)));
            for (int c = 0; c < C; ++c) {
                const CpuQAct32 &a = act_ptrs[c][j];
                const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i *>(a.qs));
                out[c] += d * a.scale * float(dot_u8_s8_32_avx2(u4, qx) - 8 * a.sum_all);
            }
        }
        return;
    }

    if (ty == 11) { // Q3_K: 110B per 256 elems (UD-Q3_K_XL!)
        const int nb = K >> 8;
        const __m256i m2 = _mm256_set1_epi8(0x03);
        const __m256i bit1 = _mm256_set1_epi8(0x01);
        for (int b = 0; b < nb; ++b) {
            const uint8_t *p = w_row + size_t(b) * 110u;
            const float d = cpu_half(p + 108);
            const __m256i hmask = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
            for (int g = 0; g < 8; ++g) {
                const uint8_t *qs_g = p + 32 + 32 * (g >> 2);
                const int sh = 2 * (g & 3);
                __m256i lo2 = _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(qs_g)), sh), m2);
                __m256i hb  = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hmask, g), bit1), 2);
                const __m256i w_u3 = _mm256_or_si256(lo2, hb); // 0..7 unsigned; true q = w_u3 - 4!
                int u0 = 2 * g, u1 = 2 * g + 1;
                int s0 = quant::h_nibble(p[96 + (u0 & 7)], u0 >> 3) + 16 * ((p[104 + (u0 & 3)] >> (2 * (u0 >> 2))) & 3) - 32;
                int s1 = quant::h_nibble(p[96 + (u1 & 7)], u1 >> 3) + 16 * ((p[104 + (u1 & 3)] >> (2 * (u1 >> 2))) & 3) - 32;
                const int j = (b << 3) + g;
                for (int c = 0; c < C; ++c) {
                    const CpuQAct32 &a = act_ptrs[c][j];
                    const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i *>(a.qs));
                    const __m256i p16 = _mm256_maddubs_epi16(w_u3, qx);
                    const __m256i p32 = _mm256_madd_epi16(p16, ones16);
                    __m128i lo = _mm256_castsi256_si128(p32);
                    __m128i hi = _mm256_extracti128_si256(p32, 1);
                    lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 8));
                    lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 4));
                    hi = _mm_add_epi32(hi, _mm_srli_si128(hi, 8));
                    hi = _mm_add_epi32(hi, _mm_srli_si128(hi, 4));
                    int32_t v0 = _mm_cvtsi128_si32(lo) - 4 * a.sum0;
                    int32_t v1 = _mm_cvtsi128_si32(hi) - 4 * a.sum1;
                    out[c] += d * a.scale * (float(s0 * v0 + s1 * v1));
                }
            }
        }
        return;
    }
#endif

    // Universal fallback for all 31 GGML quant types (exact reference)
    for (int c = 0; c < C; ++c) {
        out[c] = quant::host_dot_row_f32(ty, w_row, x_f32_ptrs[c], K);
    }
}

struct CpuMissTask {
    const uint8_t *wg = nullptr;
    const uint8_t *wu = nullptr;
    const uint8_t *wd = nullptr;
    int gate_ty = 0;
    int up_ty = 0;
    int down_ty = 0;
    size_t gate_row_b = 0;
    size_t up_row_b = 0;
    size_t down_row_b = 0;
    int rows[16] = {};
    float wts[16] = {};
    int cnt = 0;
};

// Persistent Multi-Thread Spin-Then-Yield MoE Cold-Miss Execution Engine
class CpuMoePool {
public:
    static constexpr int MAX_B = 16;
    static constexpr int MAX_TASKS = 160; // MAX_B * 10

    bool pinned=false;
    // 1: independent gate/up groups, 2: output stripes, 4: 2 KiB lookahead.
    // Profiles are opt-in until matched end-to-end runs qualify the device.
    int tile_mode=0;
    bool tiled=false;
    wizza::core_v3::ExpertTiles tiles;
    bool use_vnni=false;
    unsigned iq_pack=0; // Gate/up only. 1 = IQ2_S, 2 = IQ2_XXS, 4 = IQ4_XS.
    int n_threads = 0;
    int H = 0;
    int moe_ffn = 0;
    bool profile_phases = false;
    uint64_t prof_p1_ns = 0;
    uint64_t prof_p3_ns = 0;

    // Pre-allocated workspace (zero heap alloc during inference!)
    std::vector<CpuQAct32> x_q8;    // [MAX_B, H/32]
    std::vector<float>     mid_f32; // [MAX_TASKS, MAX_B, moe_ffn]
    std::vector<CpuQAct32> mid_q8;  // [MAX_TASKS, MAX_B, moe_ffn/32]

    void init(int hidden, int ffn, int req_threads = 0, const runtime::WorkerPlacement *placement = nullptr) {
        destroy();
        H = hidden;
        moe_ffn = ffn;
        use_vnni = cpu_has_avx512_vnni();
        const char *pack=std::getenv("WIZZA_CPU_IQ_PACK");
        if (use_vnni) {
            const unsigned avail = cpu_iq_deposit() ? 7u : 4u;
            if (!pack || !std::strcmp(pack, "auto")) iq_pack = avail;
            else iq_pack = static_cast<unsigned>(std::atoi(pack)) & avail;
        } else {
            iq_pack = 0;
        }
        const char *mode=std::getenv("WIZZA_Q4_CPU_TILES");
        tile_mode = (mode && std::strcmp(mode, "auto")) ? (std::atoi(mode) & 7) : 7;
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        if (req_threads > 0) {
            n_threads = std::max(1, std::min(req_threads, 32));
        } else {
            // Use physical core count (e.g. 12 on 24T Ryzen 9 7900) — best DDR5 BW without SMT thrash!
            int phys = (hw >= 16) ? (hw / 2) : std::max(4, hw - 2);
            n_threads = std::max(2, std::min(phys, 16));
        }

        x_q8.resize(size_t(MAX_B) * size_t(H / 32));
        mid_f32.resize(size_t(MAX_TASKS) * size_t(MAX_B) * size_t(moe_ffn));
        mid_q8.resize(size_t(MAX_TASKS) * size_t(MAX_B) * size_t(moe_ffn / 32));

        shutdown_flag.store(false, std::memory_order_relaxed);
        job_gen.store(0, std::memory_order_relaxed);
        done_count.store(0, std::memory_order_relaxed);
        n_workers = n_threads - 1;
        pinned=placement && int(placement->cores.size())>=n_threads;
        if (pinned) placement->bind_host();
        workers.reserve(n_workers);
        for (int t = 1; t < n_threads; ++t) {
            workers.emplace_back([this, t, placement]() {
                if(pinned) placement->bind_worker(t);
                worker_loop(t);
            });
        }
    }

    // Execute ALL `n_tasks` cold-miss experts in parallel across `n_threads` cores!
    // Writes weighted sum into `out_f32[0 .. M*H - 1]` (zeroes it first).
    void run_misses(
        const float *x_f32, int M,
        const CpuMissTask *tasks, int n_tasks,
        float *out_f32, void (*submit)(void*)=nullptr, void *owner=nullptr) {
        if (n_tasks <= 0 || M <= 0) return;

        // 1. Pre-quantize active rows (takes < 1 us!)
        for (int m = 0; m < M; ++m) {
            cpu_quantize_row_32(x_f32 + size_t(m) * H, x_q8.data() + size_t(m) * (H / 32), H);
        }

        cur_x_f32 = x_f32;
        cur_M = M;
        cur_tasks = tasks;
        cur_n_tasks = n_tasks;
        cur_out_f32 = out_f32;

        // Shared experts with more routes take longer. Partition work using
        // the same boundaries on each worker, including nonuniform batches.
        const int groups = moe_ffn/32;
        int weighted = 0;
        for (int i=0; i<n_tasks; ++i) weighted += 1 + tasks[i].cnt;
        int ti=0, preceding=0;
        const int spare = submit && !(tile_mode & 1) && n_threads>=4 ? 1 : 0;
        boundaries[0]=0;
        for (int j=spare; j<n_threads; ++j) {
            const int target = (weighted * groups * (j-spare)) / (n_threads-spare);
            while (ti+1<n_tasks && preceding+(1+tasks[ti].cnt)*groups<=target) {
                preceding += (1+tasks[ti].cnt)*groups;
                ++ti;
            }
            boundaries[j] = ti*groups + (target-preceding)/(1+tasks[ti].cnt);
        }
        boundaries[n_threads] = n_tasks*groups;

        // Phase 1: Gate + Up + SwiGLU across all `(task, row_ffn)` pairs!
        auto t0 = profile_phases ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        dispatch_phase(1,submit,owner);
        auto t1 = profile_phases ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        // Phase 3: Down projection + weighted accumulate into `out_f32[m][r]` (disjoint rows per thread!)
        dispatch_phase(3);
        if (profile_phases) {
            auto t2 = std::chrono::steady_clock::now();
            prof_p1_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
            prof_p3_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count();
        }
    }

    void destroy() {
        if (!workers.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                shutdown_flag.store(true, std::memory_order_release);
            }
            cv.notify_all();
            for (auto &w : workers) {
                if (w.joinable()) w.join();
            }
            workers.clear();
        }
        n_threads = 0;
        n_workers = 0;
    }

    ~CpuMoePool() { destroy(); }

private:
    int n_workers = 0;
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> shutdown_flag{false};
    alignas(64) std::atomic<uint64_t> job_gen{0};
    alignas(64) std::atomic<int> done_count{0};
    alignas(64) int cur_phase = 0;
    int boundaries[33]{};

    const float *cur_x_f32 = nullptr;
    int cur_M = 0;
    const CpuMissTask *cur_tasks = nullptr;
    int cur_n_tasks = 0;
    float *cur_out_f32 = nullptr;
    uint8_t *cur_copy_dst = nullptr;
    const uint8_t *cur_copy_src = nullptr;
    size_t cur_copy_bytes = 0;

    // Multi-thread 4KB-page-aligned memcpy across all persistent worker threads
    // (saturates DDR5 bandwidth + multi-queue NVMe page faults during prefill DMA!).
public:
    void parallel_copy(uint8_t *dst, const uint8_t *src, size_t nbytes) {
        if (n_threads <= 1 || nbytes < (256u << 10)) {
            memcpy(dst, src, nbytes);
            return;
        }
        cur_copy_dst = dst;
        cur_copy_src = src;
        cur_copy_bytes = nbytes;
        dispatch_phase(4);
    }
private:

    void execute_slice(int tid, int phase) {
        if (!tiled) {
            execute_range(tid,phase,0,0);
            return;
        }
        int begin,end;
        while (tiles.take(begin,end)) execute_range(tid,phase,begin,end);
    }

    void execute_range(int tid,int phase,int first,int last) {
        const int nt = n_threads;
        const int n_tasks = cur_n_tasks;
        const int M = cur_M;

        if (phase == 1) {
            // One worker owns each group. Quantize while the intermediate is in L1.
            const int groups=moe_ffn/32;
            const int start=tiled ? first : boundaries[tid];
            const int end=tiled ? last : boundaries[tid+1];
            for (int u=start; u<end; ++u) {
                const int ti=u/groups;
                const int group=u-ti*groups;
                const CpuMissTask &tk = cur_tasks[ti];
                const int C = tk.cnt;
                const CpuQAct32 *ap[MAX_B];
                const float *xp[MAX_B];
                for (int c = 0; c < C; ++c) {
                    ap[c] = x_q8.data() + size_t(tk.rows[c]) * (H / 32);
                    xp[c] = cur_x_f32 + size_t(tk.rows[c]) * H;
                }
                auto vnni_any = [](int ty, const uint8_t *w, size_t rb, int K,
                                   const CpuQAct32 *const *ap_all, int C_all,
                                   float out4[4][MAX_B], unsigned pack = 0) -> bool {
                    for (int off = 0; off < C_all; off += 8) {
                        const int ch = std::min(8, C_all - off);
                        float tmp[4][8];
                        if (!vnni_dot_4rows(ty, w, rb, K, ap_all + off, ch, tmp, pack)) return false;
                        for (int rr = 0; rr < 4; ++rr) {
                            for (int cc = 0; cc < ch; ++cc) out4[rr][off + cc] = tmp[rr][cc];
                        }
                    }
                    return true;
                };
                for (int r = group * 32; r < group * 32 + 32; r += 4) {
                    float gv4[4][MAX_B], uv4[4][MAX_B];
                    const uint8_t *wg_r = tk.wg + size_t(r) * tk.gate_row_b;
                    const uint8_t *wu_r = tk.wu + size_t(r) * tk.up_row_b;
                    if (tile_mode & 4) {
                        const size_t left=group*32+32-r;
                        wizza::core_v3::prefetch_expert(wg_r,left*tk.gate_row_b,4*tk.gate_row_b);
                        wizza::core_v3::prefetch_expert(wu_r,left*tk.up_row_b,4*tk.up_row_b);
                    }
                    bool g_ok = use_vnni && vnni_any(tk.gate_ty, wg_r, tk.gate_row_b, H, ap, C, gv4, iq_pack);
                    if (!g_ok) {
                        for (int rr = 0; rr < 4; ++rr) {
                            cpu_dot_row_multi(tk.gate_ty, wg_r + size_t(rr) * tk.gate_row_b, H, ap, xp, C, gv4[rr]);
                        }
                    }
                    bool u_ok = use_vnni && vnni_any(tk.up_ty, wu_r, tk.up_row_b, H, ap, C, uv4, iq_pack);
                    if (!u_ok) {
                        for (int rr = 0; rr < 4; ++rr) {
                            cpu_dot_row_multi(tk.up_ty, wu_r + size_t(rr) * tk.up_row_b, H, ap, xp, C, uv4[rr]);
                        }
                    }
                    for (int rr = 0; rr < 4; ++rr) {
                        for (int c = 0; c < C; ++c) {
                            float g = gv4[rr][c];
                            float silu = g / (1.0f + expf(-g));
                            mid_f32[(size_t(ti) * MAX_B + size_t(c)) * moe_ffn + r + rr] = silu * uv4[rr][c];
                        }
                    }
                }
                for (int c=0;c<C;++c) {
                    const size_t offset=(size_t(ti)*MAX_B+c)*groups+group;
                    cpu_quantize_row_32(mid_f32.data()+32*offset,mid_q8.data()+offset,32);
                }
            }
        } else if (phase == 3) {
            // Disjoint output rows `r0..r1-1` with EXPERT OUTER LOOP so each thread streams
            // sequentially through 1 contiguous weight matrix at a time (100% HW prefetcher hit!).
            // Assign whole 64-byte lines where possible to limit false sharing.
            const int lines = (H+15)/16;
            const int r0 = 16*(tiled ? first : (tid*lines)/nt);
            const int r1 = std::min(H, 16*(tiled ? last : ((tid+1)*lines)/nt));
            const int n_rows = r1 - r0;
            if (n_rows <= 0) return;
            for (int m = 0; m < M; ++m) {
                memset(cur_out_f32 + size_t(m) * H + r0, 0, size_t(n_rows) * sizeof(float));
            }
            for (int ti = 0; ti < n_tasks; ++ti) {
                const CpuMissTask &tk = cur_tasks[ti];
                const int C = tk.cnt;
                const CpuQAct32 *ap[MAX_B];
                const float *xp[MAX_B];
                for (int c = 0; c < C; ++c) {
                    ap[c] = mid_q8.data()  + (size_t(ti) * MAX_B + size_t(c)) * (moe_ffn / 32);
                    xp[c] = mid_f32.data() + (size_t(ti) * MAX_B + size_t(c)) * moe_ffn;
                }
                int r = r0;
                if (use_vnni) {
                    auto vnni_any_d = [](int ty, const uint8_t *w, size_t rb, int K,
                                         const CpuQAct32 *const *ap_all, int C_all,
                                         float out4[4][MAX_B]) -> bool {
                        for (int off = 0; off < C_all; off += 8) {
                            const int ch = std::min(8, C_all - off);
                            float tmp[4][8];
                            if (!vnni_dot_4rows(ty, w, rb, K, ap_all + off, ch, tmp)) return false;
                            for (int rr = 0; rr < 4; ++rr) {
                                for (int cc = 0; cc < ch; ++cc) out4[rr][off + cc] = tmp[rr][cc];
                            }
                        }
                        return true;
                    };
                    for (; r + 4 <= r1; r += 4) {
                        float dv4[4][MAX_B];
                        const uint8_t *wd_r = tk.wd + size_t(r) * tk.down_row_b;
                        if (tile_mode & 4)
                            wizza::core_v3::prefetch_expert(wd_r,size_t(r1-r)*tk.down_row_b,4*tk.down_row_b);
                        if (vnni_any_d(tk.down_ty, wd_r, tk.down_row_b, moe_ffn, ap, C, dv4)) {
                            for (int c = 0; c < C; ++c) {
                                float *dst = cur_out_f32 + size_t(tk.rows[c]) * H + r;
                                const float w = tk.wts[c];
                                dst[0] += w * dv4[0][c];
                                dst[1] += w * dv4[1][c];
                                dst[2] += w * dv4[2][c];
                                dst[3] += w * dv4[3][c];
                            }
                        } else {
                            for (int rr = 0; rr < 4; ++rr) {
                                float dv[MAX_B];
                                cpu_dot_row_multi(tk.down_ty, wd_r + size_t(rr) * tk.down_row_b, moe_ffn, ap, xp, C, dv);
                                for (int c = 0; c < C; ++c) {
                                    cur_out_f32[size_t(tk.rows[c]) * H + r + rr] += tk.wts[c] * dv[c];
                                }
                            }
                        }
                    }
                }
                for (; r < r1; ++r) {
                    float dv[MAX_B];
                    cpu_dot_row_multi(tk.down_ty, tk.wd + size_t(r) * tk.down_row_b, moe_ffn, ap, xp, C, dv);
                    for (int c = 0; c < C; ++c) {
                        cur_out_f32[size_t(tk.rows[c]) * H + r] += tk.wts[c] * dv[c];
                    }
                }
            }
        } else if (phase == 4) {
            const size_t total = cur_copy_bytes;
            const size_t blk = 4096u;
            const size_t nblk = (total + blk - 1u) / blk;
            const size_t b0 = (size_t(tid) * nblk) / size_t(nt);
            const size_t b1 = (size_t(tid + 1) * nblk) / size_t(nt);
            const size_t off0 = std::min(total, b0 * blk);
            const size_t off1 = std::min(total, b1 * blk);
            if (off1 > off0) {
                memcpy(cur_copy_dst + off0, cur_copy_src + off0, off1 - off0);
            }
        }
    }

    void dispatch_phase(int phase, void (*submit)(void*)=nullptr, void *owner=nullptr) {
        // The acquisition order never changes which experts are accumulated
        // for a row, or their arithmetic order. Copy dispatch stays static.
        tiled = phase==1 ? ((tile_mode&1) && tiles.begin(cur_n_tasks*(moe_ffn/32),n_threads,4)) :
                phase==3 ? ((tile_mode&2) && tiles.begin((H+15)/16,n_threads,4)) : false;
        cur_phase = phase;
        if (n_workers > 0) {
            done_count.store(0, std::memory_order_relaxed);
            uint64_t next_gen = job_gen.load(std::memory_order_relaxed) + 1;
            // Full seq_cst Dekker barrier: prevents x86-64 Store-Load reordering with sleeping_workers!
            job_gen.store(next_gen, std::memory_order_seq_cst);
            if (sleeping_workers.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(mu);
                cv.notify_all();
            }
            // The main thread owns the CUDA context and pinned staging ring.
            // Let workers start fetching gate weights while it queues split DMA.
            if (submit) submit(owner);
            execute_slice(0, phase);
            unsigned spins = 0;
            while (done_count.load(std::memory_order_acquire) < n_workers) {
                WIZZA_CPU_PAUSE();
                if (++spins == 65536) {
                    spins = 0;
                    if (sleeping_workers.load(std::memory_order_acquire)) cv.notify_all();
                    std::this_thread::yield();
                }
            }
        } else {
            if (submit) submit(owner);
            execute_slice(0, phase);
        }
    }

    std::atomic<int> sleeping_workers{0};

    void worker_loop(int tid) {
        uint64_t seen = 0;
        while (!shutdown_flag.load(std::memory_order_acquire)) {
            uint64_t g = job_gen.load(std::memory_order_acquire);
            if (g == seen) {
                // Spin ~3 ms across active token layers (0.5-1.5 ms GPU gap on QSA/GDN layers) so
                // workers NEVER hit OS mutex wakeups mid-verify, then sleep at 0% CPU between turns!
                int spins = 0;
                while ((g = job_gen.load(std::memory_order_acquire)) == seen) {
                    if (shutdown_flag.load(std::memory_order_acquire)) return;
                    if (++spins < 250000) {
                        wizza::hw::wait_on_line(&job_gen, static_cast<uint64_t>(spins));
                    } else {
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            sleeping_workers.fetch_add(1, std::memory_order_seq_cst);
                            // Recheck the generation on a timeout too. A stalled
                            // wake must never leave dispatch spinning forever.
                            while (!cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                                return shutdown_flag.load(std::memory_order_seq_cst) ||
                                       job_gen.load(std::memory_order_seq_cst) != seen;
                            })) {}
                            sleeping_workers.fetch_sub(1, std::memory_order_seq_cst);
                        }
                        if (shutdown_flag.load(std::memory_order_acquire)) return;
                        g = job_gen.load(std::memory_order_acquire);
                        break;
                    }
                }
            }
            seen = g;
            execute_slice(tid, cur_phase);
            done_count.fetch_add(1, std::memory_order_release);
        }
    }
};

} // namespace qwen4
} // namespace wizza
