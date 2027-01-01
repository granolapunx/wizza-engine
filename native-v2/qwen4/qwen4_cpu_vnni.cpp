// Wizza Native Qwen4 / Flash Next — 4-Row Tiled 512-bit AVX-512 VNNI CPU MoE Kernels
// Compiled ONLY as a separate host translation unit with AVX-512 + VNNI + F16C enabled.
// Runtime-gated by CPUID Leaf 7 (AVX512F, BW, VL, DQ, VNNI) + Leaf 1 (F16C, OSXSAVE) + XCR0 ZMM check.
// Preserves exact IEEE-754 float accumulation order (0-ULP bit-for-bit match with AVX2 reference!).
// 100% Wizza-authored. Zero Strata, zero llama.cpp.

#include "qwen4_cpu_vnni.hpp"

#include <cstdlib>
#include <cstring>
#include <math.h>
#include <stdint.h>

#if defined(__x86_64__) || defined(_M_X64)

#if defined(_MSC_VER)
#include <intrin.h>
#include <immintrin.h>
#else
#include <cpuid.h>
#include <immintrin.h>
#endif

// Upstream ggml numerical IQ tables (host-only plain arrays)
namespace wizza {
namespace quant {
namespace vnni_tbl {
#undef WIZZA_GGUF_QUAL
#define WIZZA_GGUF_QUAL
#include "../runtime/third_party/ggml/gguf_tables.cuh"
#undef WIZZA_GGUF_QUAL
} // namespace vnni_tbl
} // namespace quant
} // namespace wizza

namespace wizza {
namespace qwen4 {

// Exact mirror of CpuQAct32 (64-byte cache-line aligned)
struct alignas(32) CpuQAct32 {
    int8_t  qs[32];
    float   scale;
    int32_t sum0;
    int32_t sum1;
    int32_t sum_all;
};
static_assert(sizeof(CpuQAct32) == 64, "CpuQAct32 layout mismatch");

static inline uint16_t v_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}
static inline uint32_t v_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}
static inline uint64_t v_u64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}
static inline unsigned v_sign7(unsigned s) {
    s &= 127u;
    unsigned x = s;
    x ^= x >> 4; x ^= x >> 2; x ^= x >> 1;
    return s | ((x & 1u) << 7);
}
static constexpr uint8_t kSign7[128] = {
    0x00,0x81,0x82,0x03,0x84,0x05,0x06,0x87,0x88,0x09,0x0a,0x8b,0x0c,0x8d,0x8e,0x0f,
    0x90,0x11,0x12,0x93,0x14,0x95,0x96,0x17,0x18,0x99,0x9a,0x1b,0x9c,0x1d,0x1e,0x9f,
    0xa0,0x21,0x22,0xa3,0x24,0xa5,0xa6,0x27,0x28,0xa9,0xaa,0x2b,0xac,0x2d,0x2e,0xaf,
    0x30,0xb1,0xb2,0x33,0xb4,0x35,0x36,0xb7,0xb8,0x39,0x3a,0xbb,0x3c,0xbd,0xbe,0x3f,
    0xc0,0x41,0x42,0xc3,0x44,0xc5,0xc6,0x47,0x48,0xc9,0xca,0x4b,0xcc,0x4d,0x4e,0xcf,
    0x50,0xd1,0xd2,0x53,0xd4,0x55,0x56,0xd7,0xd8,0x59,0x5a,0xdb,0x5c,0xdd,0xde,0x5f,
    0x60,0xe1,0xe2,0x63,0xe4,0x65,0x66,0xe7,0xe8,0x69,0x6a,0xeb,0x6c,0xed,0xee,0x6f,
    0xf0,0x71,0x72,0xf3,0x74,0xf5,0xf6,0x77,0x78,0xf9,0xfa,0x7b,0xfc,0x7d,0x7e,0xff,
};
static inline uint32_t v_expand_sign4(unsigned meta) {
    return uint32_t(kSign7[meta & 127u])
         | (uint32_t(kSign7[(meta >> 7) & 127u]) << 8)
         | (uint32_t(kSign7[(meta >> 14) & 127u]) << 16)
         | (uint32_t(kSign7[(meta >> 21) & 127u]) << 24);
}
static inline void v_scale_min_k4(int g, const uint8_t *s, uint8_t *a, uint8_t *b) {
    int lane = g & 3;
    unsigned lo = s[lane], hi = s[4 + lane], both = s[8 + lane];
    *a = (g < 4) ? (lo & 63) : ((both & 15) | ((lo >> 6) << 4));
    *b = (g < 4) ? (hi & 63) : ((both >> 4) | ((hi >> 6) << 4));
}

static inline void v_unpack_k4_scales16(const uint8_t *s, uint8_t sc[8], uint8_t mn[8]) {
    uint32_t utmp[4];
    memcpy(utmp, s, 12);
    utmp[3] = ((utmp[2] >> 4) & 0x0F0F0F0Fu) | (((utmp[1] >> 6) & 0x03030303u) << 4);
    const uint32_t uaux = utmp[1] & 0x3F3F3F3Fu;
    utmp[1] = (utmp[2] & 0x0F0F0F0Fu) | (((utmp[0] >> 6) & 0x03030303u) << 4);
    utmp[2] = uaux;
    utmp[0] &= 0x3F3F3F3Fu;
    memcpy(sc, &utmp[0], 8);
    memcpy(mn, &utmp[2], 8);
}

static bool cpu_has_avx512_vbmi() {
    static const bool ok = []() {
        int info7[4] = {};
#if defined(_MSC_VER)
        __cpuidex(info7, 7, 0);
#else
        __cpuid_count(7, 0, info7[0], info7[1], info7[2], info7[3]);
#endif
        return ((info7[2] >> 1) & 1) != 0;
    }();
    return ok;
}

static bool probe_avx512_vnni() {
    if (const char *ev = std::getenv("WIZZA_CPU_ISA")) {
        if (strcmp(ev, "avx2") == 0 || strcmp(ev, "AVX2") == 0 || strcmp(ev, "scalar") == 0) {
            return false;
        }
    }
    int info1[4] = {}, info7[4] = {};
#if defined(_MSC_VER)
    __cpuidex(info1, 1, 0);
    __cpuidex(info7, 7, 0);
#else
    __cpuid_count(1, 0, info1[0], info1[1], info1[2], info1[3]);
    __cpuid_count(7, 0, info7[0], info7[1], info7[2], info7[3]);
#endif
    const bool osxsave = ((info1[2] >> 27) & 1) != 0;
    const bool f16c    = ((info1[2] >> 29) & 1) != 0;
    if (!osxsave || !f16c) return false;
#if defined(_MSC_VER)
    const uint64_t xcr0 = _xgetbv(0);
#else
    uint32_t eax = 0, edx = 0;
    asm volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    const uint64_t xcr0 = (uint64_t(edx) << 32) | eax;
#endif
    // XCR0 must save XMM(1), YMM(2), opmask(5), ZMM_Hi256(6), Hi16_ZMM(7) -> 0xE6
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) return false;
    const bool avx512f    = ((info7[1] >> 16) & 1) != 0;
    const bool avx512dq   = ((info7[1] >> 17) & 1) != 0;
    const bool avx512bw   = ((info7[1] >> 30) & 1) != 0;
    const bool avx512vl   = ((info7[1] >> 31) & 1) != 0;
    const bool avx512vnni = ((info7[2] >> 11) & 1) != 0;
    return avx512f && avx512dq && avx512bw && avx512vl && avx512vnni;
}

bool cpu_has_avx512_vnni() {
    static const bool ok = probe_avx512_vnni();
    return ok;
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)

// The AVX-512 TU may run on a VM without BMI2. Gate the specialized
// path separately, without requiring the whole binary to target BMI2.
bool cpu_iq_deposit() {
    static const bool ok=[] {
        int x[4]={};
#if defined(_MSC_VER)
        __cpuidex(x,7,0);
#else
        __cpuid_count(7,0,x[0],x[1],x[2],x[3]);
#endif
        return (x[1] & (1<<8)) != 0;
    }();
    return ok;
}

static inline uint64_t v_deposit(uint64_t x,uint64_t mask) {
#if defined(_MSC_VER)
    return _pdep_u64(x,mask);
#else
    uint64_t out;
    __asm__("pdep %2, %1, %0" : "=r"(out) : "r"(x), "r"(mask));
    return out;
#endif
}

static inline float v_half(const uint8_t *p) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(v_u16(p))));
}

// Convert 4 fp16 values from 4 row pointers into a single __m128 in 1 F16C op!
static inline __m128 v_half4(const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const uint8_t *p3) {
    uint64_t packed = uint64_t(v_u16(p0))
                    | (uint64_t(v_u16(p1)) << 16)
                    | (uint64_t(v_u16(p2)) << 32)
                    | (uint64_t(v_u16(p3)) << 48);
    return _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(packed)));
}

// Zero-STLF register builder: 8x 64-bit table loads -> one 512-bit ZMM without any stack store!
static inline __m512i v_load8_u64(
    const uint64_t *p0, const uint64_t *p1, const uint64_t *p2, const uint64_t *p3,
    const uint64_t *p4, const uint64_t *p5, const uint64_t *p6, const uint64_t *p7) {
    __m128i q0 = _mm_unpacklo_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p0)),
                                    _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p1)));
    __m128i q1 = _mm_unpacklo_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p2)),
                                    _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p3)));
    __m128i q2 = _mm_unpacklo_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p4)),
                                    _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p5)));
    __m128i q3 = _mm_unpacklo_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p6)),
                                    _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p7)));
    __m256i y0 = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), q1, 1);
    __m256i y1 = _mm256_inserti128_si256(_mm256_castsi128_si256(q2), q3, 1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(y0), y1, 1);
}

// Zero-STLF 4x uint8 -> __m128i (4x int32) in 2 instructions!
static inline __m128i v_pack4_u8_i32(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
    uint32_t u = uint32_t(b0) | (uint32_t(b1) << 8) | (uint32_t(b2) << 16) | (uint32_t(b3) << 24);
    return _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(u)));
}

// Zero-STLF 4x int8 -> __m128i (4x int32) in 2 instructions!
static inline __m128i v_pack4_s8_i32(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
    uint32_t u = uint32_t(uint8_t(b0)) | (uint32_t(uint8_t(b1)) << 8) |
                 (uint32_t(uint8_t(b2)) << 16) | (uint32_t(uint8_t(b3)) << 24);
    return _mm_cvtepi8_epi32(_mm_cvtsi32_si128(static_cast<int>(u)));
}

// Load 64 int8 activations (a0.qs[0..31], a1.qs[0..31]) into one 512-bit ZMM register.
static inline __m512i v_load_x64(const CpuQAct32 &a0, const CpuQAct32 &a1) {
    __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(a0.qs));
    __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(a1.qs));
    return _mm512_inserti64x4(_mm512_castsi256_si512(x0), x1, 1);
}

// 6-instruction 4-row parallel horizontal sum of four 512-bit DPBUSD outputs!
// Input: d0, d1, d2, d3 each holding 16 x int32 = [g0_lo(4), g0_hi(4), g1_lo(4), g1_hi(4)].
// Output: 512-bit register whose 4x128-bit lanes are:
//   lane 0: [row0..3 sum of g0 elems  0..15]
//   lane 1: [row0..3 sum of g0 elems 16..31]
//   lane 2: [row0..3 sum of g1 elems  0..15]
//   lane 3: [row0..3 sum of g1 elems 16..31]
static inline __m512i v_hsum16_4rows(__m512i d0, __m512i d1, __m512i d2, __m512i d3) {
    __m512i t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(d0, d1), _mm512_unpackhi_epi32(d0, d1));
    __m512i t1 = _mm512_add_epi32(_mm512_unpacklo_epi32(d2, d3), _mm512_unpackhi_epi32(d2, d3));
    return _mm512_add_epi32(_mm512_unpacklo_epi64(t0, t1), _mm512_unpackhi_epi64(t0, t1));
}

// Extract the 4x128-bit lanes of v_hsum16_4rows as two 32-element sums [row0..3 for g0] and [row0..3 for g1].
static inline void v_hsum32_4rows(__m512i d0, __m512i d1, __m512i d2, __m512i d3, __m128i &v_g0, __m128i &v_g1) {
    __m512i s16 = v_hsum16_4rows(d0, d1, d2, d3);
    __m256i lo = _mm512_castsi512_si256(s16);
    __m256i hi = _mm512_extracti64x4_epi64(s16, 1);
    v_g0 = _mm_add_epi32(_mm256_castsi256_si128(lo), _mm256_extracti128_si256(lo, 1));
    v_g1 = _mm_add_epi32(_mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1));
}

// Store 4-row x C-token __m128 accumulators into out4[4][8]
template <int Lanes>
static inline void v_store_out4(const __m128 *acc, int C, float out4[4][8]) {
    const int n = Lanes ? Lanes : C;
    alignas(16) float tmp[4];
    for (int c = 0; c < n; ++c) {
        _mm_store_ps(tmp, acc[c]);
        out4[0][c] = tmp[0];
        out4[1][c] = tmp[1];
        out4[2][c] = tmp[2];
        out4[3][c] = tmp[3];
    }
}

// Precomputed IQ1_M 8-byte magnitude + 8-bit sign mask LUT (36 KB total, fits in L1D!)
struct Iq1mLut {
    uint64_t mag[2][2048];
    uint8_t  sgn[2][2048];
    Iq1mLut() {
        for (int pol = 0; pol < 2; ++pol) {
            const int delta = pol ? -1 : 1;
            for (int code = 0; code < 2048; ++code) {
                const uint64_t g = quant::vnni_tbl::iq1s_grid[code];
                uint64_t m = 0;
                uint8_t  s = 0;
                for (int k = 0; k < 8; ++k) {
                    int val = 8 * int(int8_t(g >> (8 * k))) + delta;
                    if (val < 0) {
                        s |= uint8_t(1u << k);
                        val = -val;
                    }
                    m |= uint64_t(uint8_t(val)) << (8 * k);
                }
                mag[pol][code] = m;
                sgn[pol][code] = s;
            }
        }
    }
};
static const Iq1mLut g_iq1m_lut;

// IQ2_XS uses compact 4 KiB L1D-resident iq2xs_grid + 128 B kSign7 directly (no 576 KiB LUT thrash).

// ============================================================================
// 1. Q2_0 (type 42) — 48/48 Flash Next Down Layers (18B per 64 elems)
// ============================================================================
template <int Lanes>
static void vnni_q2_0_4rows(
    const uint8_t *w_base, size_t row_b, int K,
    const CpuQAct32 *const *act_ptrs, int C, float out4[4][8]) {
    const int n = Lanes ? Lanes : C;
    const int nb = K >> 6;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i mask_0f = _mm512_set1_epi32(0x000F000F);
    const __m512i mask_03 = _mm512_set1_epi32(0x03030303);
    const bool use_vbmi =
#if defined(_MSC_VER) || defined(__AVX512VBMI__)
        cpu_has_avx512_vbmi();
#else
        false;
#endif
    // VPMULTISHIFTQB bit offsets for unpacking 16 bytes -> 64 2-bit values (8 lanes x 8 bytes):
    // Each 64-bit lane takes 16 bits (2 bytes) of qs -> shifts 0,2,4,6,8,10,12,14!
    const __m512i vbmi_shifts = _mm512_set1_epi64(0x0E0C0A0806040200LL);
    const __m512i vbmi_perm = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);

    const uint8_t *r0 = w_base;
    const uint8_t *r1 = w_base + row_b;
    const uint8_t *r2 = w_base + row_b * 2;
    const uint8_t *r3 = w_base + row_b * 3;

    __m128 acc[Lanes ? Lanes : 8];
    for (int c = 0; c < n; ++c) acc[c] = _mm_setzero_ps();

    auto unpack64 = [&](const uint8_t *p) -> __m512i {
#if defined(_MSC_VER) || defined(__AVX512VBMI__)
        if (use_vbmi) {
            // Broadcast each 16-bit word of qs[0..15] into its own 64-bit lane, then 1x VPMULTISHIFTQB!
            __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 2));
            __m512i w16 = _mm512_cvtepu16_epi64(raw16);
            (void)vbmi_perm;
            return _mm512_and_si512(_mm512_multishift_epi64_epi8(vbmi_shifts, w16), mask_03);
        }
#endif
        (void)use_vbmi; (void)vbmi_shifts; (void)vbmi_perm;
        __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 2)));
        __m512i pairs = _mm512_and_si512(_mm512_or_si512(v, _mm512_slli_epi32(v, 12)), mask_0f);
        return _mm512_and_si512(_mm512_or_si512(pairs, _mm512_slli_epi32(pairs, 6)), mask_03);
    };

    for (int b = 0; b < nb; ++b) {
        const size_t off = size_t(b) * 18u;
        const uint8_t *p0 = r0 + off;
        const uint8_t *p1 = r1 + off;
        const uint8_t *p2 = r2 + off;
        const uint8_t *p3 = r3 + off;
        if (b + 16 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 288), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 288), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 288), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 288), _MM_HINT_T0);
        }
        if (b + 4 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 72), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 72), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 72), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 72), _MM_HINT_T0);
        }

        const __m128 vd = v_half4(p0, p1, p2, p3);
        const __m512i w0 = unpack64(p0);
        const __m512i w1 = unpack64(p1);
        const __m512i w2 = unpack64(p2);
        const __m512i w3 = unpack64(p3);

        const int j0 = b << 1;
        const int j1 = j0 + 1;
        for (int c = 0; c < n; ++c) {
            const CpuQAct32 &a0 = act_ptrs[c][j0];
            const CpuQAct32 &a1 = act_ptrs[c][j1];
            const __m512i x64 = v_load_x64(a0, a1);
            __m512i d0 = _mm512_dpbusd_epi32(zero, w0, x64);
            __m512i d1 = _mm512_dpbusd_epi32(zero, w1, x64);
            __m512i d2 = _mm512_dpbusd_epi32(zero, w2, x64);
            __m512i d3 = _mm512_dpbusd_epi32(zero, w3, x64);
            __m128i vg0, vg1;
            v_hsum32_4rows(d0, d1, d2, d3, vg0, vg1);
            __m128 f0 = _mm_cvtepi32_ps(_mm_sub_epi32(vg0, _mm_set1_epi32(a0.sum_all)));
            __m128 f1 = _mm_cvtepi32_ps(_mm_sub_epi32(vg1, _mm_set1_epi32(a1.sum_all)));
            __m128 s = _mm_fmadd_ps(_mm_set1_ps(a1.scale), f1, _mm_mul_ps(_mm_set1_ps(a0.scale), f0));
            acc[c] = _mm_fmadd_ps(vd, s, acc[c]);
        }
    }
    v_store_out4<Lanes>(acc, C, out4);
}

// ============================================================================
// 2. IQ2_S (type 22) — 34/48 Flash Next Gate+Up Layers (82B per 256 elems)
// ============================================================================
template <int Lanes, bool Packed=false>
static void vnni_iq2_s_4rows(
    const uint8_t *w_base, size_t row_b, int K,
    const CpuQAct32 *const *act_ptrs, int C, float out4[4][8]) {
    const int n = Lanes ? Lanes : C;
    const int nb = K >> 8;
    const __m512i zero = _mm512_setzero_si512();
    const __m128 quarter = _mm_set1_ps(0.25f);
    const __m128 half_v  = _mm_set1_ps(0.5f);
    const __m128i mask15 = _mm_set1_epi32(15);
    const uint64_t *tbl  = quant::vnni_tbl::iq2s_grid;

    const uint8_t *r0 = w_base;
    const uint8_t *r1 = w_base + row_b;
    const uint8_t *r2 = w_base + row_b * 2;
    const uint8_t *r3 = w_base + row_b * 3;

    __m128 acc[Lanes ? Lanes : 8];
    for (int c = 0; c < n; ++c) acc[c] = _mm_setzero_ps();

    auto load_grid64 = [&](const uint8_t *p, int g) -> __m512i {
        const uint8_t *lo = p + 2 + 4 * g;
        if (Packed) {
            // Place each 2-bit bank above its 8-bit code. Two scalar packs
            // avoid microcoded vector gathers on the compact 8 KiB grid.
            const uint64_t lower = v_deposit(v_u32(lo),0x00ff00ff00ff00ffULL) |
                                   v_deposit(p[66+g],0x0300030003000300ULL);
            const uint64_t upper = v_deposit(v_u32(lo+4),0x00ff00ff00ff00ffULL) |
                                   v_deposit(p[67+g],0x0300030003000300ULL);
            return v_load8_u64(tbl+uint16_t(lower),tbl+uint16_t(lower>>16),
                tbl+uint16_t(lower>>32),tbl+(lower>>48),tbl+uint16_t(upper),
                tbl+uint16_t(upper>>16),tbl+uint16_t(upper>>32),tbl+(upper>>48));
        } else {
            const unsigned h0 = p[66 + g];
            const unsigned h1 = p[66 + g + 1];
            return v_load8_u64(
                tbl + (lo[0] + ((h0 << 8) & 768u)),
                tbl + (lo[1] + ((h0 << 6) & 768u)),
                tbl + (lo[2] + ((h0 << 4) & 768u)),
                tbl + (lo[3] + ((h0 << 2) & 768u)),
                tbl + (lo[4] + ((h1 << 8) & 768u)),
                tbl + (lo[5] + ((h1 << 6) & 768u)),
                tbl + (lo[6] + ((h1 << 4) & 768u)),
                tbl + (lo[7] + ((h1 << 2) & 768u)));
        }
    };

    for (int b = 0; b < nb; ++b) {
        const size_t off = size_t(b) * 82u;
        const uint8_t *p0 = r0 + off;
        const uint8_t *p1 = r1 + off;
        const uint8_t *p2 = r2 + off;
        const uint8_t *p3 = r3 + off;
        if (b + 8 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 656), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 656), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 656), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 656), _MM_HINT_T0);
        }
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 82), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 82), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 82), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 82), _MM_HINT_T0);
        }
        const __m128 vd = _mm_mul_ps(v_half4(p0, p1, p2, p3), quarter);

        for (int g = 0; g < 8; g += 2) {
            const __m512i w0 = load_grid64(p0, g);
            const __m512i w1 = load_grid64(p1, g);
            const __m512i w2 = load_grid64(p2, g);
            const __m512i w3 = load_grid64(p3, g);

            const __mmask64 m0 = static_cast<__mmask64>(v_u64(p0 + 34 + 4 * g));
            const __mmask64 m1 = static_cast<__mmask64>(v_u64(p1 + 34 + 4 * g));
            const __mmask64 m2 = static_cast<__mmask64>(v_u64(p2 + 34 + 4 * g));
            const __mmask64 m3 = static_cast<__mmask64>(v_u64(p3 + 34 + 4 * g));

            const __m128i vi0 = v_pack4_u8_i32(p0[74 + g], p1[74 + g], p2[74 + g], p3[74 + g]);
            const __m128i vi1 = v_pack4_u8_i32(p0[75 + g], p1[75 + g], p2[75 + g], p3[75 + g]);
            const __m128 sc0_g0 = _mm_mul_ps(vd, _mm_add_ps(half_v, _mm_cvtepi32_ps(_mm_and_si128(vi0, mask15))));
            const __m128 sc1_g0 = _mm_mul_ps(vd, _mm_add_ps(half_v, _mm_cvtepi32_ps(_mm_srli_epi32(vi0, 4))));
            const __m128 sc0_g1 = _mm_mul_ps(vd, _mm_add_ps(half_v, _mm_cvtepi32_ps(_mm_and_si128(vi1, mask15))));
            const __m128 sc1_g1 = _mm_mul_ps(vd, _mm_add_ps(half_v, _mm_cvtepi32_ps(_mm_srli_epi32(vi1, 4))));

            const int j0 = (b << 3) + g;
            const int j1 = j0 + 1;
            for (int c = 0; c < n; ++c) {
                const CpuQAct32 &a0 = act_ptrs[c][j0];
                const CpuQAct32 &a1 = act_ptrs[c][j1];
                const __m512i x64 = v_load_x64(a0, a1);
                const __m512i neg_x64 = _mm512_sub_epi8(zero, x64);
                __m512i d0 = _mm512_dpbusd_epi32(zero, w0, _mm512_mask_mov_epi8(x64, m0, neg_x64));
                __m512i d1 = _mm512_dpbusd_epi32(zero, w1, _mm512_mask_mov_epi8(x64, m1, neg_x64));
                __m512i d2 = _mm512_dpbusd_epi32(zero, w2, _mm512_mask_mov_epi8(x64, m2, neg_x64));
                __m512i d3 = _mm512_dpbusd_epi32(zero, w3, _mm512_mask_mov_epi8(x64, m3, neg_x64));
                __m512 fs = _mm512_cvtepi32_ps(v_hsum16_4rows(d0, d1, d2, d3));
                __m256 flo = _mm512_castps512_ps256(fs);
                __m256 fhi = _mm512_extractf32x8_ps(fs, 1);
                __m128 p_g0 = _mm_fmadd_ps(sc1_g0, _mm256_extractf128_ps(flo, 1),
                                           _mm_mul_ps(sc0_g0, _mm256_castps256_ps128(flo)));
                acc[c] = _mm_fmadd_ps(_mm_set1_ps(a0.scale), p_g0, acc[c]);
                __m128 p_g1 = _mm_fmadd_ps(sc1_g1, _mm256_extractf128_ps(fhi, 1),
                                           _mm_mul_ps(sc0_g1, _mm256_castps256_ps128(fhi)));
                acc[c] = _mm_fmadd_ps(_mm_set1_ps(a1.scale), p_g1, acc[c]);
            }
        }
    }
    v_store_out4<Lanes>(acc, C, out4);
}

// ============================================================================
// 3. IQ2_XXS (type 16) — 11/48 Flash Next Gate+Up Layers (66B per 256 elems)
// ============================================================================
template <int Lanes, bool Packed=false>
static void vnni_iq2_xxs_4rows(
    const uint8_t *w_base, size_t row_b, int K,
    const CpuQAct32 *const *act_ptrs, int C, float out4[4][8]) {
    const int n = Lanes ? Lanes : C;
    const int nb = K >> 8;
    const __m512i zero = _mm512_setzero_si512();
    const __m128 quarter = _mm_set1_ps(0.25f);
    const __m128 half_v  = _mm_set1_ps(0.5f);
    const uint64_t *tbl  = quant::vnni_tbl::iq2xxs_grid;

    const uint8_t *r0 = w_base;
    const uint8_t *r1 = w_base + row_b;
    const uint8_t *r2 = w_base + row_b * 2;
    const uint8_t *r3 = w_base + row_b * 3;

    __m128 acc[Lanes ? Lanes : 8];
    for (int c = 0; c < n; ++c) acc[c] = _mm_setzero_ps();

    auto load_row_2g = [&](const uint8_t *p, int g, __m512i &w, __mmask64 &m, unsigned &s0, unsigned &s1) {
        const uint8_t *q0 = p + 2 + 8 * g;
        const uint8_t *q1 = q0 + 8;
        const uint32_t meta0 = v_u32(q0 + 4);
        const uint32_t meta1 = v_u32(q1 + 4);
        s0 = meta0 >> 28;
        s1 = meta1 >> 28;
        w = v_load8_u64(tbl + q0[0], tbl + q0[1], tbl + q0[2], tbl + q0[3],
                        tbl + q1[0], tbl + q1[1], tbl + q1[2], tbl + q1[3]);
        if (Packed) {
            uint64_t codes = (uint64_t(meta1)<<28) | (meta0 & 0x0fffffffU);
            uint64_t bits = v_deposit(codes,0x7f7f7f7f7f7f7f7fULL);
            // Bit 7 starts clear, so XOR folding does not cross byte boundaries.
            uint64_t parity = bits ^ (bits<<4);
            parity ^= parity<<2;
            parity ^= parity<<1;
            m = static_cast<__mmask64>(bits | ((parity<<1)&0x8080808080808080ULL));
        } else {
            uint64_t sm = uint64_t(v_expand_sign4(meta0)) | (uint64_t(v_expand_sign4(meta1)) << 32);
            m = static_cast<__mmask64>(sm);
        }
    };

    for (int b = 0; b < nb; ++b) {
        const size_t off = size_t(b) * 66u;
        const uint8_t *p0 = r0 + off;
        const uint8_t *p1 = r1 + off;
        const uint8_t *p2 = r2 + off;
        const uint8_t *p3 = r3 + off;
        if (b + 8 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 528), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 528), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 528), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 528), _MM_HINT_T0);
        }
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 66), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 66), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 66), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 66), _MM_HINT_T0);
        }
        const __m128 vd = _mm_mul_ps(v_half4(p0, p1, p2, p3), quarter);

        for (int g = 0; g < 8; g += 2) {
            __m512i w0, w1, w2, w3;
            __mmask64 m0, m1, m2, m3;
            unsigned s00, s01, s10, s11, s20, s21, s30, s31;
            load_row_2g(p0, g, w0, m0, s00, s01);
            load_row_2g(p1, g, w1, m1, s10, s11);
            load_row_2g(p2, g, w2, m2, s20, s21);
            load_row_2g(p3, g, w3, m3, s30, s31);

            const __m128 sc_g0 = _mm_mul_ps(vd, _mm_add_ps(half_v, _mm_cvtepi32_ps(v_pack4_u8_i32(uint8_t(s00), uint8_t(s10), uint8_t(s20), uint8_t(s30)))));
            const __m128 sc_g1 = _mm_mul_ps(vd, _mm_add_ps(half_v, _mm_cvtepi32_ps(v_pack4_u8_i32(uint8_t(s01), uint8_t(s11), uint8_t(s21), uint8_t(s31)))));

            const int j0 = (b << 3) + g;
            const int j1 = j0 + 1;
            for (int c = 0; c < n; ++c) {
                const CpuQAct32 &a0 = act_ptrs[c][j0];
                const CpuQAct32 &a1 = act_ptrs[c][j1];
                const __m512i x64 = v_load_x64(a0, a1);
                const __m512i neg_x64 = _mm512_sub_epi8(zero, x64);
                __m512i d0 = _mm512_dpbusd_epi32(zero, w0, _mm512_mask_mov_epi8(x64, m0, neg_x64));
                __m512i d1 = _mm512_dpbusd_epi32(zero, w1, _mm512_mask_mov_epi8(x64, m1, neg_x64));
                __m512i d2 = _mm512_dpbusd_epi32(zero, w2, _mm512_mask_mov_epi8(x64, m2, neg_x64));
                __m512i d3 = _mm512_dpbusd_epi32(zero, w3, _mm512_mask_mov_epi8(x64, m3, neg_x64));
                // Keep exact split (sc * s0 + sc * s1) order matching dot_iq2<16> for 0-ULP parity!
                __m512 fs = _mm512_cvtepi32_ps(v_hsum16_4rows(d0, d1, d2, d3));
                __m256 flo = _mm512_castps512_ps256(fs);
                __m256 fhi = _mm512_extractf32x8_ps(fs, 1);
                __m128 p_g0 = _mm_add_ps(_mm_mul_ps(sc_g0, _mm256_castps256_ps128(flo)),
                                         _mm_mul_ps(sc_g0, _mm256_extractf128_ps(flo, 1)));
                acc[c] = _mm_add_ps(acc[c], _mm_mul_ps(_mm_set1_ps(a0.scale), p_g0));
                __m128 p_g1 = _mm_add_ps(_mm_mul_ps(sc_g1, _mm256_castps256_ps128(fhi)),
                                         _mm_mul_ps(sc_g1, _mm256_extractf128_ps(fhi, 1)));
                acc[c] = _mm_add_ps(acc[c], _mm_mul_ps(_mm_set1_ps(a1.scale), p_g1));
            }
        }
    }
    v_store_out4<Lanes>(acc, C, out4);
}

// ============================================================================
// 4. IQ1_M (type 29) — 3/48 Flash Next Gate+Up Layers (56B per 256 elems)
// ============================================================================
template <int Lanes>
static void vnni_iq1_m_4rows(
    const uint8_t *w_base, size_t row_b, int K,
    const CpuQAct32 *const *act_ptrs, int C, float out4[4][8]) {
    const int n = Lanes ? Lanes : C;
    const int nb = K >> 8;
    const __m512i zero = _mm512_setzero_si512();
    const __m128 eighth = _mm_set1_ps(0.125f);

    const uint8_t *r0 = w_base;
    const uint8_t *r1 = w_base + row_b;
    const uint8_t *r2 = w_base + row_b * 2;
    const uint8_t *r3 = w_base + row_b * 3;

    __m128 acc[Lanes ? Lanes : 8];
    for (int c = 0; c < n; ++c) acc[c] = _mm_setzero_ps();

    auto iq1m_d_bits = [](const uint8_t *p) -> uint16_t {
        unsigned bits = (unsigned(p[49] >> 4))
                      | (unsigned(p[51] >> 4) << 4)
                      | (unsigned(p[53] >> 4) << 8)
                      | (unsigned(p[55] >> 4) << 12);
        return uint16_t(bits);
    };
    auto iq1m_sub = [](const uint8_t *p, int u) -> int {
        return 1 + 2 * ((v_u16(p + 48 + 2 * (u >> 2)) >> (3 * (u & 3))) & 7);
    };
    auto load_row_2g = [](const uint8_t *p, int g, __m512i &w, __mmask64 &m) {
        const int base = g * 4;
        const uint64_t *ptrs[8];
        uint64_t sm = 0;
        for (int s = 0; s < 8; ++s) {
            const int oct = base + s;
            const int u = oct >> 1;
            const int mb = (p[32 + u] >> (4 * (oct & 1))) & 15;
            const int code = p[oct] + 256 * (mb & 7);
            const int pol = mb >> 3;
            ptrs[s] = &g_iq1m_lut.mag[pol][code];
            sm |= uint64_t(g_iq1m_lut.sgn[pol][code]) << (8 * s);
        }
        w = v_load8_u64(ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5], ptrs[6], ptrs[7]);
        m = static_cast<__mmask64>(sm);
    };

    for (int b = 0; b < nb; ++b) {
        const size_t off = size_t(b) * 56u;
        const uint8_t *p0 = r0 + off;
        const uint8_t *p1 = r1 + off;
        const uint8_t *p2 = r2 + off;
        const uint8_t *p3 = r3 + off;
        if (b + 8 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 448), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 448), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 448), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 448), _MM_HINT_T0);
        }
        uint64_t db = uint64_t(iq1m_d_bits(p0))
                    | (uint64_t(iq1m_d_bits(p1)) << 16)
                    | (uint64_t(iq1m_d_bits(p2)) << 32)
                    | (uint64_t(iq1m_d_bits(p3)) << 48);
        const __m128 vd = _mm_mul_ps(_mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(db))), eighth);

        for (int g = 0; g < 8; g += 2) {
            __m512i w0, w1, w2, w3;
            __mmask64 m0, m1, m2, m3;
            load_row_2g(p0, g, w0, m0);
            load_row_2g(p1, g, w1, m1);
            load_row_2g(p2, g, w2, m2);
            load_row_2g(p3, g, w3, m3);

            const int u0 = 2 * g;
            const __m128 sc0_g0 = _mm_mul_ps(vd, _mm_cvtepi32_ps(_mm_set_epi32(iq1m_sub(p3, u0),   iq1m_sub(p2, u0),   iq1m_sub(p1, u0),   iq1m_sub(p0, u0))));
            const __m128 sc1_g0 = _mm_mul_ps(vd, _mm_cvtepi32_ps(_mm_set_epi32(iq1m_sub(p3, u0+1), iq1m_sub(p2, u0+1), iq1m_sub(p1, u0+1), iq1m_sub(p0, u0+1))));
            const __m128 sc0_g1 = _mm_mul_ps(vd, _mm_cvtepi32_ps(_mm_set_epi32(iq1m_sub(p3, u0+2), iq1m_sub(p2, u0+2), iq1m_sub(p1, u0+2), iq1m_sub(p0, u0+2))));
            const __m128 sc1_g1 = _mm_mul_ps(vd, _mm_cvtepi32_ps(_mm_set_epi32(iq1m_sub(p3, u0+3), iq1m_sub(p2, u0+3), iq1m_sub(p1, u0+3), iq1m_sub(p0, u0+3))));

            const int j0 = (b << 3) + g;
            const int j1 = j0 + 1;
            for (int c = 0; c < n; ++c) {
                const CpuQAct32 &a0 = act_ptrs[c][j0];
                const CpuQAct32 &a1 = act_ptrs[c][j1];
                const __m512i x64 = v_load_x64(a0, a1);
                const __m512i neg_x64 = _mm512_sub_epi8(zero, x64);
                __m512i d0 = _mm512_dpbusd_epi32(zero, w0, _mm512_mask_mov_epi8(x64, m0, neg_x64));
                __m512i d1 = _mm512_dpbusd_epi32(zero, w1, _mm512_mask_mov_epi8(x64, m1, neg_x64));
                __m512i d2 = _mm512_dpbusd_epi32(zero, w2, _mm512_mask_mov_epi8(x64, m2, neg_x64));
                __m512i d3 = _mm512_dpbusd_epi32(zero, w3, _mm512_mask_mov_epi8(x64, m3, neg_x64));
                __m512 fs = _mm512_cvtepi32_ps(v_hsum16_4rows(d0, d1, d2, d3));
                __m256 flo = _mm512_castps512_ps256(fs);
                __m256 fhi = _mm512_extractf32x8_ps(fs, 1);
                __m128 p_g0 = _mm_fmadd_ps(sc1_g0, _mm256_extractf128_ps(flo, 1),
                                           _mm_mul_ps(sc0_g0, _mm256_castps256_ps128(flo)));
                acc[c] = _mm_fmadd_ps(_mm_set1_ps(a0.scale), p_g0, acc[c]);
                __m128 p_g1 = _mm_fmadd_ps(sc1_g1, _mm256_extractf128_ps(fhi, 1),
                                           _mm_mul_ps(sc0_g1, _mm256_castps256_ps128(fhi)));
                acc[c] = _mm_fmadd_ps(_mm_set1_ps(a1.scale), p_g1, acc[c]);
            }
        }
    }
    v_store_out4<Lanes>(acc, C, out4);
}

// ============================================================================
// 5. IQ4_XS (type 23) — 30/40 Qwen4 Gate+Up Layers (136B per 256 elems)
// ============================================================================
static const uint8_t kIQ4NL_ABS[16] = {
    127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113
};

template <int Lanes, bool Packed=false>
static void vnni_iq4_xs_4rows(
    const uint8_t *w_base, size_t row_b, int K,
    const CpuQAct32 *const *act_ptrs, int C, float out4[4][8]) {
    const int n = Lanes ? Lanes : C;
    const int nb = K >> 8;
    const __m512i zero = _mm512_setzero_si512();
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m512i eight64 = _mm512_set1_epi8(8);
    const __m512i lut_abs = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kIQ4NL_ABS)));

    const uint8_t *r0 = w_base;
    const uint8_t *r1 = w_base + row_b;
    const uint8_t *r2 = w_base + row_b * 2;
    const uint8_t *r3 = w_base + row_b * 3;

    __m128 acc[Lanes ? Lanes : 8];
    for (int c = 0; c < n; ++c) acc[c] = _mm_setzero_ps();

    auto unpack_iq4_2g = [&](const uint8_t *qs, __m512i &aw, __mmask64 &neg) {
        __m256i r256 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qs));
        __m256i r_lo = _mm256_and_si256(r256, mask_0f);
        __m256i r_hi = _mm256_and_si256(_mm256_srli_epi16(r256, 4), mask_0f);
        __m512i nib64;
        if (Packed) {
            // Four 128-bit lanes keep the packed order: 0a,1a,0b,1b.
            // Permute the activation once instead of shuffling every weight row.
            nib64 = _mm512_inserti64x4(_mm512_castsi256_si512(r_lo),r_hi,1);
        } else {
            __m256i g0_nib = _mm256_permute2x128_si256(r_lo, r_hi, 0x20);
            __m256i g1_nib = _mm256_permute2x128_si256(r_lo, r_hi, 0x31);
            nib64 = _mm512_inserti64x4(_mm512_castsi256_si512(g0_nib), g1_nib, 1);
        }
        aw = _mm512_shuffle_epi8(lut_abs, nib64);
        neg = _mm512_testn_epi8_mask(nib64, eight64); // nibbles 0..7 are negative, 8..15 positive!
    };

    for (int b = 0; b < nb; ++b) {
        const size_t off = size_t(b) * 136u;
        const uint8_t *p0 = r0 + off;
        const uint8_t *p1 = r1 + off;
        const uint8_t *p2 = r2 + off;
        const uint8_t *p3 = r3 + off;
        if (b + 8 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 1088), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 1088), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 1088), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 1088), _MM_HINT_T0);
        }
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 136), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 136), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 136), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 136), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 200), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 200), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 200), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 200), _MM_HINT_T0);
        }
        const __m128 vd = v_half4(p0, p1, p2, p3);
        __m128i lo{}, hi{};
        const uint16_t sh0 = v_u16(p0 + 2), sh1 = v_u16(p1 + 2), sh2 = v_u16(p2 + 2), sh3 = v_u16(p3 + 2);

        if (Packed) {
            lo=_mm_set_epi32(v_u32(p3+4),v_u32(p2+4),v_u32(p1+4),v_u32(p0+4));
            hi=_mm_set_epi32(sh3,sh2,sh1,sh0);
        }
        const __m128i low_mask=_mm_set1_epi32(15), high_mask=_mm_set1_epi32(48);
        const __m128i offset=_mm_set1_epi32(32);
        for (int g = 0; g < 8; g += 2) {
            __m128 ds0,ds1;
            if (Packed) {
                const __m128i s0=_mm_or_si128(_mm_and_si128(lo,low_mask),
                                                _mm_and_si128(_mm_slli_epi32(hi,4),high_mask));
                const __m128i s1=_mm_or_si128(_mm_and_si128(_mm_srli_epi32(lo,4),low_mask),
                                                _mm_and_si128(_mm_slli_epi32(hi,2),high_mask));
                ds0=_mm_mul_ps(vd,_mm_cvtepi32_ps(_mm_sub_epi32(s0,offset)));
                ds1=_mm_mul_ps(vd,_mm_cvtepi32_ps(_mm_sub_epi32(s1,offset)));
                lo=_mm_srli_epi32(lo,8);
                hi=_mm_srli_epi32(hi,4);

            } else {
                const int g2 = g >> 1;
                const int s00 = (p0[4 + g2] & 15) + 16 * ((sh0 >> (2 * g)) & 3) - 32;
                const int s10 = (p1[4 + g2] & 15) + 16 * ((sh1 >> (2 * g)) & 3) - 32;
                const int s20 = (p2[4 + g2] & 15) + 16 * ((sh2 >> (2 * g)) & 3) - 32;
                const int s30 = (p3[4 + g2] & 15) + 16 * ((sh3 >> (2 * g)) & 3) - 32;
                const int s01 = (p0[4 + g2] >> 4) + 16 * ((sh0 >> (2 * g + 2)) & 3) - 32;
                const int s11 = (p1[4 + g2] >> 4) + 16 * ((sh1 >> (2 * g + 2)) & 3) - 32;
                const int s21 = (p2[4 + g2] >> 4) + 16 * ((sh2 >> (2 * g + 2)) & 3) - 32;
                const int s31 = (p3[4 + g2] >> 4) + 16 * ((sh3 >> (2 * g + 2)) & 3) - 32;
                ds0 = _mm_mul_ps(vd, _mm_cvtepi32_ps(v_pack4_s8_i32(int8_t(s00), int8_t(s10), int8_t(s20), int8_t(s30))));
                ds1 = _mm_mul_ps(vd, _mm_cvtepi32_ps(v_pack4_s8_i32(int8_t(s01), int8_t(s11), int8_t(s21), int8_t(s31))));

            }
            __m512i w0, w1, w2, w3;
            __mmask64 m0, m1, m2, m3;
            unpack_iq4_2g(p0 + 8 + g * 16, w0, m0);
            unpack_iq4_2g(p1 + 8 + g * 16, w1, m1);
            unpack_iq4_2g(p2 + 8 + g * 16, w2, m2);
            unpack_iq4_2g(p3 + 8 + g * 16, w3, m3);

            const int j0 = (b << 3) + g;
            const int j1 = j0 + 1;
            for (int c = 0; c < n; ++c) {
                const CpuQAct32 &a0 = act_ptrs[c][j0];
                const CpuQAct32 &a1 = act_ptrs[c][j1];
                const __m512i natural=v_load_x64(a0,a1);
                const __m512i x64=Packed?_mm512_shuffle_i32x4(natural,natural,_MM_SHUFFLE(3,1,2,0)):natural;
                const __m512i neg_x64 = _mm512_sub_epi8(zero, x64);
                __m512i d0 = _mm512_dpbusd_epi32(zero, w0, _mm512_mask_mov_epi8(x64, m0, neg_x64));
                __m512i d1 = _mm512_dpbusd_epi32(zero, w1, _mm512_mask_mov_epi8(x64, m1, neg_x64));
                __m512i d2 = _mm512_dpbusd_epi32(zero, w2, _mm512_mask_mov_epi8(x64, m2, neg_x64));
                __m512i d3 = _mm512_dpbusd_epi32(zero, w3, _mm512_mask_mov_epi8(x64, m3, neg_x64));
                __m128i vg0, vg1;
                if (Packed) {
                    const __m512i partial=v_hsum16_4rows(d0,d1,d2,d3);
                    const __m256i sums=_mm256_add_epi32(_mm512_castsi512_si256(partial),_mm512_extracti64x4_epi64(partial,1));
                    vg0=_mm256_castsi256_si128(sums);
                    vg1=_mm256_extracti128_si256(sums,1);
                } else {
                    v_hsum32_4rows(d0, d1, d2, d3, vg0, vg1);
                }
                acc[c] = _mm_fmadd_ps(_mm_mul_ps(ds0, _mm_set1_ps(a0.scale)), _mm_cvtepi32_ps(vg0), acc[c]);
                acc[c] = _mm_fmadd_ps(_mm_mul_ps(ds1, _mm_set1_ps(a1.scale)), _mm_cvtepi32_ps(vg1), acc[c]);
            }
        }
    }
    v_store_out4<Lanes>(acc, C, out4);
}

// ============================================================================
// 6. Q4_K (type 12) — 30/40 Qwen4 Down Layers (144B per 256 elems)
// ============================================================================
template <int Lanes>
static void vnni_q4_k_4rows(
    const uint8_t *w_base, size_t row_b, int K,
    const CpuQAct32 *const *act_ptrs, int C, float out4[4][8]) {
    const int n = Lanes ? Lanes : C;
    const int nb = K >> 8;
    const __m512i zero = _mm512_setzero_si512();
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);

    const uint8_t *r0 = w_base;
    const uint8_t *r1 = w_base + row_b;
    const uint8_t *r2 = w_base + row_b * 2;
    const uint8_t *r3 = w_base + row_b * 3;

    __m128 acc[Lanes ? Lanes : 8];
    for (int c = 0; c < n; ++c) acc[c] = _mm_setzero_ps();

    auto unpack_k4 = [&](const uint8_t *qs) -> __m512i {
        __m256i qraw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qs));
        __m256i ql = _mm256_and_si256(qraw, mask_0f);
        __m256i qh = _mm256_and_si256(_mm256_srli_epi16(qraw, 4), mask_0f);
        return _mm512_inserti64x4(_mm512_castsi256_si512(ql), qh, 1);
    };

    for (int b = 0; b < nb; ++b) {
        const size_t off = size_t(b) * 144u;
        const uint8_t *p0 = r0 + off;
        const uint8_t *p1 = r1 + off;
        const uint8_t *p2 = r2 + off;
        const uint8_t *p3 = r3 + off;
        if (b + 8 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 1152), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 1152), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 1152), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 1152), _MM_HINT_T0);
        }
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 144), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 144), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 144), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 144), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 208), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 208), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 208), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 208), _MM_HINT_T0);
        }
        const __m128 vd    = v_half4(p0, p1, p2, p3);
        const __m128 vdmin = v_half4(p0 + 2, p1 + 2, p2 + 2, p3 + 2);
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8], sc2[8], mn2[8], sc3[8], mn3[8];
        v_unpack_k4_scales16(p0 + 4, sc0, mn0);
        v_unpack_k4_scales16(p1 + 4, sc1, mn1);
        v_unpack_k4_scales16(p2 + 4, sc2, mn2);
        v_unpack_k4_scales16(p3 + 4, sc3, mn3);

        for (int g = 0; g < 8; g += 2) {
            const __m128 ds0 = _mm_mul_ps(vd,    _mm_cvtepi32_ps(v_pack4_u8_i32(sc0[g],     sc1[g],     sc2[g],     sc3[g])));
            const __m128 dm0 = _mm_mul_ps(vdmin, _mm_cvtepi32_ps(v_pack4_u8_i32(mn0[g],     mn1[g],     mn2[g],     mn3[g])));
            const __m128 ds1 = _mm_mul_ps(vd,    _mm_cvtepi32_ps(v_pack4_u8_i32(sc0[g + 1], sc1[g + 1], sc2[g + 1], sc3[g + 1])));
            const __m128 dm1 = _mm_mul_ps(vdmin, _mm_cvtepi32_ps(v_pack4_u8_i32(mn0[g + 1], mn1[g + 1], mn2[g + 1], mn3[g + 1])));

            const __m512i w0 = unpack_k4(p0 + 16 + 16 * g);
            const __m512i w1 = unpack_k4(p1 + 16 + 16 * g);
            const __m512i w2 = unpack_k4(p2 + 16 + 16 * g);
            const __m512i w3 = unpack_k4(p3 + 16 + 16 * g);

            const int j0 = (b << 3) + g;
            const int j1 = j0 + 1;
            for (int c = 0; c < n; ++c) {
                const CpuQAct32 &a0 = act_ptrs[c][j0];
                const CpuQAct32 &a1 = act_ptrs[c][j1];
                const __m512i x64 = v_load_x64(a0, a1);
                __m512i d0 = _mm512_dpbusd_epi32(zero, w0, x64);
                __m512i d1 = _mm512_dpbusd_epi32(zero, w1, x64);
                __m512i d2 = _mm512_dpbusd_epi32(zero, w2, x64);
                __m512i d3 = _mm512_dpbusd_epi32(zero, w3, x64);
                __m128i vg0, vg1;
                v_hsum32_4rows(d0, d1, d2, d3, vg0, vg1);
                __m128 t0 = _mm_fmsub_ps(ds0, _mm_cvtepi32_ps(vg0), _mm_mul_ps(dm0, _mm_set1_ps(float(a0.sum_all))));
                __m128 t1 = _mm_fmsub_ps(ds1, _mm_cvtepi32_ps(vg1), _mm_mul_ps(dm1, _mm_set1_ps(float(a1.sum_all))));
                acc[c] = _mm_fmadd_ps(_mm_set1_ps(a0.scale), t0, acc[c]);
                acc[c] = _mm_fmadd_ps(_mm_set1_ps(a1.scale), t1, acc[c]);
            }
        }
    }
    v_store_out4<Lanes>(acc, C, out4);
}

// ============================================================================
// 7. Q5_K (type 13) — 10/40 Qwen4 Gate+Up+Down Layers (176B per 256 elems)
// ============================================================================
template <int Lanes>
static void vnni_q5_k_4rows(
    const uint8_t *w_base, size_t row_b, int K,
    const CpuQAct32 *const *act_ptrs, int C, float out4[4][8]) {
    const int n = Lanes ? Lanes : C;
    const int nb = K >> 8;
    const __m512i zero = _mm512_setzero_si512();
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i bit1    = _mm256_set1_epi8(1);

    const uint8_t *r0 = w_base;
    const uint8_t *r1 = w_base + row_b;
    const uint8_t *r2 = w_base + row_b * 2;
    const uint8_t *r3 = w_base + row_b * 3;

    __m128 acc[Lanes ? Lanes : 8];
    for (int c = 0; c < n; ++c) acc[c] = _mm_setzero_ps();

    auto unpack_k5 = [&](const uint8_t *qs, __m256i qh_bits, int g) -> __m512i {
        __m256i qraw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qs));
        __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_bits, g), bit1), 4);
        __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_bits, g + 1), bit1), 4);
        __m256i w0 = _mm256_or_si256(_mm256_and_si256(qraw, mask_0f), h0);
        __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qraw, 4), mask_0f), h1);
        return _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
    };

    for (int b = 0; b < nb; ++b) {
        const size_t off = size_t(b) * 176u;
        const uint8_t *p0 = r0 + off;
        const uint8_t *p1 = r1 + off;
        const uint8_t *p2 = r2 + off;
        const uint8_t *p3 = r3 + off;
        if (b + 6 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 1056), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 1056), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 1056), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 1056), _MM_HINT_T0);
        }
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 176), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 176), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 176), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 176), _MM_HINT_T0);
        }
        const __m128 vd    = v_half4(p0, p1, p2, p3);
        const __m128 vdmin = v_half4(p0 + 2, p1 + 2, p2 + 2, p3 + 2);
        const __m256i qh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0 + 16));
        const __m256i qh1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1 + 16));
        const __m256i qh2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p2 + 16));
        const __m256i qh3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p3 + 16));
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8], sc2[8], mn2[8], sc3[8], mn3[8];
        v_unpack_k4_scales16(p0 + 4, sc0, mn0);
        v_unpack_k4_scales16(p1 + 4, sc1, mn1);
        v_unpack_k4_scales16(p2 + 4, sc2, mn2);
        v_unpack_k4_scales16(p3 + 4, sc3, mn3);

        for (int g = 0; g < 8; g += 2) {
            const __m128 ds0 = _mm_mul_ps(vd,    _mm_cvtepi32_ps(v_pack4_u8_i32(sc0[g],     sc1[g],     sc2[g],     sc3[g])));
            const __m128 dm0 = _mm_mul_ps(vdmin, _mm_cvtepi32_ps(v_pack4_u8_i32(mn0[g],     mn1[g],     mn2[g],     mn3[g])));
            const __m128 ds1 = _mm_mul_ps(vd,    _mm_cvtepi32_ps(v_pack4_u8_i32(sc0[g + 1], sc1[g + 1], sc2[g + 1], sc3[g + 1])));
            const __m128 dm1 = _mm_mul_ps(vdmin, _mm_cvtepi32_ps(v_pack4_u8_i32(mn0[g + 1], mn1[g + 1], mn2[g + 1], mn3[g + 1])));

            const __m512i w0 = unpack_k5(p0 + 48 + 16 * g, qh0, g);
            const __m512i w1 = unpack_k5(p1 + 48 + 16 * g, qh1, g);
            const __m512i w2 = unpack_k5(p2 + 48 + 16 * g, qh2, g);
            const __m512i w3 = unpack_k5(p3 + 48 + 16 * g, qh3, g);

            const int j0 = (b << 3) + g;
            const int j1 = j0 + 1;
            for (int c = 0; c < n; ++c) {
                const CpuQAct32 &a0 = act_ptrs[c][j0];
                const CpuQAct32 &a1 = act_ptrs[c][j1];
                const __m512i x64 = v_load_x64(a0, a1);
                __m512i d0 = _mm512_dpbusd_epi32(zero, w0, x64);
                __m512i d1 = _mm512_dpbusd_epi32(zero, w1, x64);
                __m512i d2 = _mm512_dpbusd_epi32(zero, w2, x64);
                __m512i d3 = _mm512_dpbusd_epi32(zero, w3, x64);
                __m128i vg0, vg1;
                v_hsum32_4rows(d0, d1, d2, d3, vg0, vg1);
                __m128 t0 = _mm_fmsub_ps(ds0, _mm_cvtepi32_ps(vg0), _mm_mul_ps(dm0, _mm_set1_ps(float(a0.sum_all))));
                __m128 t1 = _mm_fmsub_ps(ds1, _mm_cvtepi32_ps(vg1), _mm_mul_ps(dm1, _mm_set1_ps(float(a1.sum_all))));
                acc[c] = _mm_fmadd_ps(_mm_set1_ps(a0.scale), t0, acc[c]);
                acc[c] = _mm_fmadd_ps(_mm_set1_ps(a1.scale), t1, acc[c]);
            }
        }
    }
    v_store_out4<Lanes>(acc, C, out4);
}

// ============================================================================
// 8. Q6_K (14), Q3_K (11), IQ3_S (21), IQ3_XXS (18), IQ2_XS (17) — All Qwen4 Quants!
// ============================================================================
template <int Lanes>
static void vnni_q6_k_4rows(
    const uint8_t *w_base, size_t row_b, int K,
    const CpuQAct32 *const *act_ptrs, int C, float out4[4][8]) {
    const int n = Lanes ? Lanes : C;
    const int nb = K >> 8;
    const __m512i zero = _mm512_setzero_si512();
    const __m256i low4 = _mm256_set1_epi8(0x0F);
    const __m256i m2   = _mm256_set1_epi8(0x03);

    const uint8_t *r0 = w_base, *r1 = w_base + row_b, *r2 = w_base + row_b * 2, *r3 = w_base + row_b * 3;
    __m128 acc[Lanes ? Lanes : 8];
    for (int c = 0; c < n; ++c) acc[c] = _mm_setzero_ps();

    auto unpack_g = [&](const uint8_t *p, int g) -> __m256i {
        const uint8_t *ql_p = p + 64 * (g >> 2) + 32 * (g & 1);
        const uint8_t *qh_p = p + 128 + 32 * (g >> 2);
        const int lsh = 4 * ((g >> 1) & 1);
        const int hsh = 2 * (g & 3);
        __m256i ql = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql_p));
        if (lsh) ql = _mm256_srli_epi16(ql, 4);
        ql = _mm256_and_si256(ql, low4);
        __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh_p));
        if (hsh) qh = _mm256_srli_epi16(qh, hsh);
        qh = _mm256_slli_epi16(_mm256_and_si256(qh, m2), 4);
        return _mm256_or_si256(ql, qh);
    };

    for (int b = 0; b < nb; ++b) {
        const size_t off = size_t(b) * 210u;
        const uint8_t *p0 = r0 + off, *p1 = r1 + off, *p2 = r2 + off, *p3 = r3 + off;
        if (b + 4 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 840), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 840), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 840), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 840), _MM_HINT_T0);
        }
        const __m128 vd = v_half4(p0 + 208, p1 + 208, p2 + 208, p3 + 208);
        const int8_t *sc0 = reinterpret_cast<const int8_t *>(p0 + 192);
        const int8_t *sc1 = reinterpret_cast<const int8_t *>(p1 + 192);
        const int8_t *sc2 = reinterpret_cast<const int8_t *>(p2 + 192);
        const int8_t *sc3 = reinterpret_cast<const int8_t *>(p3 + 192);

        for (int g = 0; g < 8; g += 2) {
            const __m512i w0 = _mm512_inserti64x4(_mm512_castsi256_si512(unpack_g(p0, g)), unpack_g(p0, g + 1), 1);
            const __m512i w1 = _mm512_inserti64x4(_mm512_castsi256_si512(unpack_g(p1, g)), unpack_g(p1, g + 1), 1);
            const __m512i w2 = _mm512_inserti64x4(_mm512_castsi256_si512(unpack_g(p2, g)), unpack_g(p2, g + 1), 1);
            const __m512i w3 = _mm512_inserti64x4(_mm512_castsi256_si512(unpack_g(p3, g)), unpack_g(p3, g + 1), 1);
            const __m128 vs00 = _mm_cvtepi32_ps(_mm_set_epi32(sc3[2*g+0], sc2[2*g+0], sc1[2*g+0], sc0[2*g+0]));
            const __m128 vs01 = _mm_cvtepi32_ps(_mm_set_epi32(sc3[2*g+1], sc2[2*g+1], sc1[2*g+1], sc0[2*g+1]));
            const __m128 vs10 = _mm_cvtepi32_ps(_mm_set_epi32(sc3[2*g+2], sc2[2*g+2], sc1[2*g+2], sc0[2*g+2]));
            const __m128 vs11 = _mm_cvtepi32_ps(_mm_set_epi32(sc3[2*g+3], sc2[2*g+3], sc1[2*g+3], sc0[2*g+3]));
            const int j0 = (b << 3) + g;
            const int j1 = j0 + 1;
            for (int c = 0; c < n; ++c) {
                const CpuQAct32 &a0 = act_ptrs[c][j0];
                const CpuQAct32 &a1 = act_ptrs[c][j1];
                const __m512i x64 = v_load_x64(a0, a1);
                __m512i s16 = v_hsum16_4rows(
                    _mm512_dpbusd_epi32(zero, w0, x64), _mm512_dpbusd_epi32(zero, w1, x64),
                    _mm512_dpbusd_epi32(zero, w2, x64), _mm512_dpbusd_epi32(zero, w3, x64));
                __m256i lo = _mm512_castsi512_si256(s16);
                __m256i hi = _mm512_extracti64x4_epi64(s16, 1);
                __m128 v00 = _mm_cvtepi32_ps(_mm_sub_epi32(_mm256_castsi256_si128(lo), _mm_set1_epi32(32 * a0.sum0)));
                __m128 v01 = _mm_cvtepi32_ps(_mm_sub_epi32(_mm256_extracti128_si256(lo, 1), _mm_set1_epi32(32 * a0.sum1)));
                __m128 v10 = _mm_cvtepi32_ps(_mm_sub_epi32(_mm256_castsi256_si128(hi), _mm_set1_epi32(32 * a1.sum0)));
                __m128 v11 = _mm_cvtepi32_ps(_mm_sub_epi32(_mm256_extracti128_si256(hi, 1), _mm_set1_epi32(32 * a1.sum1)));
                acc[c] = _mm_add_ps(acc[c], _mm_mul_ps(_mm_mul_ps(vd, _mm_set1_ps(a0.scale)),
                                                       _mm_add_ps(_mm_mul_ps(vs00, v00), _mm_mul_ps(vs01, v01))));
                acc[c] = _mm_add_ps(acc[c], _mm_mul_ps(_mm_mul_ps(vd, _mm_set1_ps(a1.scale)),
                                                       _mm_add_ps(_mm_mul_ps(vs10, v10), _mm_mul_ps(vs11, v11))));
            }
        }
    }
    v_store_out4<Lanes>(acc, C, out4);
}

template <int Lanes>
static void vnni_q3_k_4rows(
    const uint8_t *w_base, size_t row_b, int K,
    const CpuQAct32 *const *act_ptrs, int C, float out4[4][8]) {
    const int n = Lanes ? Lanes : C;
    const int nb = K >> 8;
    const __m512i zero = _mm512_setzero_si512();
    const __m256i m2   = _mm256_set1_epi8(0x03);
    const __m256i bit1 = _mm256_set1_epi8(0x01);

    const uint8_t *r0 = w_base, *r1 = w_base + row_b, *r2 = w_base + row_b * 2, *r3 = w_base + row_b * 3;
    __m128 acc[Lanes ? Lanes : 8];
    for (int c = 0; c < n; ++c) acc[c] = _mm_setzero_ps();

    auto q3_sc = [](const uint8_t *p, int u) -> int {
        return ((p[96 + (u & 7)] >> (4 * ((u >> 3) & 1))) & 15) + 16 * ((p[104 + (u & 3)] >> (2 * (u >> 2))) & 3) - 32;
    };
    auto unpack_g = [&](const uint8_t *p, __m256i hmask, int g) -> __m256i {
        const uint8_t *qs_g = p + 32 + 32 * (g >> 2);
        const int sh = 2 * (g & 3);
        __m256i lo2 = _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(qs_g)), sh), m2);
        __m256i hb  = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hmask, g), bit1), 2);
        return _mm256_or_si256(lo2, hb);
    };

    for (int b = 0; b < nb; ++b) {
        const size_t off = size_t(b) * 110u;
        const uint8_t *p0 = r0 + off, *p1 = r1 + off, *p2 = r2 + off, *p3 = r3 + off;
        if (b + 6 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 660), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 660), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 660), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 660), _MM_HINT_T0);
        }
        const __m128 vd = v_half4(p0 + 108, p1 + 108, p2 + 108, p3 + 108);
        const __m256i hm0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0));
        const __m256i hm1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1));
        const __m256i hm2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p2));
        const __m256i hm3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p3));

        for (int g = 0; g < 8; g += 2) {
            const __m512i w0 = _mm512_inserti64x4(_mm512_castsi256_si512(unpack_g(p0, hm0, g)), unpack_g(p0, hm0, g + 1), 1);
            const __m512i w1 = _mm512_inserti64x4(_mm512_castsi256_si512(unpack_g(p1, hm1, g)), unpack_g(p1, hm1, g + 1), 1);
            const __m512i w2 = _mm512_inserti64x4(_mm512_castsi256_si512(unpack_g(p2, hm2, g)), unpack_g(p2, hm2, g + 1), 1);
            const __m512i w3 = _mm512_inserti64x4(_mm512_castsi256_si512(unpack_g(p3, hm3, g)), unpack_g(p3, hm3, g + 1), 1);
            const int u0 = 2 * g;
            const __m128i is00 = _mm_set_epi32(q3_sc(p3, u0+0), q3_sc(p2, u0+0), q3_sc(p1, u0+0), q3_sc(p0, u0+0));
            const __m128i is01 = _mm_set_epi32(q3_sc(p3, u0+1), q3_sc(p2, u0+1), q3_sc(p1, u0+1), q3_sc(p0, u0+1));
            const __m128i is10 = _mm_set_epi32(q3_sc(p3, u0+2), q3_sc(p2, u0+2), q3_sc(p1, u0+2), q3_sc(p0, u0+2));
            const __m128i is11 = _mm_set_epi32(q3_sc(p3, u0+3), q3_sc(p2, u0+3), q3_sc(p1, u0+3), q3_sc(p0, u0+3));
            const int j0 = (b << 3) + g;
            const int j1 = j0 + 1;
            for (int c = 0; c < n; ++c) {
                const CpuQAct32 &a0 = act_ptrs[c][j0];
                const CpuQAct32 &a1 = act_ptrs[c][j1];
                const __m512i x64 = v_load_x64(a0, a1);
                __m512i s16 = v_hsum16_4rows(
                    _mm512_dpbusd_epi32(zero, w0, x64), _mm512_dpbusd_epi32(zero, w1, x64),
                    _mm512_dpbusd_epi32(zero, w2, x64), _mm512_dpbusd_epi32(zero, w3, x64));
                __m256i lo = _mm512_castsi512_si256(s16);
                __m256i hi = _mm512_extracti64x4_epi64(s16, 1);
                __m128i v00 = _mm_sub_epi32(_mm256_castsi256_si128(lo), _mm_set1_epi32(4 * a0.sum0));
                __m128i v01 = _mm_sub_epi32(_mm256_extracti128_si256(lo, 1), _mm_set1_epi32(4 * a0.sum1));
                __m128i v10 = _mm_sub_epi32(_mm256_castsi256_si128(hi), _mm_set1_epi32(4 * a1.sum0));
                __m128i v11 = _mm_sub_epi32(_mm256_extracti128_si256(hi, 1), _mm_set1_epi32(4 * a1.sum1));
                __m128 f0 = _mm_cvtepi32_ps(_mm_add_epi32(_mm_mullo_epi32(is00, v00), _mm_mullo_epi32(is01, v01)));
                __m128 f1 = _mm_cvtepi32_ps(_mm_add_epi32(_mm_mullo_epi32(is10, v10), _mm_mullo_epi32(is11, v11)));
                acc[c] = _mm_add_ps(acc[c], _mm_mul_ps(_mm_mul_ps(vd, _mm_set1_ps(a0.scale)), f0));
                acc[c] = _mm_add_ps(acc[c], _mm_mul_ps(_mm_mul_ps(vd, _mm_set1_ps(a1.scale)), f1));
            }
        }
    }
    v_store_out4<Lanes>(acc, C, out4);
}

template <int Lanes>
static void vnni_iq3_s_4rows(
    const uint8_t *w_base, size_t row_b, int K,
    const CpuQAct32 *const *act_ptrs, int C, float out4[4][8]) {
    const int n = Lanes ? Lanes : C;
    const int nb = K >> 8;
    const __m512i zero = _mm512_setzero_si512();
    const uint32_t *tbl = quant::vnni_tbl::iq3s_grid;

    const uint8_t *r0 = w_base, *r1 = w_base + row_b, *r2 = w_base + row_b * 2, *r3 = w_base + row_b * 3;
    __m128 acc[Lanes ? Lanes : 8];
    for (int c = 0; c < n; ++c) acc[c] = _mm_setzero_ps();

    auto load_2g = [&](const uint8_t *p, int g, __m512i &w, __mmask64 &m) {
        const unsigned h0 = p[66 + g], h1 = p[66 + g + 1];
        const uint8_t *q0 = p + 2 + 8 * g;
        // Direct register assembly avoids stack store-forwarding stall on Zen 4 (gather=0 is faster on Zen 4!)
        w = _mm512_set_epi32(
            int(tbl[q0[15] + 256u * ((h1 >> 7) & 1u)]), int(tbl[q0[14] + 256u * ((h1 >> 6) & 1u)]),
            int(tbl[q0[13] + 256u * ((h1 >> 5) & 1u)]), int(tbl[q0[12] + 256u * ((h1 >> 4) & 1u)]),
            int(tbl[q0[11] + 256u * ((h1 >> 3) & 1u)]), int(tbl[q0[10] + 256u * ((h1 >> 2) & 1u)]),
            int(tbl[q0[9]  + 256u * ((h1 >> 1) & 1u)]), int(tbl[q0[8]  + 256u * ((h1 >> 0) & 1u)]),
            int(tbl[q0[7]  + 256u * ((h0 >> 7) & 1u)]), int(tbl[q0[6]  + 256u * ((h0 >> 6) & 1u)]),
            int(tbl[q0[5]  + 256u * ((h0 >> 5) & 1u)]), int(tbl[q0[4]  + 256u * ((h0 >> 4) & 1u)]),
            int(tbl[q0[3]  + 256u * ((h0 >> 3) & 1u)]), int(tbl[q0[2]  + 256u * ((h0 >> 2) & 1u)]),
            int(tbl[q0[1]  + 256u * ((h0 >> 1) & 1u)]), int(tbl[q0[0]  + 256u * ((h0 >> 0) & 1u)]));
        m = static_cast<__mmask64>(v_u64(p + 74 + 4 * g));
    };

    for (int b = 0; b < nb; ++b) {
        const size_t off = size_t(b) * 110u;
        const uint8_t *p0 = r0 + off, *p1 = r1 + off, *p2 = r2 + off, *p3 = r3 + off;
        if (b + 6 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 660), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 660), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 660), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 660), _MM_HINT_T0);
        }
        const __m128 vd = v_half4(p0, p1, p2, p3);
        for (int g = 0; g < 8; g += 2) {
            __m512i w0, w1, w2, w3;
            __mmask64 m0, m1, m2, m3;
            load_2g(p0, g, w0, m0);
            load_2g(p1, g, w1, m1);
            load_2g(p2, g, w2, m2);
            load_2g(p3, g, w3, m3);
            const int g2 = g >> 1;
            const __m128 sc0 = _mm_mul_ps(vd, _mm_cvtepi32_ps(_mm_set_epi32(
                1 + 2 * (p3[106 + g2] & 15), 1 + 2 * (p2[106 + g2] & 15),
                1 + 2 * (p1[106 + g2] & 15), 1 + 2 * (p0[106 + g2] & 15))));
            const __m128 sc1 = _mm_mul_ps(vd, _mm_cvtepi32_ps(_mm_set_epi32(
                1 + 2 * (p3[106 + g2] >> 4), 1 + 2 * (p2[106 + g2] >> 4),
                1 + 2 * (p1[106 + g2] >> 4), 1 + 2 * (p0[106 + g2] >> 4))));
            const int j0 = (b << 3) + g;
            const int j1 = j0 + 1;
            for (int c = 0; c < n; ++c) {
                const CpuQAct32 &a0 = act_ptrs[c][j0];
                const CpuQAct32 &a1 = act_ptrs[c][j1];
                const __m512i x64 = v_load_x64(a0, a1);
                __m128i vg0, vg1;
                v_hsum32_4rows(
                    _mm512_dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(x64, m0, zero, x64)),
                    _mm512_dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(x64, m1, zero, x64)),
                    _mm512_dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(x64, m2, zero, x64)),
                    _mm512_dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(x64, m3, zero, x64)),
                    vg0, vg1);
                acc[c] = _mm_add_ps(acc[c], _mm_mul_ps(_mm_mul_ps(sc0, _mm_set1_ps(a0.scale)), _mm_cvtepi32_ps(vg0)));
                acc[c] = _mm_add_ps(acc[c], _mm_mul_ps(_mm_mul_ps(sc1, _mm_set1_ps(a1.scale)), _mm_cvtepi32_ps(vg1)));
            }
        }
    }
    v_store_out4<Lanes>(acc, C, out4);
}

template <int Lanes>
static void vnni_iq3_xxs_4rows(
    const uint8_t *w_base, size_t row_b, int K,
    const CpuQAct32 *const *act_ptrs, int C, float out4[4][8]) {
    const int n = Lanes ? Lanes : C;
    const int nb = K >> 8;
    const __m512i zero = _mm512_setzero_si512();
    const __m128 half_v = _mm_set1_ps(0.5f);
    const uint32_t *tbl = quant::vnni_tbl::iq3xxs_grid;

    const uint8_t *r0 = w_base, *r1 = w_base + row_b, *r2 = w_base + row_b * 2, *r3 = w_base + row_b * 3;
    __m128 acc[Lanes ? Lanes : 8];
    for (int c = 0; c < n; ++c) acc[c] = _mm_setzero_ps();

    auto load_2g = [&](const uint8_t *p, int g, __m512i &w, __mmask64 &m, unsigned &s0, unsigned &s1) {
        const uint8_t *q0 = p + 2 + 8 * g;
        w = _mm512_set_epi32(
            int(tbl[q0[15]]), int(tbl[q0[14]]), int(tbl[q0[13]]), int(tbl[q0[12]]),
            int(tbl[q0[11]]), int(tbl[q0[10]]), int(tbl[q0[9]]),  int(tbl[q0[8]]),
            int(tbl[q0[7]]),  int(tbl[q0[6]]),  int(tbl[q0[5]]),  int(tbl[q0[4]]),
            int(tbl[q0[3]]),  int(tbl[q0[2]]),  int(tbl[q0[1]]),  int(tbl[q0[0]]));
        const uint32_t meta0 = v_u32(p + 66 + 4 * g);
        const uint32_t meta1 = v_u32(p + 70 + 4 * g);
        s0 = meta0 >> 28;
        s1 = meta1 >> 28;
        m = static_cast<__mmask64>(uint64_t(v_expand_sign4(meta0)) | (uint64_t(v_expand_sign4(meta1)) << 32));
    };

    for (int b = 0; b < nb; ++b) {
        const size_t off = size_t(b) * 98u;
        const uint8_t *p0 = r0 + off, *p1 = r1 + off, *p2 = r2 + off, *p3 = r3 + off;
        if (b + 6 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 588), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 588), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 588), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 588), _MM_HINT_T0);
        }
        const __m128 vd = _mm_mul_ps(v_half4(p0, p1, p2, p3), half_v);
        for (int g = 0; g < 8; g += 2) {
            __m512i w0, w1, w2, w3;
            __mmask64 m0, m1, m2, m3;
            unsigned s00, s01, s10, s11, s20, s21, s30, s31;
            load_2g(p0, g, w0, m0, s00, s01);
            load_2g(p1, g, w1, m1, s10, s11);
            load_2g(p2, g, w2, m2, s20, s21);
            load_2g(p3, g, w3, m3, s30, s31);
            const __m128 sc0 = _mm_mul_ps(vd, _mm_add_ps(half_v, _mm_cvtepi32_ps(_mm_set_epi32(int(s30), int(s20), int(s10), int(s00)))));
            const __m128 sc1 = _mm_mul_ps(vd, _mm_add_ps(half_v, _mm_cvtepi32_ps(_mm_set_epi32(int(s31), int(s21), int(s11), int(s01)))));
            const int j0 = (b << 3) + g;
            const int j1 = j0 + 1;
            for (int c = 0; c < n; ++c) {
                const CpuQAct32 &a0 = act_ptrs[c][j0];
                const CpuQAct32 &a1 = act_ptrs[c][j1];
                const __m512i x64 = v_load_x64(a0, a1);
                __m128i vg0, vg1;
                v_hsum32_4rows(
                    _mm512_dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(x64, m0, zero, x64)),
                    _mm512_dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(x64, m1, zero, x64)),
                    _mm512_dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(x64, m2, zero, x64)),
                    _mm512_dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(x64, m3, zero, x64)),
                    vg0, vg1);
                acc[c] = _mm_add_ps(acc[c], _mm_mul_ps(_mm_mul_ps(sc0, _mm_set1_ps(a0.scale)), _mm_cvtepi32_ps(vg0)));
                acc[c] = _mm_add_ps(acc[c], _mm_mul_ps(_mm_mul_ps(sc1, _mm_set1_ps(a1.scale)), _mm_cvtepi32_ps(vg1)));
            }
        }
    }
    v_store_out4<Lanes>(acc, C, out4);
}

template <int Lanes>
static void vnni_iq2_xs_4rows(
    const uint8_t *w_base, size_t row_b, int K,
    const CpuQAct32 *const *act_ptrs, int C, float out4[4][8]) {
    const int n = Lanes ? Lanes : C;
    const int nb = K >> 8;
    const __m512i zero = _mm512_setzero_si512();
    const __m128 quarter = _mm_set1_ps(0.25f);
    const __m128 half_v  = _mm_set1_ps(0.5f);
    // Compact 4 KiB L1D-resident grid + 128 B sign table (replaces 576 KiB LUT that thrashed Zen 4 L1D/L2!)
    const uint64_t *tbl  = quant::vnni_tbl::iq2xs_grid;

    const uint8_t *r0 = w_base, *r1 = w_base + row_b, *r2 = w_base + row_b * 2, *r3 = w_base + row_b * 3;
    __m128 acc[Lanes ? Lanes : 8];
    for (int c = 0; c < n; ++c) acc[c] = _mm_setzero_ps();

    auto load_2g = [&](const uint8_t *p, int g, __m512i &w, __mmask64 &m) {
        uint16_t v[8];
        memcpy(v, p + 2 + 8 * g, 16);
        w = v_load8_u64(
            tbl + (v[0] & 511u), tbl + (v[1] & 511u), tbl + (v[2] & 511u), tbl + (v[3] & 511u),
            tbl + (v[4] & 511u), tbl + (v[5] & 511u), tbl + (v[6] & 511u), tbl + (v[7] & 511u));
        const uint64_t sm = uint64_t(kSign7[v[0] >> 9])
                          | (uint64_t(kSign7[v[1] >> 9]) << 8)
                          | (uint64_t(kSign7[v[2] >> 9]) << 16)
                          | (uint64_t(kSign7[v[3] >> 9]) << 24)
                          | (uint64_t(kSign7[v[4] >> 9]) << 32)
                          | (uint64_t(kSign7[v[5] >> 9]) << 40)
                          | (uint64_t(kSign7[v[6] >> 9]) << 48)
                          | (uint64_t(kSign7[v[7] >> 9]) << 56);
        m = static_cast<__mmask64>(sm);
    };

    for (int b = 0; b < nb; ++b) {
        const size_t off = size_t(b) * 74u;
        const uint8_t *p0 = r0 + off, *p1 = r1 + off, *p2 = r2 + off, *p3 = r3 + off;
        if (b + 8 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 592), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 592), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 592), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 592), _MM_HINT_T0);
        }
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char *>(p0 + 74), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p1 + 74), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p2 + 74), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(p3 + 74), _MM_HINT_T0);
        }
        const __m128 vd = _mm_mul_ps(v_half4(p0, p1, p2, p3), quarter);
        for (int g = 0; g < 8; g += 2) {
            __m512i w0, w1, w2, w3;
            __mmask64 m0, m1, m2, m3;
            load_2g(p0, g, w0, m0);
            load_2g(p1, g, w1, m1);
            load_2g(p2, g, w2, m2);
            load_2g(p3, g, w3, m3);
            const uint8_t s00 = p0[66 + g], s10 = p1[66 + g], s20 = p2[66 + g], s30 = p3[66 + g];
            const uint8_t s01 = p0[67 + g], s11 = p1[67 + g], s21 = p2[67 + g], s31 = p3[67 + g];
            const __m128 sc0_g0 = _mm_mul_ps(vd, _mm_add_ps(half_v, _mm_cvtepi32_ps(_mm_set_epi32(s30 & 15, s20 & 15, s10 & 15, s00 & 15))));
            const __m128 sc1_g0 = _mm_mul_ps(vd, _mm_add_ps(half_v, _mm_cvtepi32_ps(_mm_set_epi32(s30 >> 4, s20 >> 4, s10 >> 4, s00 >> 4))));
            const __m128 sc0_g1 = _mm_mul_ps(vd, _mm_add_ps(half_v, _mm_cvtepi32_ps(_mm_set_epi32(s31 & 15, s21 & 15, s11 & 15, s01 & 15))));
            const __m128 sc1_g1 = _mm_mul_ps(vd, _mm_add_ps(half_v, _mm_cvtepi32_ps(_mm_set_epi32(s31 >> 4, s21 >> 4, s11 >> 4, s01 >> 4))));
            const int j0 = (b << 3) + g;
            const int j1 = j0 + 1;
            for (int c = 0; c < n; ++c) {
                const CpuQAct32 &a0 = act_ptrs[c][j0];
                const CpuQAct32 &a1 = act_ptrs[c][j1];
                const __m512i x64 = v_load_x64(a0, a1);
                const __m512i neg_x64 = _mm512_sub_epi8(zero, x64);
                __m512 fs = _mm512_cvtepi32_ps(v_hsum16_4rows(
                    _mm512_dpbusd_epi32(zero, w0, _mm512_mask_mov_epi8(x64, m0, neg_x64)),
                    _mm512_dpbusd_epi32(zero, w1, _mm512_mask_mov_epi8(x64, m1, neg_x64)),
                    _mm512_dpbusd_epi32(zero, w2, _mm512_mask_mov_epi8(x64, m2, neg_x64)),
                    _mm512_dpbusd_epi32(zero, w3, _mm512_mask_mov_epi8(x64, m3, neg_x64))));
                __m256 flo = _mm512_castps512_ps256(fs);
                __m256 fhi = _mm512_extractf32x8_ps(fs, 1);
                __m128 p_g0 = _mm_fmadd_ps(sc1_g0, _mm256_extractf128_ps(flo, 1),
                                           _mm_mul_ps(sc0_g0, _mm256_castps256_ps128(flo)));
                acc[c] = _mm_fmadd_ps(_mm_set1_ps(a0.scale), p_g0, acc[c]);
                __m128 p_g1 = _mm_fmadd_ps(sc1_g1, _mm256_extractf128_ps(fhi, 1),
                                           _mm_mul_ps(sc0_g1, _mm256_castps256_ps128(fhi)));
                acc[c] = _mm_fmadd_ps(_mm_set1_ps(a1.scale), p_g1, acc[c]);
            }
        }
    }
    v_store_out4<Lanes>(acc, C, out4);
}

template <int Lanes>
static void vnni_q4_0_4rows(
    const uint8_t *w_base, size_t row_b, int K,
    const CpuQAct32 *const *act_ptrs, int C, float out4[4][8]) {
    const int n = Lanes ? Lanes : C;
    const int nb = K >> 5;
    const __m512i zero = _mm512_setzero_si512();
    const __m128i mask_0f = _mm_set1_epi8(0x0F);

    const uint8_t *r0 = w_base, *r1 = w_base + row_b, *r2 = w_base + row_b * 2, *r3 = w_base + row_b * 3;
    __m128 acc[Lanes ? Lanes : 8];
    for (int c = 0; c < n; ++c) acc[c] = _mm_setzero_ps();

    auto unpack_2blk = [&](const uint8_t *p) -> __m512i {
        __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 2));
        __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 20));
        __m256i u0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(a, 4), mask_0f), _mm_and_si128(a, mask_0f));
        __m256i u1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(b, 4), mask_0f), _mm_and_si128(b, mask_0f));
        return _mm512_inserti64x4(_mm512_castsi256_si512(u0), u1, 1);
    };

    for (int j = 0; j < nb; j += 2) {
        const size_t off = size_t(j) * 18u;
        const uint8_t *p0 = r0 + off, *p1 = r1 + off, *p2 = r2 + off, *p3 = r3 + off;
        const __m128 vd0 = v_half4(p0, p1, p2, p3);
        const __m128 vd1 = v_half4(p0 + 18, p1 + 18, p2 + 18, p3 + 18);
        const __m512i w0 = unpack_2blk(p0), w1 = unpack_2blk(p1), w2 = unpack_2blk(p2), w3 = unpack_2blk(p3);
        for (int c = 0; c < n; ++c) {
            const CpuQAct32 &a0 = act_ptrs[c][j];
            const CpuQAct32 &a1 = act_ptrs[c][j + 1];
            const __m512i x64 = v_load_x64(a0, a1);
            __m128i vg0, vg1;
            v_hsum32_4rows(
                _mm512_dpbusd_epi32(zero, w0, x64), _mm512_dpbusd_epi32(zero, w1, x64),
                _mm512_dpbusd_epi32(zero, w2, x64), _mm512_dpbusd_epi32(zero, w3, x64), vg0, vg1);
            __m128 f0 = _mm_cvtepi32_ps(_mm_sub_epi32(vg0, _mm_set1_epi32(8 * a0.sum_all)));
            __m128 f1 = _mm_cvtepi32_ps(_mm_sub_epi32(vg1, _mm_set1_epi32(8 * a1.sum_all)));
            acc[c] = _mm_add_ps(acc[c], _mm_mul_ps(_mm_mul_ps(vd0, _mm_set1_ps(a0.scale)), f0));
            acc[c] = _mm_add_ps(acc[c], _mm_mul_ps(_mm_mul_ps(vd1, _mm_set1_ps(a1.scale)), f1));
        }
    }
    v_store_out4<Lanes>(acc, C, out4);
}

// ============================================================================
// 14. Q8_0 (type 8) — Exact 0-ULP VNNI via (w ^ 0x80) - 128 * sum_all (34B / 32 elems)
// ============================================================================
template <int Lanes>
static void vnni_q8_0_4rows(
    const uint8_t *w_base, size_t row_b, int K,
    const CpuQAct32 *const *act_ptrs, int C, float out4[4][8]) {
    const int n = Lanes ? Lanes : C;
    const int nb = K >> 5;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i bias80 = _mm512_set1_epi8(char(0x80));

    const uint8_t *r0 = w_base, *r1 = w_base + row_b, *r2 = w_base + row_b * 2, *r3 = w_base + row_b * 3;
    __m128 acc[Lanes ? Lanes : 8];
    for (int c = 0; c < n; ++c) acc[c] = _mm_setzero_ps();

    auto load_2blk_u8 = [&](const uint8_t *p) -> __m512i {
        __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 2));
        __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 36));
        return _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(b0), b1, 1), bias80);
    };

    for (int j = 0; j < nb; j += 2) {
        const size_t off = size_t(j) * 34u;
        const uint8_t *p0 = r0 + off, *p1 = r1 + off, *p2 = r2 + off, *p3 = r3 + off;
        const __m128 vd0 = v_half4(p0, p1, p2, p3);
        const __m128 vd1 = v_half4(p0 + 34, p1 + 34, p2 + 34, p3 + 34);
        const __m512i w0 = load_2blk_u8(p0), w1 = load_2blk_u8(p1), w2 = load_2blk_u8(p2), w3 = load_2blk_u8(p3);
        for (int c = 0; c < n; ++c) {
            const CpuQAct32 &a0 = act_ptrs[c][j];
            const CpuQAct32 &a1 = act_ptrs[c][j + 1];
            const __m512i x64 = v_load_x64(a0, a1);
            __m128i vg0, vg1;
            v_hsum32_4rows(
                _mm512_dpbusd_epi32(zero, w0, x64), _mm512_dpbusd_epi32(zero, w1, x64),
                _mm512_dpbusd_epi32(zero, w2, x64), _mm512_dpbusd_epi32(zero, w3, x64), vg0, vg1);
            __m128 f0 = _mm_cvtepi32_ps(_mm_sub_epi32(vg0, _mm_set1_epi32(a0.sum_all << 7)));
            __m128 f1 = _mm_cvtepi32_ps(_mm_sub_epi32(vg1, _mm_set1_epi32(a1.sum_all << 7)));
            acc[c] = _mm_fmadd_ps(_mm_mul_ps(vd0, _mm_set1_ps(a0.scale)), f0, acc[c]);
            acc[c] = _mm_fmadd_ps(_mm_mul_ps(vd1, _mm_set1_ps(a1.scale)), f1, acc[c]);
        }
    }
    v_store_out4<Lanes>(acc, C, out4);
}

// ============================================================================
// 15. MXFP4 (type 39) — E8M0 + FP4 E2M1 (17B / 32 elems, 0-ULP VNNI!)
// ============================================================================
static const uint8_t kFP4_MAG[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, 1, 2, 3, 4, 6, 8, 12
};
static inline float v_e8m0_half(uint8_t e) {
    uint32_t u = (e > 1u) ? ((uint32_t(e) - 1u) << 23) : (1u << (21u + uint32_t(e)));
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}
static inline float v_fp8_half(uint8_t v) {
    if (v == 127u) return 0.0f;
    int e = (v >> 3) & 15;
    unsigned m = v & 7;
    float mag = ldexpf(float(m + (e ? 8 : 0)), (e ? e : 1) - 11);
    return (v & 128u) ? -mag : mag;
}

template <int Lanes>
static void vnni_mxfp4_4rows(
    const uint8_t *w_base, size_t row_b, int K,
    const CpuQAct32 *const *act_ptrs, int C, float out4[4][8]) {
    const int n = Lanes ? Lanes : C;
    const int nb = K >> 5;
    const __m512i zero = _mm512_setzero_si512();
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m512i eight64 = _mm512_set1_epi8(8);
    const __m512i lut_mag = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kFP4_MAG)));

    const uint8_t *r0 = w_base, *r1 = w_base + row_b, *r2 = w_base + row_b * 2, *r3 = w_base + row_b * 3;
    __m128 acc[Lanes ? Lanes : 8];
    for (int c = 0; c < n; ++c) acc[c] = _mm_setzero_ps();

    auto unpack_2blk = [&](const uint8_t *p, __m512i &mag, __mmask64 &neg) {
        __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 1));
        __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 18));
        __m256i u0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(a, 4), mask_0f), _mm_and_si128(a, mask_0f));
        __m256i u1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(b, 4), mask_0f), _mm_and_si128(b, mask_0f));
        __m512i nib64 = _mm512_inserti64x4(_mm512_castsi256_si512(u0), u1, 1);
        mag = _mm512_shuffle_epi8(lut_mag, nib64);
        neg = _mm512_test_epi8_mask(nib64, eight64);
    };

    for (int j = 0; j < nb; j += 2) {
        const size_t off = size_t(j) * 17u;
        const uint8_t *p0 = r0 + off, *p1 = r1 + off, *p2 = r2 + off, *p3 = r3 + off;
        const __m128 vd0 = _mm_set_ps(v_e8m0_half(p3[0]),  v_e8m0_half(p2[0]),  v_e8m0_half(p1[0]),  v_e8m0_half(p0[0]));
        const __m128 vd1 = _mm_set_ps(v_e8m0_half(p3[17]), v_e8m0_half(p2[17]), v_e8m0_half(p1[17]), v_e8m0_half(p0[17]));
        __m512i w0, w1, w2, w3;
        __mmask64 m0, m1, m2, m3;
        unpack_2blk(p0, w0, m0); unpack_2blk(p1, w1, m1); unpack_2blk(p2, w2, m2); unpack_2blk(p3, w3, m3);
        for (int c = 0; c < n; ++c) {
            const CpuQAct32 &a0 = act_ptrs[c][j];
            const CpuQAct32 &a1 = act_ptrs[c][j + 1];
            const __m512i x64 = v_load_x64(a0, a1);
            const __m512i nx64 = _mm512_sub_epi8(zero, x64);
            __m128i vg0, vg1;
            v_hsum32_4rows(
                _mm512_dpbusd_epi32(zero, w0, _mm512_mask_mov_epi8(x64, m0, nx64)),
                _mm512_dpbusd_epi32(zero, w1, _mm512_mask_mov_epi8(x64, m1, nx64)),
                _mm512_dpbusd_epi32(zero, w2, _mm512_mask_mov_epi8(x64, m2, nx64)),
                _mm512_dpbusd_epi32(zero, w3, _mm512_mask_mov_epi8(x64, m3, nx64)), vg0, vg1);
            acc[c] = _mm_fmadd_ps(_mm_mul_ps(vd0, _mm_set1_ps(a0.scale)), _mm_cvtepi32_ps(vg0), acc[c]);
            acc[c] = _mm_fmadd_ps(_mm_mul_ps(vd1, _mm_set1_ps(a1.scale)), _mm_cvtepi32_ps(vg1), acc[c]);
        }
    }
    v_store_out4<Lanes>(acc, C, out4);
}

// ============================================================================
// 16. NVFP4 (type 40) — 4x FP8 E4M3 scales + 64x FP4 E2M1 (36B / 64 elems!)
// ============================================================================
template <int Lanes>
static void vnni_nvfp4_4rows(
    const uint8_t *w_base, size_t row_b, int K,
    const CpuQAct32 *const *act_ptrs, int C, float out4[4][8]) {
    const int n = Lanes ? Lanes : C;
    const int nb = K >> 6;
    const __m512i zero = _mm512_setzero_si512();
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m512i eight64 = _mm512_set1_epi8(8);
    const __m512i lut_mag = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kFP4_MAG)));

    const uint8_t *r0 = w_base, *r1 = w_base + row_b, *r2 = w_base + row_b * 2, *r3 = w_base + row_b * 3;
    __m128 acc[Lanes ? Lanes : 8];
    for (int c = 0; c < n; ++c) acc[c] = _mm_setzero_ps();

    auto unpack_blk64 = [&](const uint8_t *p, __m512i &mag, __mmask64 &neg) {
        // 4 groups of 16 elems: each group g in 0..3 has 8 bytes -> [lo0..7, hi0..7]
        auto g16 = [&](const uint8_t *src) -> __m128i {
            __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src));
            __m128i lo = _mm_and_si128(raw, mask_0f);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
            return _mm_unpacklo_epi64(lo, hi);
        };
        __m256i y0 = _mm256_set_m128i(g16(p + 12), g16(p + 4));
        __m256i y1 = _mm256_set_m128i(g16(p + 28), g16(p + 20));
        __m512i nib64 = _mm512_inserti64x4(_mm512_castsi256_si512(y0), y1, 1);
        mag = _mm512_shuffle_epi8(lut_mag, nib64);
        neg = _mm512_test_epi8_mask(nib64, eight64);
    };

    for (int b = 0; b < nb; ++b) {
        const size_t off = size_t(b) * 36u;
        const uint8_t *p0 = r0 + off, *p1 = r1 + off, *p2 = r2 + off, *p3 = r3 + off;
        const __m128 s0 = _mm_set_ps(v_fp8_half(p3[0]), v_fp8_half(p2[0]), v_fp8_half(p1[0]), v_fp8_half(p0[0]));
        const __m128 s1 = _mm_set_ps(v_fp8_half(p3[1]), v_fp8_half(p2[1]), v_fp8_half(p1[1]), v_fp8_half(p0[1]));
        const __m128 s2 = _mm_set_ps(v_fp8_half(p3[2]), v_fp8_half(p2[2]), v_fp8_half(p1[2]), v_fp8_half(p0[2]));
        const __m128 s3 = _mm_set_ps(v_fp8_half(p3[3]), v_fp8_half(p2[3]), v_fp8_half(p1[3]), v_fp8_half(p0[3]));
        __m512i w0, w1, w2, w3;
        __mmask64 m0, m1, m2, m3;
        unpack_blk64(p0, w0, m0); unpack_blk64(p1, w1, m1); unpack_blk64(p2, w2, m2); unpack_blk64(p3, w3, m3);
        const int j0 = b << 1;
        const int j1 = j0 + 1;
        for (int c = 0; c < n; ++c) {
            const CpuQAct32 &a0 = act_ptrs[c][j0];
            const CpuQAct32 &a1 = act_ptrs[c][j1];
            const __m512i x64 = v_load_x64(a0, a1);
            const __m512i nx64 = _mm512_sub_epi8(zero, x64);
            __m512 fs = _mm512_cvtepi32_ps(v_hsum16_4rows(
                _mm512_dpbusd_epi32(zero, w0, _mm512_mask_mov_epi8(x64, m0, nx64)),
                _mm512_dpbusd_epi32(zero, w1, _mm512_mask_mov_epi8(x64, m1, nx64)),
                _mm512_dpbusd_epi32(zero, w2, _mm512_mask_mov_epi8(x64, m2, nx64)),
                _mm512_dpbusd_epi32(zero, w3, _mm512_mask_mov_epi8(x64, m3, nx64))));
            __m256 flo = _mm512_castps512_ps256(fs);
            __m256 fhi = _mm512_extractf32x8_ps(fs, 1);
            __m128 p_g0 = _mm_fmadd_ps(s1, _mm256_extractf128_ps(flo, 1), _mm_mul_ps(s0, _mm256_castps256_ps128(flo)));
            __m128 p_g1 = _mm_fmadd_ps(s3, _mm256_extractf128_ps(fhi, 1), _mm_mul_ps(s2, _mm256_castps256_ps128(fhi)));
            acc[c] = _mm_fmadd_ps(_mm_set1_ps(a0.scale), p_g0, acc[c]);
            acc[c] = _mm_fmadd_ps(_mm_set1_ps(a1.scale), p_g1, acc[c]);
        }
    }
    v_store_out4<Lanes>(acc, C, out4);
}

template<int L>
static inline void iq2s_deposit(const uint8_t *base, size_t stride, int k,
        const CpuQAct32 *const *x, int n,float y[4][8]) {
    vnni_iq2_s_4rows<L,true>(base,stride,k,x,n,y);
}
template<int L>
static inline void iq2xxs_deposit(const uint8_t *base, size_t stride, int k,
        const CpuQAct32 *const *x, int n,float y[4][8]) {
    vnni_iq2_xxs_4rows<L,true>(base,stride,k,x,n,y);
}

template<int L>
static inline void iq4_scale_lanes(const uint8_t *base, size_t stride, int k,
        const CpuQAct32 *const *x, int n,float y[4][8]) {
    vnni_iq4_xs_4rows<L,true>(base,stride,k,x,n,y);
}

#define DISPATCH_C(FN) \
    switch (C) { \
    case 1: FN<1>(w_base, row_b, K, act_ptrs, 1, out4); return true; \
    case 2: FN<2>(w_base, row_b, K, act_ptrs, 2, out4); return true; \
    case 3: FN<3>(w_base, row_b, K, act_ptrs, 3, out4); return true; \
    case 4: FN<4>(w_base, row_b, K, act_ptrs, 4, out4); return true; \
    case 5: FN<5>(w_base, row_b, K, act_ptrs, 5, out4); return true; \
    case 6: FN<6>(w_base, row_b, K, act_ptrs, 6, out4); return true; \
    case 7: FN<7>(w_base, row_b, K, act_ptrs, 7, out4); return true; \
    case 8: FN<8>(w_base, row_b, K, act_ptrs, 8, out4); return true; \
    default: FN<0>(w_base, row_b, K, act_ptrs, C, out4); return true; \
    }

bool vnni_dot_4rows(
    int ty, const uint8_t *w_base, size_t row_b, int K,
    const CpuQAct32 *const *act_ptrs, int C, float out4[4][8], unsigned iq_pack) {
    if ((K & 63) != 0 || C<1 || C>8) return false;
    if (ty==23 && (iq_pack&4) && !(K & 255)) { DISPATCH_C(iq4_scale_lanes); }
    if ((iq_pack&3) && !(K & 255) && cpu_iq_deposit()) {
        if (ty==22 && (iq_pack&1)) { DISPATCH_C(iq2s_deposit); }
        if (ty==16 && (iq_pack&2)) { DISPATCH_C(iq2xxs_deposit); }
    }
    switch (ty) {
    case 42: DISPATCH_C(vnni_q2_0_4rows);
    case 22: if (K & 255) return false; DISPATCH_C(vnni_iq2_s_4rows);
    case 16: if (K & 255) return false; DISPATCH_C(vnni_iq2_xxs_4rows);
    case 29: if (K & 255) return false; DISPATCH_C(vnni_iq1_m_4rows);
    case 23: if (K & 255) return false; DISPATCH_C(vnni_iq4_xs_4rows);
    case 12: if (K & 255) return false; DISPATCH_C(vnni_q4_k_4rows);
    case 13: if (K & 255) return false; DISPATCH_C(vnni_q5_k_4rows);
    case 14: if (K & 255) return false; DISPATCH_C(vnni_q6_k_4rows);
    case 11: if (K & 255) return false; DISPATCH_C(vnni_q3_k_4rows);
    case 21: if (K & 255) return false; DISPATCH_C(vnni_iq3_s_4rows);
    case 18: if (K & 255) return false; DISPATCH_C(vnni_iq3_xxs_4rows);
    case 17: if (K & 255) return false; DISPATCH_C(vnni_iq2_xs_4rows);
    case 2:  DISPATCH_C(vnni_q4_0_4rows);
    case 8:  DISPATCH_C(vnni_q8_0_4rows);
    case 39: DISPATCH_C(vnni_mxfp4_4rows);
    case 40: DISPATCH_C(vnni_nvfp4_4rows);
    default: return false;
    }
}

bool vnni_dot_1row(
    int ty, const uint8_t *w_row, int K,
    const CpuQAct32 *const *act_ptrs, int C, float *out) {
    // Reuse exact 4-row kernel with row_b=0 for single-row calls (e.g. test_iq2 / odd tails)
    float out4[4][8];
    if (!vnni_dot_4rows(ty, w_row, 0, K, act_ptrs, C, out4)) return false;
    for (int c = 0; c < C; ++c) out[c] = out4[0][c];
    return true;
}

#undef DISPATCH_C

#else // Compiled without AVX-512 flags

bool cpu_iq_deposit() { return false; }
bool vnni_dot_4rows(int, const uint8_t *, size_t, int, const CpuQAct32 *const *, int, float[4][8], unsigned) { return false; }
bool vnni_dot_1row(int, const uint8_t *, int, const CpuQAct32 *const *, int, float *) { return false; }

#endif // __AVX512F__

} // namespace qwen4
} // namespace wizza

#else // Non-x86_64 (e.g. ARM64 DGX Spark GB10)

namespace wizza {
namespace qwen4 {
bool cpu_has_avx512_vnni() { return false; }
bool cpu_iq_deposit() { return false; }
bool vnni_dot_4rows(int, const uint8_t *, size_t, int, const CpuQAct32 *const *, int, float[4][8], unsigned) { return false; }
bool vnni_dot_1row(int, const uint8_t *, int, const CpuQAct32 *const *, int, float *) { return false; }
} // namespace qwen4
} // namespace wizza

#endif
