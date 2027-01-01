// Wizza Native Nemo — AVX-512 VNNI Host Expert Kernels.
// Compiled ONLY as a separate host translation unit with AVX-512F/BW/VL/DQ/VNNI + F16C + FMA.
// NEVER pass /arch:AVX512 to nemo.cu.
// Preserves exact CUDA lane/tree reduction order (reduce32_cuda_order) and FTZ/DAZ math.

#include "nemo_cpu_vnni.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(_M_X64) || defined(__x86_64__)
#if defined(_MSC_VER)
#include <intrin.h>
#include <immintrin.h>
#else
#include <cpuid.h>
#include <immintrin.h>
#endif
#endif

namespace nemo {
namespace vnni {

#if defined(_M_X64) || defined(__x86_64__)

static bool probe_avx512_vnni() {
    if (const char *ev = std::getenv("WIZZA_CPU_ISA")) {
        if (std::strcmp(ev, "avx2") == 0 || std::strcmp(ev, "AVX2") == 0 ||
            std::strcmp(ev, "scalar") == 0 || std::strcmp(ev, "SCALAR") == 0) {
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
    // Require XMM(1), YMM(2), opmask(5), ZMM_Hi256(6), Hi16_ZMM(7) -> 0xE6.
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) return false;
    const bool avx512f    = ((info7[1] >> 16) & 1) != 0;
    const bool avx512dq   = ((info7[1] >> 17) & 1) != 0;
    const bool avx512bw   = ((info7[1] >> 30) & 1) != 0;
    const bool avx512vl   = ((info7[1] >> 31) & 1) != 0;
    const bool avx512vnni = ((info7[2] >> 11) & 1) != 0;
    return avx512f && avx512dq && avx512bw && avx512vl && avx512vnni;
}

#endif // x86_64

bool has_avx512_vnni() {
#if (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    static const bool ok = probe_avx512_vnni();
    return ok;
#else
    return false;
#endif
}

#if (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)

namespace tbl {
#undef WIZZA_GGUF_QUAL
#define WIZZA_GGUF_QUAL
#include "gguf_numbers.cuh"
#undef WIZZA_GGUF_QUAL
} // namespace tbl

static constexpr uint8_t SIGN7_LUT[128] = {
    0x00,0x81,0x82,0x03,0x84,0x05,0x06,0x87,0x88,0x09,0x0a,0x8b,0x0c,0x8d,0x8e,0x0f,
    0x90,0x11,0x12,0x93,0x14,0x95,0x96,0x17,0x18,0x99,0x9a,0x1b,0x9c,0x1d,0x1e,0x9f,
    0xa0,0x21,0x22,0xa3,0x24,0xa5,0xa6,0x27,0x28,0xa9,0xaa,0x2b,0xac,0x2d,0x2e,0xaf,
    0x30,0xb1,0xb2,0x33,0xb4,0x35,0x36,0xb7,0xb8,0x39,0x3a,0xbb,0x3c,0xbd,0xbe,0x3f,
    0xc0,0x41,0x42,0xc3,0x44,0xc5,0xc6,0x47,0x48,0xc9,0xca,0x4b,0xcc,0x4d,0x4e,0xcf,
    0x50,0xd1,0xd2,0x53,0xd4,0x55,0x56,0xd7,0xd8,0x59,0x5a,0xdb,0x5c,0xdd,0xde,0x5f,
    0x60,0xe1,0xe2,0x63,0xe4,0x65,0x66,0xe7,0xe8,0x69,0x6a,0xeb,0x6c,0xed,0xee,0x6f,
    0xf0,0x71,0x72,0xf3,0x74,0xf5,0xf6,0x77,0x78,0xf9,0xfa,0x7b,0xfc,0x7d,0x7e,0xff,
};

static inline uint16_t u16(const uint8_t *p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}
static inline uint32_t u32(const uint8_t *p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
static inline float f16_ss(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(h))));
}
static inline float fma_ss(float a, float b, float c) {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
}

// Exact tree order of reduce32_cuda_order:
//   p[i]=a[i]+a[i+16]; q[i]=p[i]+p[i+8]; r[i]=q[i]+q[i+4]; u[i]=r[i]+r[i+2]; u[0]+u[1]
static inline float reduce32_exact(const float lane_acc[32]) {
    __m512 a0 = _mm512_load_ps(lane_acc);
    __m512 a1 = _mm512_load_ps(lane_acc + 16);
    __m512 p = _mm512_add_ps(a0, a1);
    __m256 q = _mm256_add_ps(_mm512_castps512_ps256(p), _mm512_extractf32x8_ps(p, 1));
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(q), _mm256_extractf128_ps(q, 1));
    __m128 u = _mm_add_ps(r, _mm_movehl_ps(r, r));
    return _mm_cvtss_f32(_mm_add_ss(u, _mm_shuffle_ps(u, u, 0x55)));
}

// Loads two consecutive ActView q[8] blocks (64 int8 bytes) into one ZMM.
static inline __m512i load_act_pair(const ActView *aj) {
    __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(aj[0].q));
    __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(aj[1].q));
    return _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1);
}

// Negates int8 bytes selected by 64-bit sign mask. Act values are clamped to [-127, 127].
static inline __m512i apply_signs_64(__m512i x64, uint64_t sign_mask64) {
    const __mmask64 neg = _cvtu64_mask64(sign_mask64);
    const __m512i xneg = _mm512_sub_epi8(_mm512_setzero_si512(), x64);
    return _mm512_mask_mov_epi8(x64, neg, xneg);
}

static inline float dot_iq2xxs_vnni(const uint8_t *row, const ActView *act, int n) {
    alignas(64) float lane_acc[32] = {};
    alignas(64) int32_t z[16];
    const int nb = n / 256;
    const __m512i zero = _mm512_setzero_si512();
    for (int sb = 0; sb < nb; ++sb) {
        const uint8_t *b = row + sb * 66;
        const float bd = f16_ss(u16(b)) * 0.25f;
        const int lane_base = (sb & 3) * 8;
        const ActView *ab = act + sb * 8;
        for (int u = 0; u < 8; u += 2) {
            const uint8_t *qa = b + 2 + 8 * u;
            const uint8_t *qb = qa + 8;
            const uint32_t idx_a = u32(qa), bits_a = u32(qa + 4);
            const uint32_t idx_b = u32(qb), bits_b = u32(qb + 4);
            const float da = bd * (0.5f + float(bits_a >> 28));
            const float db = bd * (0.5f + float(bits_b >> 28));

            const uint64_t g0 = tbl::iq2xxs_grid[idx_a & 255u];
            const uint64_t g1 = tbl::iq2xxs_grid[(idx_a >> 8) & 255u];
            const uint64_t g2 = tbl::iq2xxs_grid[(idx_a >> 16) & 255u];
            const uint64_t g3 = tbl::iq2xxs_grid[(idx_a >> 24) & 255u];
            const uint64_t g4 = tbl::iq2xxs_grid[idx_b & 255u];
            const uint64_t g5 = tbl::iq2xxs_grid[(idx_b >> 8) & 255u];
            const uint64_t g6 = tbl::iq2xxs_grid[(idx_b >> 16) & 255u];
            const uint64_t g7 = tbl::iq2xxs_grid[(idx_b >> 24) & 255u];
            const __m512i vg = _mm512_set_epi64(
                int64_t(g7), int64_t(g6), int64_t(g5), int64_t(g4),
                int64_t(g3), int64_t(g2), int64_t(g1), int64_t(g0));

            const uint32_t sa = uint32_t(SIGN7_LUT[bits_a & 127u]) |
                                (uint32_t(SIGN7_LUT[(bits_a >> 7) & 127u]) << 8) |
                                (uint32_t(SIGN7_LUT[(bits_a >> 14) & 127u]) << 16) |
                                (uint32_t(SIGN7_LUT[(bits_a >> 21) & 127u]) << 24);
            const uint32_t sb_m = uint32_t(SIGN7_LUT[bits_b & 127u]) |
                                  (uint32_t(SIGN7_LUT[(bits_b >> 7) & 127u]) << 8) |
                                  (uint32_t(SIGN7_LUT[(bits_b >> 14) & 127u]) << 16) |
                                  (uint32_t(SIGN7_LUT[(bits_b >> 21) & 127u]) << 24);
            const __m512i xa = apply_signs_64(load_act_pair(ab + u), uint64_t(sa) | (uint64_t(sb_m) << 32));
            const __m512i p32 = _mm512_dpbusd_epi32(zero, vg, xa);
            _mm512_store_si512(reinterpret_cast<__m512i *>(z), p32);

            const int za0 = z[0] + z[1], za1 = z[2] + z[3], za2 = z[4] + z[5], za3 = z[6] + z[7];
            const int zb0 = z[8] + z[9], zb1 = z[10] + z[11], zb2 = z[12] + z[13], zb3 = z[14] + z[15];
            const float sa_f = fma_ss(float(za3), da, fma_ss(float(za2), da, fma_ss(float(za1), da, float(za0) * da)));
            const float sb_f = fma_ss(float(zb3), db, fma_ss(float(zb2), db, fma_ss(float(zb1), db, float(zb0) * db)));
            lane_acc[lane_base + u]     = fma_ss(sa_f, ab[u].scale,     lane_acc[lane_base + u]);
            lane_acc[lane_base + u + 1] = fma_ss(sb_f, ab[u + 1].scale, lane_acc[lane_base + u + 1]);
        }
    }
    return reduce32_exact(lane_acc);
}

static inline float dot_iq2xxs_pair_vnni_4rows(
    const uint8_t *r0, const uint8_t *r1, const uint8_t *r2, const uint8_t *r3,
    const __m512i *acts, const ActView *act, int nb, int row_idx, float *y) {
    alignas(64) float acc[4][32] = {};
    alignas(64) int32_t z[16];
    const uint8_t *rows[4] = {r0, r1, r2, r3};
    const __m512i zero = _mm512_setzero_si512();
    for (int sb = 0; sb < nb; ++sb) {
        const int lane_base = (sb & 3) * 8;
        const ActView *ab = act + sb * 8;
        const __m512i *ax = acts + sb * 4;
        for (int u = 0; u < 8; u += 2) {
            const __m512i x64 = ax[u >> 1];
            const __m512i xneg = _mm512_sub_epi8(zero, x64);
            const float asc0 = ab[u].scale;
            const float asc1 = ab[u + 1].scale;
            for (int r = 0; r < 4; ++r) {
                const uint8_t *b = rows[r] + sb * 66;
                const float bd = f16_ss(u16(b)) * 0.25f;
                const uint8_t *qa = b + 2 + 8 * u;
                const uint8_t *qb = qa + 8;
                const uint32_t idx_a = u32(qa), bits_a = u32(qa + 4);
                const uint32_t idx_b = u32(qb), bits_b = u32(qb + 4);
                const float da = bd * (0.5f + float(bits_a >> 28));
                const float db = bd * (0.5f + float(bits_b >> 28));
                const __m512i vg = _mm512_set_epi64(
                    int64_t(tbl::iq2xxs_grid[(idx_b >> 24) & 255u]),
                    int64_t(tbl::iq2xxs_grid[(idx_b >> 16) & 255u]),
                    int64_t(tbl::iq2xxs_grid[(idx_b >> 8) & 255u]),
                    int64_t(tbl::iq2xxs_grid[idx_b & 255u]),
                    int64_t(tbl::iq2xxs_grid[(idx_a >> 24) & 255u]),
                    int64_t(tbl::iq2xxs_grid[(idx_a >> 16) & 255u]),
                    int64_t(tbl::iq2xxs_grid[(idx_a >> 8) & 255u]),
                    int64_t(tbl::iq2xxs_grid[idx_a & 255u]));
                const uint32_t sa = uint32_t(SIGN7_LUT[bits_a & 127u]) |
                                    (uint32_t(SIGN7_LUT[(bits_a >> 7) & 127u]) << 8) |
                                    (uint32_t(SIGN7_LUT[(bits_a >> 14) & 127u]) << 16) |
                                    (uint32_t(SIGN7_LUT[(bits_a >> 21) & 127u]) << 24);
                const uint32_t sb_m = uint32_t(SIGN7_LUT[bits_b & 127u]) |
                                      (uint32_t(SIGN7_LUT[(bits_b >> 7) & 127u]) << 8) |
                                      (uint32_t(SIGN7_LUT[(bits_b >> 14) & 127u]) << 16) |
                                      (uint32_t(SIGN7_LUT[(bits_b >> 21) & 127u]) << 24);
                const __mmask64 neg = _cvtu64_mask64(uint64_t(sa) | (uint64_t(sb_m) << 32));
                const __m512i xa = _mm512_mask_mov_epi8(x64, neg, xneg);
                const __m512i p32 = _mm512_dpbusd_epi32(zero, vg, xa);
                _mm512_store_si512(reinterpret_cast<__m512i *>(z), p32);
                const int za0 = z[0] + z[1], za1 = z[2] + z[3], za2 = z[4] + z[5], za3 = z[6] + z[7];
                const int zb0 = z[8] + z[9], zb1 = z[10] + z[11], zb2 = z[12] + z[13], zb3 = z[14] + z[15];
                const float sa_f = fma_ss(float(za3), da, fma_ss(float(za2), da, fma_ss(float(za1), da, float(za0) * da)));
                const float sb_f = fma_ss(float(zb3), db, fma_ss(float(zb2), db, fma_ss(float(zb1), db, float(zb0) * db)));
                acc[r][lane_base + u]     = fma_ss(sa_f, asc0, acc[r][lane_base + u]);
                acc[r][lane_base + u + 1] = fma_ss(sb_f, asc1, acc[r][lane_base + u + 1]);
            }
        }
    }
    for (int r = 0; r < 4; ++r) y[row_idx + r] = reduce32_exact(acc[r]);
    return y[row_idx];
}

static inline float dot_iq2xs_vnni(const uint8_t *row, const ActView *act, int n) {
    alignas(64) float lane_acc[32] = {};
    alignas(64) int32_t z[16];
    const int nb = n / 256;
    const __m512i zero = _mm512_setzero_si512();
    for (int sb = 0; sb < nb; ++sb) {
        const uint8_t *b = row + sb * 74;
        const float bd = f16_ss(u16(b)) * 0.25f;
        const int lane_base = (sb & 3) * 8;
        const ActView *ab = act + sb * 8;
        for (int u = 0; u < 8; u += 2) {
            const unsigned sc_a = b[66 + u], sc_b = b[66 + u + 1];
            const float da0 = bd * (0.5f + float(sc_a & 15u)), da1 = bd * (0.5f + float((sc_a >> 4) & 15u));
            const float db0 = bd * (0.5f + float(sc_b & 15u)), db1 = bd * (0.5f + float((sc_b >> 4) & 15u));
            const uint8_t *qa = b + 2 + 8 * u;
            const unsigned a0 = u16(qa), a1 = u16(qa + 2), a2 = u16(qa + 4), a3 = u16(qa + 6);
            const unsigned b0 = u16(qa + 8), b1 = u16(qa + 10), b2 = u16(qa + 12), b3 = u16(qa + 14);
            const __m512i vg = _mm512_set_epi64(
                int64_t(tbl::iq2xs_grid[b3 & 511u]), int64_t(tbl::iq2xs_grid[b2 & 511u]),
                int64_t(tbl::iq2xs_grid[b1 & 511u]), int64_t(tbl::iq2xs_grid[b0 & 511u]),
                int64_t(tbl::iq2xs_grid[a3 & 511u]), int64_t(tbl::iq2xs_grid[a2 & 511u]),
                int64_t(tbl::iq2xs_grid[a1 & 511u]), int64_t(tbl::iq2xs_grid[a0 & 511u]));
            const uint32_t sa = uint32_t(SIGN7_LUT[(a0 >> 9) & 127u]) |
                                (uint32_t(SIGN7_LUT[(a1 >> 9) & 127u]) << 8) |
                                (uint32_t(SIGN7_LUT[(a2 >> 9) & 127u]) << 16) |
                                (uint32_t(SIGN7_LUT[(a3 >> 9) & 127u]) << 24);
            const uint32_t sb_m = uint32_t(SIGN7_LUT[(b0 >> 9) & 127u]) |
                                  (uint32_t(SIGN7_LUT[(b1 >> 9) & 127u]) << 8) |
                                  (uint32_t(SIGN7_LUT[(b2 >> 9) & 127u]) << 16) |
                                  (uint32_t(SIGN7_LUT[(b3 >> 9) & 127u]) << 24);
            const __m512i xa = apply_signs_64(load_act_pair(ab + u), uint64_t(sa) | (uint64_t(sb_m) << 32));
            _mm512_store_si512(reinterpret_cast<__m512i *>(z), _mm512_dpbusd_epi32(zero, vg, xa));
            const int za0 = z[0] + z[1], za1 = z[2] + z[3], za2 = z[4] + z[5], za3 = z[6] + z[7];
            const int zb0 = z[8] + z[9], zb1 = z[10] + z[11], zb2 = z[12] + z[13], zb3 = z[14] + z[15];
            const float sa_f = fma_ss(float(za3), da1, fma_ss(float(za2), da1, fma_ss(float(za1), da0, float(za0) * da0)));
            const float sb_f = fma_ss(float(zb3), db1, fma_ss(float(zb2), db1, fma_ss(float(zb1), db0, float(zb0) * db0)));
            lane_acc[lane_base + u]     = fma_ss(sa_f, ab[u].scale,     lane_acc[lane_base + u]);
            lane_acc[lane_base + u + 1] = fma_ss(sb_f, ab[u + 1].scale, lane_acc[lane_base + u + 1]);
        }
    }
    return reduce32_exact(lane_acc);
}

static inline float dot_iq2s_vnni(const uint8_t *row, const ActView *act, int n) {
    alignas(64) float lane_acc[32] = {};
    alignas(64) int32_t z[16];
    const int nb = n / 256;
    const __m512i zero = _mm512_setzero_si512();
    for (int sb = 0; sb < nb; ++sb) {
        const uint8_t *b = row + sb * 82;
        const float bd = f16_ss(u16(b)) * 0.25f;
        const int lane_base = (sb & 3) * 8;
        const ActView *ab = act + sb * 8;
        for (int u = 0; u < 8; u += 2) {
            const unsigned qha = b[66 + u], sca = b[74 + u];
            const unsigned qhb = b[66 + u + 1], scb = b[74 + u + 1];
            const float da0 = bd * (0.5f + float(sca & 15u)), da1 = bd * (0.5f + float((sca >> 4) & 15u));
            const float db0 = bd * (0.5f + float(scb & 15u)), db1 = bd * (0.5f + float((scb >> 4) & 15u));
            const uint8_t *qla = b + 2 + 4 * u;
            const uint8_t *qlb = qla + 4;
            const __m512i vg = _mm512_set_epi64(
                int64_t(tbl::iq2s_grid[qlb[3] | (((qhb >> 6) & 3u) << 8)]),
                int64_t(tbl::iq2s_grid[qlb[2] | (((qhb >> 4) & 3u) << 8)]),
                int64_t(tbl::iq2s_grid[qlb[1] | (((qhb >> 2) & 3u) << 8)]),
                int64_t(tbl::iq2s_grid[qlb[0] | ((qhb & 3u) << 8)]),
                int64_t(tbl::iq2s_grid[qla[3] | (((qha >> 6) & 3u) << 8)]),
                int64_t(tbl::iq2s_grid[qla[2] | (((qha >> 4) & 3u) << 8)]),
                int64_t(tbl::iq2s_grid[qla[1] | (((qha >> 2) & 3u) << 8)]),
                int64_t(tbl::iq2s_grid[qla[0] | ((qha & 3u) << 8)]));
            const uint32_t sa = u32(b + 34 + 4 * u);
            const uint32_t sb_m = u32(b + 34 + 4 * (u + 1));
            const __m512i xa = apply_signs_64(load_act_pair(ab + u), uint64_t(sa) | (uint64_t(sb_m) << 32));
            _mm512_store_si512(reinterpret_cast<__m512i *>(z), _mm512_dpbusd_epi32(zero, vg, xa));
            const int za0 = z[0] + z[1], za1 = z[2] + z[3], za2 = z[4] + z[5], za3 = z[6] + z[7];
            const int zb0 = z[8] + z[9], zb1 = z[10] + z[11], zb2 = z[12] + z[13], zb3 = z[14] + z[15];
            const float sa_f = fma_ss(float(za3), da1, fma_ss(float(za2), da1, fma_ss(float(za1), da0, float(za0) * da0)));
            const float sb_f = fma_ss(float(zb3), db1, fma_ss(float(zb2), db1, fma_ss(float(zb1), db0, float(zb0) * db0)));
            lane_acc[lane_base + u]     = fma_ss(sa_f, ab[u].scale,     lane_acc[lane_base + u]);
            lane_acc[lane_base + u + 1] = fma_ss(sb_f, ab[u + 1].scale, lane_acc[lane_base + u + 1]);
        }
    }
    return reduce32_exact(lane_acc);
}

static inline float dot_iq1s_vnni(const uint8_t *row, const ActView *act, int n) {
    alignas(64) float lane_acc[32] = {};
    alignas(64) int32_t z[16];
    const int nb = n / 256;
    const __m512i zero = _mm512_setzero_si512();
    for (int sb = 0; sb < nb; ++sb) {
        const uint8_t *b = row + sb * 50;
        const float bd = f16_ss(u16(b));
        const int lane_base = (sb & 3) * 8;
        const ActView *ab = act + sb * 8;
        for (int g = 0; g < 8; g += 2) {
            const unsigned ma = u16(b + 34 + 2 * g);
            const unsigned mb = u16(b + 34 + 2 * (g + 1));
            const float sca = bd * float(1 + 2 * ((ma >> 12) & 7u));
            const float scb = bd * float(1 + 2 * ((mb >> 12) & 7u));
            const float dla = (ma >> 15) ? -0.125f : 0.125f;
            const float dlb = (mb >> 15) ? -0.125f : 0.125f;
            const uint8_t *qla = b + 2 + 4 * g;
            const uint8_t *qlb = qla + 4;
            const __m512i vg = _mm512_set_epi64(
                int64_t(tbl::iq1s_grid[qlb[3] | (((mb >> 9) & 7u) << 8)]),
                int64_t(tbl::iq1s_grid[qlb[2] | (((mb >> 6) & 7u) << 8)]),
                int64_t(tbl::iq1s_grid[qlb[1] | (((mb >> 3) & 7u) << 8)]),
                int64_t(tbl::iq1s_grid[qlb[0] | ((mb & 7u) << 8)]),
                int64_t(tbl::iq1s_grid[qla[3] | (((ma >> 9) & 7u) << 8)]),
                int64_t(tbl::iq1s_grid[qla[2] | (((ma >> 6) & 7u) << 8)]),
                int64_t(tbl::iq1s_grid[qla[1] | (((ma >> 3) & 7u) << 8)]),
                int64_t(tbl::iq1s_grid[qla[0] | ((ma & 7u) << 8)]));
            const __m512i abs_g = _mm512_abs_epi8(vg);
            const __mmask64 neg = _mm512_cmpgt_epi8_mask(zero, vg);
            const __m512i x64 = load_act_pair(ab + g);
            const __m512i xa = _mm512_mask_mov_epi8(x64, neg, _mm512_sub_epi8(zero, x64));
            _mm512_store_si512(reinterpret_cast<__m512i *>(z), _mm512_dpbusd_epi32(zero, abs_g, xa));
            const int za = (z[0] + z[1]) + (z[2] + z[3]) + (z[4] + z[5]) + (z[6] + z[7]);
            const int zb = (z[8] + z[9]) + (z[10] + z[11]) + (z[12] + z[13]) + (z[14] + z[15]);
            const int qsa = int(ab[g].qsum16[0]) + int(ab[g].qsum16[1]);
            const int qsb = int(ab[g + 1].qsum16[0]) + int(ab[g + 1].qsum16[1]);
            lane_acc[lane_base + g]     = fma_ss(sca * fma_ss(dla, float(qsa), float(za)), ab[g].scale,     lane_acc[lane_base + g]);
            lane_acc[lane_base + g + 1] = fma_ss(scb * fma_ss(dlb, float(qsb), float(zb)), ab[g + 1].scale, lane_acc[lane_base + g + 1]);
        }
    }
    return reduce32_exact(lane_acc);
}

static inline float dot_mxfp4_vnni(const uint8_t *p, const float *xt, int n) {
    static constexpr int lut[16] = {0,1,2,3,4,6,8,12, 0,1,2,3,4,6,8,12};
    const __m512i values = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(lut));
    const __m512i off = _mm512_setr_epi32(
        0,17,34,51,68,85,102,119, 136,153,170,187,204,221,238,255);
    const __m512i m255 = _mm512_set1_epi32(255);
    const __m512i m1 = _mm512_set1_epi32(1);
    const __m512i m8 = _mm512_set1_epi32(8);
    const __m512i zero = _mm512_setzero_si512();
    // Lane j accumulates blocks j, j+32, ... -> acc[0] = lanes 0..15, acc[1] = lanes 16..31.
    __m512 acc[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
    const int nblk = n / 32;
    for (int j = 0; j < nblk; j += 16) {
        const uint8_t *a = p + 17 * j;
        const __m512i u = _mm512_i32gather_epi32(off, reinterpret_cast<const int *>(a), 1);
        const __m512i e = _mm512_and_si512(u, m255);
        const __m512 d = _mm512_castsi512_ps(
            _mm512_slli_epi32(_mm512_max_epi32(_mm512_sub_epi32(e, m1), zero), 23));
        __m512i packed[4];
        for (int k = 0; k < 4; ++k)
            packed[k] = _mm512_i32gather_epi32(off, reinterpret_cast<const int *>(a + 1 + k * 4), 1);
        __m512 s = acc[(j >> 4) & 1];
        for (int t = 0; t < 32; ++t) {
            const int sh = (t & 3) * 8 + (t >> 4) * 4;
            const __m512i q = _mm512_srli_epi32(packed[(t & 15) >> 2], sh);
            const __m512 sign = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_and_si512(q, m8), 28));
            const __m512 mag = _mm512_cvtepi32_ps(_mm512_permutexvar_epi32(q, values));
            const __m512 w = _mm512_mul_ps(d, _mm512_xor_ps(mag, sign));
            const __m256 x0 = _mm256_load_ps(xt + j * 32 + t * 8);
            const __m256 x1 = _mm256_load_ps(xt + (j + 8) * 32 + t * 8);
            const __m512 xv = _mm512_insertf32x8(_mm512_castps256_ps512(x0), x1, 1);
            s = _mm512_fmadd_ps(w, xv, s);
        }
        acc[(j >> 4) & 1] = s;
    }
    const __m512 sum16 = _mm512_add_ps(acc[0], acc[1]);
    const __m256 q = _mm256_add_ps(_mm512_castps512_ps256(sum16), _mm512_extractf32x8_ps(sum16, 1));
    const __m128 r = _mm_add_ps(_mm256_castps256_ps128(q), _mm256_extractf128_ps(q, 1));
    const __m128 u = _mm_add_ps(r, _mm_movehl_ps(r, r));
    return _mm_cvtss_f32(_mm_add_ss(u, _mm_shuffle_ps(u, u, 0x55)));
}

#endif // x86_64 && AVX512F/BW/VL

bool eval_rows_vnni(int ty, const uint8_t *base, int stride, int n,
                    int lo, int hi, const ActView *act_buf,
                    const float *xt, float *y) {
#if (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    switch (ty) {
    case 16: {
        // For n==768 (nb==3) keep all 12 activation pairs resident in ZMM registers across 4-row tiles.
        if (n == 768) {
            alignas(64) __m512i acts[12];
            for (int sb = 0; sb < 3; ++sb)
                for (int u = 0; u < 4; ++u)
                    acts[sb * 4 + u] = load_act_pair(act_buf + sb * 8 + u * 2);
            int i = lo;
            for (; i + 4 <= hi; i += 4) {
                dot_iq2xxs_pair_vnni_4rows(
                    base + size_t(i) * stride,
                    base + size_t(i + 1) * stride,
                    base + size_t(i + 2) * stride,
                    base + size_t(i + 3) * stride,
                    acts, act_buf, 3, i, y);
            }
            for (; i < hi; ++i)
                y[i] = dot_iq2xxs_vnni(base + size_t(i) * stride, act_buf, n);
        } else {
            for (int i = lo; i < hi; ++i)
                y[i] = dot_iq2xxs_vnni(base + size_t(i) * stride, act_buf, n);
        }
        return true;
    }
    case 17:
        for (int i = lo; i < hi; ++i)
            y[i] = dot_iq2xs_vnni(base + size_t(i) * stride, act_buf, n);
        return true;
    case 22:
        for (int i = lo; i < hi; ++i)
            y[i] = dot_iq2s_vnni(base + size_t(i) * stride, act_buf, n);
        return true;
    case 19:
        for (int i = lo; i < hi; ++i)
            y[i] = dot_iq1s_vnni(base + size_t(i) * stride, act_buf, n);
        return true;
    case 39:
        if (!xt || (n % 512) != 0) return false;
        for (int i = lo; i < hi; ++i)
            y[i] = dot_mxfp4_vnni(base + size_t(i) * stride, xt, n);
        return true;
    default:
        return false;
    }
#else
    (void)ty; (void)base; (void)stride; (void)n;
    (void)lo; (void)hi; (void)act_buf; (void)xt; (void)y;
    return false;
#endif
}

void transpose_mxfp4_avx512(const float *x, float *xt, int n) {
    for (int i = 0; i < n; i += 256)
        for (int j = 0; j < 32; ++j)
            for (int k = 0; k < 8; ++k)
                xt[i + 8 * j + k] = x[i + 32 * k + j];
}

void quantize_avx512(const float *x, ActView *out, int n) {
#if (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const int ng = n / 32;
    const __m512i vpos = _mm512_set1_epi32(127);
    const __m512i vneg = _mm512_set1_epi32(-127);
    const __m512 absmask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
    for (int g = 0; g < ng; ++g) {
        const float *xg = x + 32 * g;
        __m512 v0 = _mm512_loadu_ps(xg);
        __m512 v1 = _mm512_loadu_ps(xg + 16);
        __m512 m = _mm512_max_ps(_mm512_and_ps(v0, absmask), _mm512_and_ps(v1, absmask));
        float maxabs = _mm512_reduce_max_ps(m);
        float d = maxabs / 127.f;
        uint16_t dh = uint16_t(_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(d), _MM_FROUND_TO_NEAREST_INT), 0));
        out[g].scale = f16_ss(dh);
        if (d > 0.f) {
            __m512 vd = _mm512_set1_ps(d);
            __m512i q0 = _mm512_cvt_roundps_epi32(_mm512_div_ps(v0, vd), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            __m512i q1 = _mm512_cvt_roundps_epi32(_mm512_div_ps(v1, vd), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            q0 = _mm512_max_epi32(vneg, _mm512_min_epi32(vpos, q0));
            q1 = _mm512_max_epi32(vneg, _mm512_min_epi32(vpos, q1));
            out[g].qsum16[0] = static_cast<short>(_mm512_reduce_add_epi32(q0));
            out[g].qsum16[1] = static_cast<short>(_mm512_reduce_add_epi32(q1));
            __m128i b0 = _mm512_cvtsepi32_epi8(q0);
            __m128i b1 = _mm512_cvtsepi32_epi8(q1);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out[g].q), b0);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out[g].q) + 1, b1);
        } else {
            std::memset(out[g].q, 0, 32);
            out[g].qsum16[0] = 0;
            out[g].qsum16[1] = 0;
        }
    }
#else
    (void)x; (void)out; (void)n;
#endif
}

} // namespace vnni
} // namespace nemo
