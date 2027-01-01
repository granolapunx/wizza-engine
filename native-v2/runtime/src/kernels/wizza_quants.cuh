// Wizza Native Runtime — CUDA Backend / Unified 31-Format GGUF/ggml Quant Library
// Supports ALL 31 GGUF/ggml formats (F32, F16, BF16, Q4_0..Q8_0, Q2_K..Q6_K,
// IQ1_S..IQ4_XS, TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0, Q2_0(type 42), F8_E4M3, PTQ1_0)
// on both GPU (SM 75..121+ DP4A + FP32 multi-row GEMV) and Host CPU (scalar + AVX2/FMA).
// Retains upstream ggml numerical codebooks (third_party/ggml/gguf_tables.cuh + LICENSE).
// 100% Wizza-authored compute kernels. Zero Strata, zero llama.cpp.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__AVX2__) || (defined(_MSC_VER) && defined(__AVX2__))
#include <immintrin.h>
#define WIZZA_HAS_AVX2 1
#else
#define WIZZA_HAS_AVX2 0
#endif

namespace wizza {
namespace quant {

// Device-side upstream ggml numerical IQ tables.
namespace dev_tbl {
#undef WIZZA_GGUF_QUAL
#define WIZZA_GGUF_QUAL __device__
#include "../../third_party/ggml/gguf_tables.cuh"
} // namespace dev_tbl

// Host-side upstream ggml numerical IQ tables (for PLE, embeddings, CPU overlap & parity tests).
namespace host_tbl {
#undef WIZZA_GGUF_QUAL
#define WIZZA_GGUF_QUAL
#include "../../third_party/ggml/gguf_tables.cuh"
#undef WIZZA_GGUF_QUAL
#define WIZZA_GGUF_QUAL __device__
} // namespace host_tbl

// ============================================================================
// Common Host Helpers (exact IEEE-754 fp16/bf16/fp8/e8m0)
// ============================================================================
static inline uint16_t h_u16(const uint8_t *p) {
    return uint16_t(p[0] | (unsigned(p[1]) << 8));
}
static inline uint32_t h_u32(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
static inline float h_fp16(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            int e = 127 - 14;
            while (!(mant & 0x400u)) { mant <<= 1; --e; }
            u = sign | (uint32_t(e) << 23) | ((mant & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}
static inline float h_half_at(const uint8_t *p) { return h_fp16(h_u16(p)); }
static inline float h_bf16_at(const uint8_t *p) {
    uint32_t u = uint32_t(h_u16(p)) << 16;
    float f; memcpy(&f, &u, sizeof(f)); return f;
}
static inline float h_fp8(unsigned v) {
    int e = (v >> 3) & 15;
    unsigned m = v & 7;
    float mag = ldexpf(float(m + (e ? 8 : 0)), (e ? e : 1) - 10);
    return (v & 128u) ? -mag : mag;
}
static inline float h_e8m0_half(unsigned e) {
    uint32_t u = (e > 1) ? ((e - 1u) << 23) : (1u << (21u + e));
    float f; memcpy(&f, &u, sizeof(f)); return f;
}
static inline unsigned h_sign7(unsigned s) {
    s &= 127u;
    unsigned x = s;
    x ^= x >> 4; x ^= x >> 2; x ^= x >> 1;
    return s | ((x & 1u) << 7);
}
static inline int h_nibble(unsigned v, int which) { return (v >> (4 * (which & 1))) & 15; }
static inline void h_scale_min_k4(int g, const uint8_t *s, uint8_t *a, uint8_t *b) {
    int lane = g & 3;
    unsigned lo = s[lane], hi = s[4 + lane], both = s[8 + lane];
    *a = (g < 4) ? (lo & 63) : ((both & 15) | ((lo >> 6) << 4));
    *b = (g < 4) ? (hi & 63) : ((both >> 4) | ((hi >> 6) << 4));
}
static constexpr signed char kIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};
static constexpr float kMXFP4[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
}; // scaled by e8m0_half = 0.5 * 2^(e-127)

static inline int block_elems(int ty) {
    switch (ty) {
    case 0: case 1: case 30: case 43: return 1;
    case 2: case 3: case 6: case 7: case 8: case 20: case 39: return 32;
    case 40: case 42: return 64;
    case 41: case 143: return 128;
    case 10: case 11: case 12: case 13: case 14:
    case 16: case 17: case 18: case 19: case 21: case 22: case 23: case 29:
    case 34: case 35: return 256;
    default: return 0;
    }
}

static inline int block_bytes(int ty) {
    switch (ty) {
    case 0: return 4;
    case 1: case 30: return 2;
    case 43: return 1;
    case 2: return 18;
    case 3: return 20;
    case 6: return 22;
    case 7: return 24;
    case 8: return 34;
    case 10: return 84;
    case 11: return 110;
    case 12: return 144;
    case 13: return 176;
    case 14: return 210;
    case 16: return 66;
    case 17: return 74;
    case 18: return 98;
    case 19: return 50;
    case 20: return 18;
    case 21: return 110;
    case 22: return 82;
    case 23: return 136;
    case 29: return 56;
    case 34: return 54;
    case 35: return 66;
    case 39: return 17;
    case 40: return 36;
    case 41: return 18;
    case 42: return 18;
    case 143: return 28;
    default: return 0;
    }
}

// Universal host element decoder (exact reference for all 31 formats).
static inline float host_coeff(int ty, const uint8_t *p, int i, int width) {
    const int g = i / 32, lane = i % 32, u = i / 16, k = i & 15;
    switch (ty) {
    case 0:  { float f; uint32_t v = h_u32(p); memcpy(&f, &v, 4); return f; }
    case 1:  return h_half_at(p);
    case 30: return h_bf16_at(p);
    case 43: return h_fp8(*p);
    case 8:  return h_half_at(p) * int(int8_t(p[i + 2]));
    case 2: case 3: case 6: case 7: {
        int hdr = (ty & 1) ? 4 : 2;
        int v = h_nibble(p[hdr + (ty >= 6 ? 4 : 0) + k], u);
        if (ty >= 6) v += ((h_u32(p + hdr) >> i) & 1) * 16;
        if (ty & 1) return h_half_at(p) * v + h_half_at(p + 2);
        return h_half_at(p) * (v - (ty >= 6 ? 16 : 8));
    }
    case 10: case 11: {
        int idx = (g / 4) * 32 + lane;
        int raw = (p[(ty == 10 ? 16 : 32) + idx] >> (2 * (g & 3))) & 3;
        if (ty == 10) return h_half_at(p + 80) * int(p[u] & 15) * raw - h_half_at(p + 82) * int(p[u] >> 4);
        int sc = h_nibble(p[96 + (u & 7)], u >> 3) + 16 * ((p[104 + (u & 3)] >> (2 * (u >> 2))) & 3);
        int q = raw - ((p[lane] & (1 << g)) ? 0 : 4);
        return h_half_at(p + 108) * (sc - 32) * q;
    }
    case 12: case 13: {
        uint8_t a, b;
        h_scale_min_k4(g, p + 4, &a, &b);
        int v = h_nibble(p[(ty == 13 ? 48 : 16) + 32 * (g / 2) + lane], g);
        if (ty == 13) v += 16 * ((p[16 + lane] >> g) & 1);
        return h_half_at(p) * a * v - h_half_at(p + 2) * b;
    }
    case 14: {
        int lo = h_nibble(p[64 * (g / 4) + 32 * (g & 1) + lane], g / 2);
        int hi = (p[128 + 32 * (g / 4) + lane] >> (2 * (g & 3))) & 3;
        return h_half_at(p + 208) * int(int8_t(p[192 + u])) * (lo + 16 * hi - 32);
    }
    case 16: case 17: case 22: {
        const int oct = i / 8, sub = lane / 8;
        unsigned sc, sg;
        uint64_t grid;
        if (ty == 16) {
            const uint8_t *r = p + 2 + 8 * g;
            unsigned meta = h_u32(r + 4);
            grid = host_tbl::iq2xxs_grid[r[sub]];
            sc = meta >> 28;
            sg = h_sign7((meta >> (7 * sub)) & 127u);
        } else if (ty == 17) {
            unsigned word = h_u16(p + 2 + 2 * oct);
            grid = host_tbl::iq2xs_grid[word & 511u];
            sc = h_nibble(p[66 + g], sub / 2);
            sg = h_sign7(word >> 9);
        } else {
            int code = p[2 + oct] + 256 * ((p[66 + g] >> (2 * sub)) & 3);
            grid = host_tbl::iq2s_grid[code];
            sg = p[34 + oct];
            sc = h_nibble(p[74 + g], sub / 2);
        }
        int val = int((grid >> (8 * (i & 7))) & 255u);
        return h_half_at(p) * (0.5f + sc) * 0.25f * (((sg >> (i & 7)) & 1u) ? -val : val);
    }
    case 18: case 21: {
        unsigned word, sg;
        float sc;
        if (ty == 18) {
            unsigned m = h_u32(p + 66 + 4 * g);
            word = host_tbl::iq3xxs_grid[p[2 + i / 4]];
            sg = h_sign7((m >> (7 * (lane / 8))) & 127u);
            sc = (0.5f + (m >> 28)) * 0.5f;
        } else {
            word = host_tbl::iq3s_grid[p[2 + i / 4] + 256 * ((p[66 + g] >> (lane / 4)) & 1)];
            sg = p[74 + i / 8];
            sc = float(1 + 2 * h_nibble(p[106 + g / 2], g));
        }
        int val = int((word >> (8 * (i & 3))) & 255u);
        return h_half_at(p) * sc * (((sg >> (i & 7)) & 1u) ? -val : val);
    }
    case 19: case 29: {
        unsigned code, pol;
        float sc;
        if (ty == 19) {
            unsigned m = h_u16(p + 34 + 2 * g);
            sc = h_half_at(p) * (1 + 2 * ((m >> 12) & 7));
            code = p[2 + i / 8] + 256 * ((m >> (3 * (lane / 8))) & 7);
            pol = m >> 15;
        } else {
            unsigned bits = 0;
            for (int h = 0; h < 4; ++h) bits |= unsigned(p[49 + h * 2] >> 4) << (4 * h);
            int m = h_nibble(p[32 + u], i / 8);
            code = p[i / 8] + 256 * (m & 7);
            pol = unsigned(m >> 3);
            int sub = (h_u16(p + 48 + 2 * (u / 4)) >> (3 * (u % 4))) & 7;
            sc = h_fp16(uint16_t(bits)) * (1 + sub * 2);
        }
        int coeff = int(int8_t(host_tbl::iq1s_grid[code] >> (8 * (i & 7))));
        return sc * (coeff + (pol ? -0.125f : 0.125f));
    }
    case 20: case 23: {
        int sc = 1;
        if (ty == 23) sc = h_nibble(p[4 + g / 2], g) + 16 * ((h_u16(p + 2) >> (2 * g)) & 3) - 32;
        int val = h_nibble(p[(ty == 23 ? 8 : 2) + g * 16 + k], u);
        return h_half_at(p) * sc * kIQ4NL[val];
    }
    case 34: case 143: {
        const int tail = width / 64, len = (width == 256) ? 48 : 24;
        int pos = i, off = 0;
        for (int span = width / 8; span > tail; span /= 2) {
            if (pos < 5 * span) {
                int v = p[off + pos % span];
                for (int r = 0; r < pos / span; ++r) v = uint8_t(v * 3);
                return h_half_at(p + len + tail) * (int((v * 3) >> 8) - 1);
            }
            off += span; pos -= 5 * span;
            if (off == len) break;
        }
        int v = p[len + pos % tail];
        for (int r = 0; r < pos / tail; ++r) v = uint8_t(v * 3);
        return h_half_at(p + len + tail) * (int((3 * v) >> 8) - 1);
    }
    case 35: return h_half_at(p + 64) * (int((p[32 * (g / 4) + lane] >> (2 * (g & 3))) & 3) - 1);
    case 39: case 40: {
        int blk = (ty == 39) ? 32 : 16;
        int code = h_nibble(p[(ty == 39 ? 1 : 4) + (i / blk) * (blk / 2) + i % (blk / 2)], (i * 2) / blk);
        int mag = (0xc8643210u >> (4 * (code & 7))) & 15;
        float sc = (ty == 39) ? h_e8m0_half(*p) : ((p[i / blk] == 127) ? 0.0f : h_fp8(p[i / blk]) * 0.5f);
        return sc * ((code & 8) ? -mag : mag);
    }
    case 41: return h_half_at(p) * (((p[2 + i / 8] >> (i & 7)) & 1) ? 1.0f : -1.0f);
    case 42: return h_half_at(p) * (float((p[2 + i / 4] >> (2 * (i & 3))) & 3) - 1.0f);
    default: return 0.0f;
    }
}

static inline void host_dequant_row(int ty, const uint8_t *src, float *dst, int n) {
    const int be = block_elems(ty);
    const int bb = block_bytes(ty);
    if (be <= 0 || bb <= 0) return;
    if (ty == 0) { memcpy(dst, src, size_t(n) * 4u); return; }
    if (ty == 1) { for (int i = 0; i < n; ++i) dst[i] = h_half_at(src + 2 * i); return; }
    if (ty == 30) { for (int i = 0; i < n; ++i) dst[i] = h_bf16_at(src + 2 * i); return; }
    if (ty == 8) {
        const int nb = n / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *p = src + b * 34;
            float d = h_half_at(p);
            const int8_t *qs = reinterpret_cast<const int8_t *>(p + 2);
            for (int j = 0; j < 32; ++j) dst[b * 32 + j] = d * float(qs[j]);
        }
        return;
    }
    if (ty == 20) { // IQ4_NL (Flash Next PLE!)
        const int nb = n / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *p = src + b * 18;
            float d = h_half_at(p);
            for (int j = 0; j < 16; ++j) {
                dst[b * 32 + j]      = d * kIQ4NL[p[2 + j] & 15];
                dst[b * 32 + j + 16] = d * kIQ4NL[p[2 + j] >> 4];
            }
        }
        return;
    }
    if (ty == 3) { // Q4_1 (Qwen4 PLE!)
        const int nb = n / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *p = src + b * 20;
            float d = h_half_at(p), m = h_half_at(p + 2);
            for (int j = 0; j < 16; ++j) {
                dst[b * 32 + j]      = d * float(p[4 + j] & 15) + m;
                dst[b * 32 + j + 16] = d * float(p[4 + j] >> 4) + m;
            }
        }
        return;
    }
    if (ty == 42) { // Q2_0 (Flash Next ffn_down_exps!)
        const int nb = n / 64;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *p = src + b * 18;
            float d = h_half_at(p);
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = p[2 + j];
                dst[b * 64 + j * 4 + 0] = d * (float((byte >> 0) & 3) - 1.0f);
                dst[b * 64 + j * 4 + 1] = d * (float((byte >> 2) & 3) - 1.0f);
                dst[b * 64 + j * 4 + 2] = d * (float((byte >> 4) & 3) - 1.0f);
                dst[b * 64 + j * 4 + 3] = d * (float((byte >> 6) & 3) - 1.0f);
            }
        }
        return;
    }
    const int nb = n / be;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *p = src + size_t(b) * size_t(bb);
        for (int j = 0; j < be; ++j) dst[b * be + j] = host_coeff(ty, p, j, be);
    }
}

// Fast Host dot product (used by CPU overlap workers & parity tests).
static inline float host_dot_row_f32(int ty, const uint8_t *row, const float *x, int n) {
    if (ty == 0) {
        const float *w = reinterpret_cast<const float *>(row);
        float s = 0.0f;
        for (int i = 0; i < n; ++i) s += w[i] * x[i];
        return s;
    }
    if (ty == 8) {
        const int nb = n / 32;
        float total = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *p = row + b * 34;
            float d = h_half_at(p);
            const int8_t *qs = reinterpret_cast<const int8_t *>(p + 2);
            float s = 0.0f;
            for (int j = 0; j < 32; ++j) s += float(qs[j]) * x[b * 32 + j];
            total += d * s;
        }
        return total;
    }
    if (ty == 42) {
        const int nb = n / 64;
        float total = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *p = row + b * 18;
            float d = h_half_at(p);
            float s = 0.0f;
            const float *xb = x + b * 64;
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = p[2 + j];
                s += (float((byte >> 0) & 3) - 1.0f) * xb[j * 4 + 0];
                s += (float((byte >> 2) & 3) - 1.0f) * xb[j * 4 + 1];
                s += (float((byte >> 4) & 3) - 1.0f) * xb[j * 4 + 2];
                s += (float((byte >> 6) & 3) - 1.0f) * xb[j * 4 + 3];
            }
            total += d * s;
        }
        return total;
    }
    const int be = block_elems(ty);
    const int bb = block_bytes(ty);
    float tmp[256];
    const int nb = n / be;
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        host_dequant_row(ty, row + size_t(b) * size_t(bb), tmp, be);
        const float *xb = x + b * be;
        float s = 0.0f;
        for (int j = 0; j < be; ++j) s += tmp[j] * xb[j];
        total += s;
    }
    return total;
}

// ============================================================================
// CUDA Device Helpers & Universal All-31-Format Kernels (SM 75..121+)
// ============================================================================
__device__ __forceinline__ unsigned d_u16(const uint8_t *p) { return p[0] | (unsigned(p[1]) << 8); }
__device__ __forceinline__ unsigned d_u32(const uint8_t *p) { return d_u16(p) | (d_u16(p + 2) << 16); }
__device__ __forceinline__ float d_fp16(uint16_t bits) { return __half2float(__ushort_as_half(bits)); }
__device__ __forceinline__ float d_half_at(const uint8_t *p) { return d_fp16(uint16_t(d_u16(p))); }
__device__ __forceinline__ float d_bf16_at(const uint8_t *p) { return __uint_as_float(d_u16(p) << 16); }
__device__ __forceinline__ int d_nibble(unsigned v, int which) { return (v >> (4 * (which & 1))) & 15; }
__device__ __forceinline__ unsigned d_sign7(unsigned s) { return (s & 127u) | ((__popc(s & 127u) & 1u) << 7); }
__device__ __forceinline__ float d_e8m0_half(unsigned e) {
    return __uint_as_float(e > 1 ? ((e - 1u) << 23) : (1u << (21u + e)));
}
__device__ __forceinline__ float d_fp8(unsigned v) {
    int e = (v >> 3) & 15;
    unsigned m = v & 7;
    if (e) return __uint_as_float(((v & 128u) << 24) | (unsigned(e + 120) << 23) | (m << 20));
    float mag = float(m) * 0.001953125f;
    return (v & 128u) ? -mag : mag;
}
__device__ __forceinline__ void d_scale_min_k4(int g, const uint8_t *s, uint8_t *a, uint8_t *b) {
    int lane = g & 3;
    unsigned lo = s[lane], hi = s[4 + lane], both = s[8 + lane];
    *a = (g < 4) ? (lo & 63) : ((both & 15) | ((lo >> 6) << 4));
    *b = (g < 4) ? (hi & 63) : ((both >> 4) | ((hi >> 6) << 4));
}
static __constant__ const signed char d_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Decode four independent IQ4 nibbles. With divergent indices the
// 16-element constant table serializes a warp. Qwen uses two 8-byte
// register lookups and a per-byte mask. Each byte is still signed int8.
__device__ __forceinline__ int d_iq4_lanes(unsigned bits) {
#if defined(WIZZA_Q4_REGISTER_LUT) && WIZZA_Q4_REGISTER_LUT
    const unsigned ids=bits&0x07070707u;
    const unsigned pairs=(ids|(ids>>4))&0x00770077u;
    const unsigned idx=pairs|(pairs>>8);
    const unsigned a=__byte_perm(0xbfad9881u,0xf6eaddcfu,idx);
    const unsigned b=__byte_perm(0x26190d01u,0x71594535u,idx);
    const unsigned high=((bits>>3)&0x01010101u)*255u;
    return int((a & ~high) | (b & high));
#else
    unsigned packed=0;
#pragma unroll
    for(int j=0;j<4;++j) packed|=(unsigned(d_iq4nl[(bits>>(8*j))&15])&255u)<<(8*j);
    return int(packed);
#endif
}

// Branchless FP4 E2M1 decode (4 nibbles -> signed int8 x 2 via __byte_perm + __vsub4).
__device__ __forceinline__ int d_fp4_lanes(unsigned nib4) {
    const unsigned mag_idx = (nib4 & 0x07070707u);
    const unsigned pairs = (mag_idx | (mag_idx >> 4)) & 0x00770077u;
    const unsigned sel = pairs | (pairs >> 8);
    const unsigned mags = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const unsigned sgn = ((nib4 >> 3) & 0x01010101u) * 0xFFu;
    return int(__vsub4(int(mags ^ sgn), int(sgn)));
}

__device__ __forceinline__ float d_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}
__device__ __forceinline__ float d_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}
// Exact hardware REDUX.SYNC.MAX for finite non-negative IEEE-754 floats (e.g. fabsf(x)).
__device__ __forceinline__ float d_warp_max_nonneg(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(v)));
#else
    return d_warp_max(v);
#endif
}

// Quantized activation block (32 elements -> int8 + fp16 scale + 2x16 sums for DP4A).
struct alignas(4) QAct32 {
    float scale;
    short qsum16[2];
    int   q[8];
};

__device__ __forceinline__ void quantize_warp_32(float v, QAct32 *dst, int lane) {
    float d = d_warp_max(fabsf(v)) / 127.0f;
    int qi = (d > 0.0f) ? __float2int_rn(__fdiv_rn(v, d)) : 0;
    int half_s = qi;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) half_s += __shfl_xor_sync(0xffffffff, half_s, off);
    if (lane == 0) {
        dst->scale = __half2float(__float2half(d));
        dst->qsum16[0] = short(half_s);
    } else if (lane == 16) {
        dst->qsum16[1] = short(half_s);
    }
    reinterpret_cast<signed char *>(dst->q)[lane] = static_cast<signed char>(qi);
}

__global__ void k_quantize_acts(const float *x, QAct32 *out, int width, int x_stride, int out_stride) {
    int row = blockIdx.y;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= width) return;
    quantize_warp_32(x[size_t(row) * x_stride + i], out + size_t(row) * out_stride + (i >> 5), i & 31);
}

__device__ __forceinline__ int d_pack4(const uint8_t *p) {
    // 2-byte aligned fast load (safe for Q8_0=34B, Q4_0=18B, Q6_K=210B, etc.)
    const uint16_t *u16 = reinterpret_cast<const uint16_t *>(p);
    return int(uint32_t(__ldg(u16)) | (uint32_t(__ldg(u16 + 1)) << 16));
}

__device__ __forceinline__ int d_pack4_u32(const uint8_t *p) {
    // 4-byte aligned single-instruction LDG.E.32 load (IQ4_XS=136B, Q4_K=144B, Q5_K=176B)
    return __ldg(reinterpret_cast<const int *>(p));
}

// Branchless 4-byte SIMD sign negation: negates byte k of `w` iff bit k of `s4` (0..15) is 1.
// Replaces 4-iteration scalar bit-extraction loops in IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S (3 PTX ops!).
__device__ __forceinline__ int d_apply_sign4(unsigned w, unsigned s4) {
    const unsigned m = ((s4 & 15u) * 0x00204081u) & 0x01010101u;
    const unsigned neg_mask = m * 0xFFu;
    return int(__vsub4(int(w ^ neg_mask), int(neg_mask)));
}

// Universal device element decoder (matches host_coeff bit-for-bit on all 31 formats).
__device__ inline float dev_coeff(int ty, const uint8_t *p, int i, int width) {
    const int g = i / 32, lane = i % 32, u = i / 16, k = i & 15;
    switch (ty) {
    case 0:  return __uint_as_float(d_u32(p));
    case 1:  return d_half_at(p);
    case 30: return d_bf16_at(p);
    case 43: return d_fp8(*p);
    case 8:  return d_half_at(p) * int(int8_t(p[i + 2]));
    case 2: case 3: case 6: case 7: {
        int hdr = (ty & 1) ? 4 : 2;
        int v = d_nibble(p[hdr + (ty >= 6 ? 4 : 0) + k], u);
        if (ty >= 6) v += ((d_u32(p + hdr) >> i) & 1) * 16;
        if (ty & 1) return d_half_at(p) * v + d_half_at(p + 2);
        return d_half_at(p) * (v - (ty >= 6 ? 16 : 8));
    }
    case 10: case 11: {
        int idx = (g / 4) * 32 + lane;
        int raw = (p[(ty == 10 ? 16 : 32) + idx] >> (2 * (g & 3))) & 3;
        if (ty == 10) return d_half_at(p + 80) * int(p[u] & 15) * raw - d_half_at(p + 82) * int(p[u] >> 4);
        int sc = d_nibble(p[96 + (u & 7)], u >> 3) + 16 * ((p[104 + (u & 3)] >> (2 * (u >> 2))) & 3);
        int q = raw - ((p[lane] & (1 << g)) ? 0 : 4);
        return d_half_at(p + 108) * (sc - 32) * q;
    }
    case 12: case 13: {
        uint8_t a, b;
        d_scale_min_k4(g, p + 4, &a, &b);
        int v = d_nibble(p[(ty == 13 ? 48 : 16) + 32 * (g / 2) + lane], g);
        if (ty == 13) v += 16 * ((p[16 + lane] >> g) & 1);
        return d_half_at(p) * a * v - d_half_at(p + 2) * b;
    }
    case 14: {
        int lo = d_nibble(p[64 * (g / 4) + 32 * (g & 1) + lane], g / 2);
        int hi = (p[128 + 32 * (g / 4) + lane] >> (2 * (g & 3))) & 3;
        return d_half_at(p + 208) * int(int8_t(p[192 + u])) * (lo + 16 * hi - 32);
    }
    case 16: case 17: case 22: {
        const int oct = i / 8, sub = lane / 8;
        unsigned sc, sg;
        uint64_t grid;
        if (ty == 16) {
            const uint8_t *r = p + 2 + 8 * g;
            unsigned meta = d_u32(r + 4);
            grid = dev_tbl::iq2xxs_grid[r[sub]];
            sc = meta >> 28;
            sg = d_sign7((meta >> (7 * sub)) & 127u);
        } else if (ty == 17) {
            unsigned word = d_u16(p + 2 + 2 * oct);
            grid = dev_tbl::iq2xs_grid[word & 511u];
            sc = d_nibble(p[66 + g], sub / 2);
            sg = d_sign7(word >> 9);
        } else {
            int code = p[2 + oct] + 256 * ((p[66 + g] >> (2 * sub)) & 3);
            grid = dev_tbl::iq2s_grid[code];
            sg = p[34 + oct];
            sc = d_nibble(p[74 + g], sub / 2);
        }
        int val = int((grid >> (8 * (i & 7))) & 255u);
        return d_half_at(p) * (0.5f + sc) * 0.25f * (((sg >> (i & 7)) & 1u) ? -val : val);
    }
    case 18: case 21: {
        unsigned word, sg;
        float sc;
        if (ty == 18) {
            unsigned m = d_u32(p + 66 + 4 * g);
            word = dev_tbl::iq3xxs_grid[p[2 + i / 4]];
            sg = d_sign7((m >> (7 * (lane / 8))) & 127u);
            sc = (0.5f + (m >> 28)) * 0.5f;
        } else {
            word = dev_tbl::iq3s_grid[p[2 + i / 4] + 256 * ((p[66 + g] >> (lane / 4)) & 1)];
            sg = p[74 + i / 8];
            sc = float(1 + 2 * d_nibble(p[106 + g / 2], g));
        }
        int val = int((word >> (8 * (i & 3))) & 255u);
        return d_half_at(p) * sc * (((sg >> (i & 7)) & 1u) ? -val : val);
    }
    case 19: case 29: {
        unsigned code, pol;
        float sc;
        if (ty == 19) {
            unsigned m = d_u16(p + 34 + 2 * g);
            sc = d_half_at(p) * (1 + 2 * ((m >> 12) & 7));
            code = p[2 + i / 8] + 256 * ((m >> (3 * (lane / 8))) & 7);
            pol = m >> 15;
        } else {
            unsigned bits = 0;
            for (int h = 0; h < 4; ++h) bits |= unsigned(p[49 + h * 2] >> 4) << (4 * h);
            int m = d_nibble(p[32 + u], i / 8);
            code = p[i / 8] + 256 * (m & 7);
            pol = unsigned(m >> 3);
            int sub = (d_u16(p + 48 + 2 * (u / 4)) >> (3 * (u % 4))) & 7;
            sc = d_fp16(uint16_t(bits)) * (1 + sub * 2);
        }
        int coeff = int(int8_t(dev_tbl::iq1s_grid[code] >> (8 * (i & 7))));
        return sc * (coeff + (pol ? -0.125f : 0.125f));
    }
    case 20: case 23: {
        int sc = 1;
        if (ty == 23) sc = d_nibble(p[4 + g / 2], g) + 16 * ((d_u16(p + 2) >> (2 * g)) & 3) - 32;
        int val = d_nibble(p[(ty == 23 ? 8 : 2) + g * 16 + k], u);
        return d_half_at(p) * sc * d_iq4nl[val];
    }
    case 34: case 143: {
        const int tail = width / 64, len = (width == 256) ? 48 : 24;
        int pos = i, off = 0;
        for (int span = width / 8; span > tail; span /= 2) {
            if (pos < 5 * span) {
                int v = p[off + pos % span];
                for (int r = 0; r < pos / span; ++r) v = uint8_t(v * 3);
                return d_half_at(p + len + tail) * (int((v * 3) >> 8) - 1);
            }
            off += span; pos -= 5 * span;
            if (off == len) break;
        }
        int v = p[len + pos % tail];
        for (int r = 0; r < pos / tail; ++r) v = uint8_t(v * 3);
        return d_half_at(p + len + tail) * (int((3 * v) >> 8) - 1);
    }
    case 35: return d_half_at(p + 64) * (int((p[32 * (g / 4) + lane] >> (2 * (g & 3))) & 3) - 1);
    case 39: case 40: {
        int blk = (ty == 39) ? 32 : 16;
        int code = d_nibble(p[(ty == 39 ? 1 : 4) + (i / blk) * (blk / 2) + i % (blk / 2)], (i * 2) / blk);
        int mag = (0xc8643210u >> (4 * (code & 7))) & 15;
        float sc = (ty == 39) ? d_e8m0_half(*p) : ((p[i / blk] == 127) ? 0.0f : d_fp8(p[i / blk]) * 0.5f);
        return sc * ((code & 8) ? -mag : mag);
    }
    case 41: return d_half_at(p) * (((p[2 + i / 8] >> (i & 7)) & 1) ? 1.0f : -1.0f);
    case 42: return d_half_at(p) * (float((p[2 + i / 4] >> (2 * (i & 3))) & 3) - 1.0f);
    default: return 0.0f;
    }
}

// Fast specialized warp-per-row GEMV kernels for the hot Qwen4 / Flash Next formats,
// plus universal 31-format warp GEMV fallback.
// Each block has 4 warps (128 threads) = 4 output rows per block.
template <int TY, int M>
__device__ __forceinline__ void warp_gemv_row_dp4a(
    const uint8_t *w_row, int K, const QAct32 *const (&act)[M], float (&acc)[M], int lane) {
    const int nb32 = K >> 5;
    for (int j = lane; j < nb32; j += 32) {
        if constexpr (TY == 8) { // Q8_0: 34B per 32 elems — branchless non-divergent 32-bit LDG + funnelshift!
            const uint8_t *p = w_row + j * 34;
            const float d = d_half_at(p);
            const uintptr_t addr = reinterpret_cast<uintptr_t>(p + 2);
            const unsigned unal = unsigned(addr & 2u); // 0 if 4B-aligned, 2 if 2B-aligned
            const unsigned sh = unal << 3;             // 0 or 16
            const unsigned *w32 = reinterpret_cast<const unsigned *>(addr & ~uintptr_t(3));
            unsigned prev = __ldg(w32);
            int v[M] = {};
#pragma unroll
            for (int i = 0; i < 7; ++i) {
                unsigned cur = __ldg(w32 + i + 1);
                int w = int(__funnelshift_r(prev, cur, sh));
                prev = cur;
#pragma unroll
                for (int m = 0; m < M; ++m) v[m] = __dp4a(w, act[m][j].q[i], v[m]);
            }
            {
                unsigned cur = unal ? __ldg(w32 + 8) : 0u;
                int w = int(__funnelshift_r(prev, cur, sh));
#pragma unroll
                for (int m = 0; m < M; ++m) v[m] = __dp4a(w, act[m][j].q[7], v[m]);
            }
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] += d * act[m][j].scale * float(v[m]);
        } else if constexpr (TY == 2) { // Q4_0: 18B per 32 elems
            const uint8_t *p = w_row + j * 18;
            float d = d_half_at(p);
            int v[M] = {};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int q = (unsigned(d_pack4(p + 2 + (i & 3) * 4)) >> (4 * (i >> 2))) & 0x0f0f0f0f;
                int w = int(__vsub4(q, 0x08080808));
#pragma unroll
                for (int m = 0; m < M; ++m) v[m] = __dp4a(w, act[m][j].q[i], v[m]);
            }
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] += d * act[m][j].scale * float(v[m]);
        } else if constexpr (TY == 42) { // Q2_0: 18B per 64 elems — branchless 32-bit aligned LDG + funnelshift + vsub4!
            const uint8_t *p = w_row + (j >> 1) * 18;
            float d = d_half_at(p);
            const uint8_t *qs = p + 2 + (j & 1) * 8;
            const uintptr_t addr = reinterpret_cast<uintptr_t>(qs);
            const unsigned unal = unsigned(addr & 2u);
            const unsigned sh = unal << 3;
            const unsigned *w32 = reinterpret_cast<const unsigned *>(addr & ~uintptr_t(3));
            const unsigned a0 = __ldg(w32);
            const unsigned a1 = __ldg(w32 + 1);
            const unsigned a2 = unal ? d_u16(qs + 6) : 0u;
            const unsigned raw0 = __funnelshift_r(a0, a1, sh);
            const unsigned raw1 = __funnelshift_r(a1, a2, sh);
            int v[M] = {};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const unsigned b = ((i < 4 ? raw0 : raw1) >> (8 * (i & 3))) & 0xFFu;
                unsigned q = (b | (b << 12)) & 0x000F000Fu;
                q = (q | (q << 6)) & 0x03030303u;
                const int w = int(__vsub4(int(q), 0x01010101));
#pragma unroll
                for (int m = 0; m < M; ++m) v[m] = __dp4a(w, act[m][j].q[i], v[m]);
            }
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] += d * act[m][j].scale * float(v[m]);
        } else if constexpr (TY == 20) { // IQ4_NL: 18B per 32 elems
            const uint8_t *p = w_row + j * 18;
            float d = d_half_at(p);
            const uint8_t *qs = p + 2;
            int v[M] = {};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                unsigned raw = unsigned(d_pack4(qs + (i & 3) * 4)) >> (4 * (i >> 2));
                const int w=d_iq4_lanes(raw);
#pragma unroll
                for (int m = 0; m < M; ++m) v[m] = __dp4a(w, act[m][j].q[i], v[m]);
            }
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] += d * act[m][j].scale * float(v[m]);
        } else if constexpr (TY == 23) { // IQ4_XS: 136B per 256 elems (4-byte aligned!)
            const int blk = j >> 3, g = j & 7;
            const uint8_t *p = w_row + blk * 136;
            float d = d_half_at(p);
            int sc = d_nibble(p[4 + (g >> 1)], g) + 16 * ((d_u16(p + 2) >> (2 * g)) & 3) - 32;
            const uint8_t *qs = p + 8 + g * 16;
            int v[M] = {};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned raw = unsigned(d_pack4_u32(qs + i * 4));
                const int w0=d_iq4_lanes(raw), w1=d_iq4_lanes(raw>>4);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    v[m] = __dp4a(w0, act[m][j].q[i], v[m]);
                    v[m] = __dp4a(w1, act[m][j].q[i + 4], v[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] += (d * float(sc)) * act[m][j].scale * float(v[m]);
        } else if constexpr (TY == 12) { // Q4_K: 144B per 256 elems (4-byte aligned!)
            const int blk = j >> 3, g = j & 7;
            const uint8_t *p = w_row + blk * 144;
            uint8_t sc, mn;
            d_scale_min_k4(g, p + 4, &sc, &mn);
            const uint8_t *qs = p + 16 + 32 * (g >> 1);
            int sh = 4 * (g & 1);
            int v[M] = {};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int w = (unsigned(d_pack4_u32(qs + 4 * i)) >> sh) & 0x0f0f0f0f;
#pragma unroll
                for (int m = 0; m < M; ++m) v[m] = __dp4a(w, act[m][j].q[i], v[m]);
            }
            float ds = d_half_at(p) * float(sc);
            float dm = d_half_at(p + 2) * float(mn);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                int qsum = int(act[m][j].qsum16[0]) + int(act[m][j].qsum16[1]);
                acc[m] += act[m][j].scale * (ds * float(v[m]) - dm * float(qsum));
            }
        } else if constexpr (TY == 13) { // Q5_K: 176B per 256 elems (4-byte aligned!)
            const int blk = j >> 3, g = j & 7;
            const uint8_t *p = w_row + blk * 176;
            uint8_t sc, mn;
            d_scale_min_k4(g, p + 4, &sc, &mn);
            const uint8_t *qh = p + 16;
            const uint8_t *qs = p + 48 + 32 * (g >> 1);
            int sh = 4 * (g & 1);
            int v[M] = {};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                unsigned lo = (unsigned(d_pack4_u32(qs + 4 * i)) >> sh) & 0x0f0f0f0fu;
                unsigned hb = (unsigned(d_pack4_u32(qh + 4 * i)) >> g) & 0x01010101u;
                int w = int(lo | (hb << 4));
#pragma unroll
                for (int m = 0; m < M; ++m) v[m] = __dp4a(w, act[m][j].q[i], v[m]);
            }
            float ds = d_half_at(p) * float(sc);
            float dm = d_half_at(p + 2) * float(mn);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                int qsum = int(act[m][j].qsum16[0]) + int(act[m][j].qsum16[1]);
                acc[m] += act[m][j].scale * (ds * float(v[m]) - dm * float(qsum));
            }
        } else if constexpr (TY == 14) { // Q6_K: 210B per 256 elems
            const int blk = j >> 3, g = j & 7;
            const uint8_t *p = w_row + blk * 210;
            float d = d_half_at(p + 208);
            const uint8_t *ql = p + 64 * (g >> 2) + 32 * (g & 1);
            const uint8_t *qh = p + 128 + 32 * (g >> 2);
            int lsh = 4 * ((g >> 1) & 1);
            int hsh = 2 * (g & 3);
            int s0 = int(int8_t(p[192 + 2 * g + 0]));
            int s1 = int(int8_t(p[192 + 2 * g + 1]));
            int v0[M] = {}, v1[M] = {};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned lo0 = (unsigned(d_pack4(ql + 4 * i)) >> lsh) & 0x0f0f0f0fu;
                unsigned hi0 = (unsigned(d_pack4(qh + 4 * i)) >> hsh) & 0x03030303u;
                int w0 = int(__vsub4(int(lo0 | (hi0 << 4)), 0x20202020));
                unsigned lo1 = (unsigned(d_pack4(ql + 16 + 4 * i)) >> lsh) & 0x0f0f0f0fu;
                unsigned hi1 = (unsigned(d_pack4(qh + 16 + 4 * i)) >> hsh) & 0x03030303u;
                int w1 = int(__vsub4(int(lo1 | (hi1 << 4)), 0x20202020));
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    v0[m] = __dp4a(w0, act[m][j].q[i], v0[m]);
                    v1[m] = __dp4a(w1, act[m][j].q[i + 4], v1[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[m] += d * act[m][j].scale * float(s0 * v0[m] + s1 * v1[m]);
            }
        } else if constexpr (TY == 16 || TY == 17 || TY == 22) { // IQ2_XXS / IQ2_XS / IQ2_S
            const int blk = j >> 3, g = j & 7;
            const uint8_t *p = w_row + blk * (TY == 16 ? 66 : (TY == 17 ? 74 : 82));
            float d = d_half_at(p) * 0.25f;
            if constexpr (TY == 16) {
                const uint8_t *r = p + 2 + 8 * g;
                unsigned meta = d_u32(r + 4);
                float sc0 = d * (0.5f + float(meta >> 28));
                int v0[M] = {};
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    uint64_t grid = __ldg(&dev_tbl::iq2xxs_grid[r[sub]]);
                    unsigned sg = d_sign7((meta >> (7 * sub)) & 127u);
                    int lo_w = d_apply_sign4(unsigned(grid), sg);
                    int hi_w = d_apply_sign4(unsigned(grid >> 32), sg >> 4);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        v0[m] = __dp4a(lo_w, act[m][j].q[sub * 2 + 0], v0[m]);
                        v0[m] = __dp4a(hi_w, act[m][j].q[sub * 2 + 1], v0[m]);
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) acc[m] += sc0 * float(v0[m]) * act[m][j].scale;
            } else {
                unsigned sc_byte = (TY == 17) ? p[66 + g] : p[74 + g];
                float sc0 = d * (0.5f + float(sc_byte & 15));
                float sc1 = d * (0.5f + float(sc_byte >> 4));
                int v0[M] = {}, v1[M] = {};
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int oct = g * 4 + sub;
                    uint64_t grid;
                    unsigned sg;
                    if constexpr (TY == 17) {
                        unsigned word = d_u16(p + 2 + 2 * oct);
                        grid = __ldg(&dev_tbl::iq2xs_grid[word & 511u]);
                        sg = d_sign7(word >> 9);
                    } else {
                        int code = p[2 + oct] + 256 * ((p[66 + g] >> (2 * sub)) & 3);
                        grid = __ldg(&dev_tbl::iq2s_grid[code]);
                        sg = p[34 + oct];
                    }
                    int lo_w = d_apply_sign4(unsigned(grid), sg);
                    int hi_w = d_apply_sign4(unsigned(grid >> 32), sg >> 4);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        if (sub < 2) {
                            v0[m] = __dp4a(lo_w, act[m][j].q[sub * 2 + 0], v0[m]);
                            v0[m] = __dp4a(hi_w, act[m][j].q[sub * 2 + 1], v0[m]);
                        } else {
                            v1[m] = __dp4a(lo_w, act[m][j].q[sub * 2 + 0], v1[m]);
                            v1[m] = __dp4a(hi_w, act[m][j].q[sub * 2 + 1], v1[m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) acc[m] += (sc0 * float(v0[m]) + sc1 * float(v1[m])) * act[m][j].scale;
            }
        } else if constexpr (TY == 18) { // IQ3_XXS: 98B per 256 elems
            const int blk = j >> 3, g = j & 7;
            const uint8_t *p = w_row + blk * 98;
            unsigned meta = d_u32(p + 66 + 4 * g);
            float sc = d_half_at(p) * (0.5f + float(meta >> 28)) * 0.5f;
            int v[M] = {};
#pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                unsigned word = __ldg(&dev_tbl::iq3xxs_grid[p[2 + g * 8 + sub]]);
                unsigned sg = d_sign7((meta >> (7 * (sub >> 1))) & 127u) >> (4 * (sub & 1));
                int w = d_apply_sign4(word, sg);
#pragma unroll
                for (int m = 0; m < M; ++m) v[m] = __dp4a(w, act[m][j].q[sub], v[m]);
            }
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] += sc * act[m][j].scale * float(v[m]);
        } else if constexpr (TY == 21) { // IQ3_S: 110B per 256 elems
            const int blk = j >> 3, g = j & 7;
            const uint8_t *p = w_row + blk * 110;
            float sc = d_half_at(p) * float(1 + 2 * d_nibble(p[106 + (g >> 1)], g));
            int v[M] = {};
#pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                int idx = g * 8 + sub;
                unsigned word = __ldg(&dev_tbl::iq3s_grid[p[2 + idx] + 256 * ((p[66 + g] >> sub) & 1)]);
                unsigned sg = (p[74 + (idx >> 1)] >> (4 * (sub & 1))) & 15u;
                int w = d_apply_sign4(word, sg);
#pragma unroll
                for (int m = 0; m < M; ++m) v[m] = __dp4a(w, act[m][j].q[sub], v[m]);
            }
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] += sc * act[m][j].scale * float(v[m]);
        } else if constexpr (TY == 29) { // IQ1_M: 56B per 256 elems (branchless SIMD 8*coeff +- 1!)
            const int blk = j >> 3, g = j & 7;
            const uint8_t *p = w_row + blk * 56;
            unsigned bits = 0;
#pragma unroll
            for (int h = 0; h < 4; ++h) bits |= unsigned(p[49 + h * 2] >> 4) << (4 * h);
            float d = d_fp16(uint16_t(bits)) * 0.125f;
            int u0 = 2 * g, u1 = 2 * g + 1;
            int sub0 = (d_u16(p + 48 + 2 * (u0 >> 2)) >> (3 * (u0 & 3))) & 7;
            int sub1 = (d_u16(p + 48 + 2 * (u1 >> 2)) >> (3 * (u1 & 3))) & 7;
            float sc0 = d * float(1 + sub0 * 2);
            float sc1 = d * float(1 + sub1 * 2);
            int v0[M] = {}, v1[M] = {};
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                int oct = g * 4 + sub;
                int u = oct >> 1;
                int mbyte = d_nibble(p[32 + u], oct);
                int code = p[oct] + 256 * (mbyte & 7);
                unsigned d4 = (mbyte & 8) ? 0xFFFFFFFFu : 0x01010101u;
                uint64_t grid = __ldg(&dev_tbl::iq1s_grid[code]);
                int lo_w = int(__vadd4(int((unsigned(grid)       << 3) & 0xF8F8F8F8u), int(d4)));
                int hi_w = int(__vadd4(int((unsigned(grid >> 32) << 3) & 0xF8F8F8F8u), int(d4)));
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    if (sub < 2) {
                        v0[m] = __dp4a(lo_w, act[m][j].q[sub * 2 + 0], v0[m]);
                        v0[m] = __dp4a(hi_w, act[m][j].q[sub * 2 + 1], v0[m]);
                    } else {
                        v1[m] = __dp4a(lo_w, act[m][j].q[sub * 2 + 0], v1[m]);
                        v1[m] = __dp4a(hi_w, act[m][j].q[sub * 2 + 1], v1[m]);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] += (sc0 * float(v0[m]) + sc1 * float(v1[m])) * act[m][j].scale;
        } else if constexpr (TY == 39) { // MXFP4: 17B/32 elems (E8M0 + 16B FP4 E2M1 nibbles)
            const uint8_t *p = w_row + size_t(j) * 17u;
            const float d = d_e8m0_half(p[0]);
            int v[M] = {};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned raw = d_u32(p + 1 + 4 * i);
                const int w0 = d_fp4_lanes(raw & 0x0F0F0F0Fu);
                const int w1 = d_fp4_lanes((raw >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    v[m] = __dp4a(w0, act[m][j].q[i],     v[m]);
                    v[m] = __dp4a(w1, act[m][j].q[i + 4], v[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] += d * act[m][j].scale * float(v[m]);
        } else if constexpr (TY == 40) { // NVFP4: 36B/64 elems (4x FP8 E4M3 sub-scales + 32B FP4 nibbles)
            const uint8_t *p = w_row + size_t(j >> 1) * 36u;
            const int h32 = j & 1;
            const uint8_t sb0 = p[h32 * 2 + 0], sb1 = p[h32 * 2 + 1];
            const float d0 = (sb0 == 127) ? 0.0f : (d_fp8(sb0) * 0.5f);
            const float d1 = (sb1 == 127) ? 0.0f : (d_fp8(sb1) * 0.5f);
            const uint8_t *q0 = p + 4 + h32 * 16;
            const uint8_t *q1 = q0 + 8;
            int v0[M] = {}, v1[M] = {};
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const unsigned r0 = unsigned(d_pack4(q0 + 4 * i));
                const unsigned r1 = unsigned(d_pack4(q1 + 4 * i));
                const int w0_lo = d_fp4_lanes(r0 & 0x0F0F0F0Fu);
                const int w0_hi = d_fp4_lanes((r0 >> 4) & 0x0F0F0F0Fu);
                const int w1_lo = d_fp4_lanes(r1 & 0x0F0F0F0Fu);
                const int w1_hi = d_fp4_lanes((r1 >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    v0[m] = __dp4a(w0_lo, act[m][j].q[i],     v0[m]);
                    v0[m] = __dp4a(w0_hi, act[m][j].q[i + 2], v0[m]);
                    v1[m] = __dp4a(w1_lo, act[m][j].q[i + 4], v1[m]);
                    v1[m] = __dp4a(w1_hi, act[m][j].q[i + 6], v1[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] += act[m][j].scale * (d0 * float(v0[m]) + d1 * float(v1[m]));
        }
    }
}

// 2-row-per-warp branchless Q8_0 GEMV for M >= 4: loads acts[0..M-1] ONCE across 2 weight rows!
// Empirically 1.49x-1.69x faster on attn_qkv/ssm_out and hits 409 GB/s on LM head with 0-ULP parity.
template <int M, int WARPS_PER_BLK>
__global__ void k_gemv_q8_2row(
    const uint8_t *W, size_t row_stride, const QAct32 *acts, int act_stride,
    float *Y, int y_stride, int rows, int K, bool accum, float alpha) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * WARPS_PER_BLK + warp) * 2;
    if (r0 >= rows) return;
    const int r1 = r0 + 1;
    const bool has1 = (r1 < rows);
    const uint8_t *w0 = W + size_t(r0) * row_stride;
    const uint8_t *w1 = has1 ? (w0 + row_stride) : w0;
    const int nb32 = K >> 5;
    float acc0[M] = {}, acc1[M] = {};
    for (int j = lane; j < nb32; j += 32) {
        const uint8_t *p0 = w0 + j * 34;
        const uint8_t *p1 = w1 + j * 34;
        const float d0 = d_half_at(p0), d1 = d_half_at(p1);
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(p0 + 2);
        const uintptr_t a1 = reinterpret_cast<uintptr_t>(p1 + 2);
        const unsigned u0 = unsigned(a0 & 2u), u1 = unsigned(a1 & 2u);
        const unsigned sh0 = u0 << 3, sh1 = u1 << 3;
        const unsigned *ptr0 = reinterpret_cast<const unsigned *>(a0 & ~uintptr_t(3));
        const unsigned *ptr1 = reinterpret_cast<const unsigned *>(a1 & ~uintptr_t(3));
        unsigned prev0 = __ldg(ptr0), prev1 = __ldg(ptr1);
        int v0[M] = {}, v1[M] = {};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned cur0 = (i < 7 || u0) ? __ldg(ptr0 + i + 1) : 0u;
            unsigned cur1 = (i < 7 || u1) ? __ldg(ptr1 + i + 1) : 0u;
            int qw0 = int(__funnelshift_r(prev0, cur0, sh0));
            int qw1 = int(__funnelshift_r(prev1, cur1, sh1));
            prev0 = cur0; prev1 = cur1;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                int aq = acts[size_t(m) * act_stride + j].q[i];
                v0[m] = __dp4a(qw0, aq, v0[m]);
                v1[m] = __dp4a(qw1, aq, v1[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float asc = acts[size_t(m) * act_stride + j].scale;
            acc0[m] += d0 * asc * float(v0[m]);
            acc1[m] += d1 * asc * float(v1[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float s0 = d_warp_sum(acc0[m]);
        float s1 = d_warp_sum(acc1[m]);
        if (lane == 0) {
            float &dst0 = Y[size_t(m) * y_stride + r0];
            dst0 = accum ? (dst0 + alpha * s0) : (alpha * s0);
            if (has1) {
                float &dst1 = Y[size_t(m) * y_stride + r1];
                dst1 = accum ? (dst1 + alpha * s1) : (alpha * s1);
            }
        }
    }
}

template <int TY, int M, int WARPS_PER_BLK>
__global__ void k_gemv_dp4a(
    const uint8_t *W, size_t row_stride, const QAct32 *acts, int act_stride,
    float *Y, int y_stride, int rows, int K, bool accum, float alpha) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * WARPS_PER_BLK + warp;
    if (r >= rows) return;
    const QAct32 *ap[M];
#pragma unroll
    for (int m = 0; m < M; ++m) ap[m] = acts + size_t(m) * act_stride;
    float acc[M] = {};
    warp_gemv_row_dp4a<TY, M>(W + size_t(r) * row_stride, K, ap, acc, lane);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float s = d_warp_sum(acc[m]);
        if (lane == 0) {
            float &dst = Y[size_t(m) * y_stride + r];
            dst = accum ? (dst + alpha * s) : (alpha * s);
        }
    }
}

// Fused single-pass Dual Gate+Up warp dot: loads `act[0..M-1][j]` ONCE across both wg_r and wu_r!
// Empirically 1.19x-1.30x faster on Qwen4 (IQ4_XS, Q5_K, Q4_K) and Flash Next (IQ2_S, IQ2_XXS) with 0.00e+00 diff!
template <int TY, int M>
__device__ __forceinline__ void warp_gemv_dual_row_dp4a(
    const uint8_t *wg_r, const uint8_t *wu_r, int K,
    const QAct32 *const (&act)[M], float (&ag)[M], float (&au)[M], int lane) {
    if constexpr (TY == 23 || TY == 12 || TY == 13 || TY == 22 || TY == 16 || TY == 29 ||
                  TY == 17 || TY == 18 || TY == 21 || TY == 14 || TY == 8 || TY == 2 || TY == 42) {
        const int nb32 = K >> 5;
        for (int j = lane; j < nb32; j += 32) {
            const int blk = j >> 3, g = j & 7;
            (void)blk; (void)g;
            if constexpr (TY == 23) { // IQ4_XS: 136B/256
                const uint8_t *pg = wg_r + blk * 136, *pu = wu_r + blk * 136;
                int scg = d_nibble(pg[4 + (g >> 1)], g) + 16 * int((d_u16(pg + 2) >> (2 * g)) & 3u) - 32;
                int scu = d_nibble(pu[4 + (g >> 1)], g) + 16 * int((d_u16(pu + 2) >> (2 * g)) & 3u) - 32;
                float dg = d_half_at(pg) * float(scg);
                float du = d_half_at(pu) * float(scu);
                const uint8_t *qsg = pg + 8 + g * 16, *qsu = pu + 8 + g * 16;
                int vg[M] = {}, vu[M] = {};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    unsigned rg = unsigned(d_pack4_u32(qsg + i * 4));
                    unsigned ru = unsigned(d_pack4_u32(qsu + i * 4));
                    const int wg0 = d_iq4_lanes(rg), wg1 = d_iq4_lanes(rg >> 4);
                    const int wu0 = d_iq4_lanes(ru), wu1 = d_iq4_lanes(ru >> 4);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        int aq0 = act[m][j].q[i], aq1 = act[m][j].q[i + 4];
                        vg[m] = __dp4a(wg0, aq0, vg[m]); vg[m] = __dp4a(wg1, aq1, vg[m]);
                        vu[m] = __dp4a(wu0, aq0, vu[m]); vu[m] = __dp4a(wu1, aq1, vu[m]);
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float asc = act[m][j].scale;
                    ag[m] += dg * asc * float(vg[m]);
                    au[m] += du * asc * float(vu[m]);
                }
            } else if constexpr (TY == 12) { // Q4_K: 144B/256
                const uint8_t *pg = wg_r + blk * 144, *pu = wu_r + blk * 144;
                uint8_t scg, mng, scu, mnu;
                d_scale_min_k4(g, pg + 4, &scg, &mng);
                d_scale_min_k4(g, pu + 4, &scu, &mnu);
                const uint8_t *qsg = pg + 16 + 32 * (g >> 1), *qsu = pu + 16 + 32 * (g >> 1);
                const int sh = 4 * (g & 1);
                int vg[M] = {}, vu[M] = {};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int wg = (unsigned(d_pack4_u32(qsg + 4 * i)) >> sh) & 0x0f0f0f0f;
                    int wu = (unsigned(d_pack4_u32(qsu + 4 * i)) >> sh) & 0x0f0f0f0f;
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        int aq = act[m][j].q[i];
                        vg[m] = __dp4a(wg, aq, vg[m]);
                        vu[m] = __dp4a(wu, aq, vu[m]);
                    }
                }
                float dsg = d_half_at(pg) * float(scg), dmg = d_half_at(pg + 2) * float(mng);
                float dsu = d_half_at(pu) * float(scu), dmu = d_half_at(pu + 2) * float(mnu);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float asc = act[m][j].scale;
                    float qsum = float(int(act[m][j].qsum16[0]) + int(act[m][j].qsum16[1]));
                    ag[m] += asc * (dsg * float(vg[m]) - dmg * qsum);
                    au[m] += asc * (dsu * float(vu[m]) - dmu * qsum);
                }
            } else if constexpr (TY == 13) { // Q5_K: 176B/256
                const uint8_t *pg = wg_r + blk * 176, *pu = wu_r + blk * 176;
                uint8_t scg, mng, scu, mnu;
                d_scale_min_k4(g, pg + 4, &scg, &mng);
                d_scale_min_k4(g, pu + 4, &scu, &mnu);
                const uint8_t *qhg = pg + 16, *qsg = pg + 48 + 32 * (g >> 1);
                const uint8_t *qhu = pu + 16, *qsu = pu + 48 + 32 * (g >> 1);
                const int sh = 4 * (g & 1);
                int vg[M] = {}, vu[M] = {};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int wg = int(((unsigned(d_pack4_u32(qsg + 4 * i)) >> sh) & 0x0f0f0f0fu) |
                                 (((unsigned(d_pack4_u32(qhg + 4 * i)) >> g) & 0x01010101u) << 4));
                    int wu = int(((unsigned(d_pack4_u32(qsu + 4 * i)) >> sh) & 0x0f0f0f0fu) |
                                 (((unsigned(d_pack4_u32(qhu + 4 * i)) >> g) & 0x01010101u) << 4));
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        int aq = act[m][j].q[i];
                        vg[m] = __dp4a(wg, aq, vg[m]);
                        vu[m] = __dp4a(wu, aq, vu[m]);
                    }
                }
                float dsg = d_half_at(pg) * float(scg), dmg = d_half_at(pg + 2) * float(mng);
                float dsu = d_half_at(pu) * float(scu), dmu = d_half_at(pu + 2) * float(mnu);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float asc = act[m][j].scale;
                    float qsum = float(int(act[m][j].qsum16[0]) + int(act[m][j].qsum16[1]));
                    ag[m] += asc * (dsg * float(vg[m]) - dmg * qsum);
                    au[m] += asc * (dsu * float(vu[m]) - dmu * qsum);
                }
            } else if constexpr (TY == 22) { // IQ2_S: 82B/256
                const uint8_t *pg = wg_r + blk * 82, *pu = wu_r + blk * 82;
                float dg = d_half_at(pg) * 0.25f, du = d_half_at(pu) * 0.25f;
                unsigned scbg = pg[74 + g], scbu = pu[74 + g];
                float sg0 = dg * (0.5f + float(scbg & 15)), sg1 = dg * (0.5f + float(scbg >> 4));
                float su0 = du * (0.5f + float(scbu & 15)), su1 = du * (0.5f + float(scbu >> 4));
                int vg0[M] = {}, vg1[M] = {}, vu0[M] = {}, vu1[M] = {};
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int oct = g * 4 + sub;
                    uint64_t gg = __ldg(&dev_tbl::iq2s_grid[pg[2 + oct] + 256 * ((pg[66 + g] >> (2 * sub)) & 3)]);
                    uint64_t gu = __ldg(&dev_tbl::iq2s_grid[pu[2 + oct] + 256 * ((pu[66 + g] >> (2 * sub)) & 3)]);
                    unsigned sgg = pg[34 + oct], sgu = pu[34 + oct];
                    int wg0 = d_apply_sign4(unsigned(gg), sgg), wg1 = d_apply_sign4(unsigned(gg >> 32), sgg >> 4);
                    int wu0 = d_apply_sign4(unsigned(gu), sgu), wu1 = d_apply_sign4(unsigned(gu >> 32), sgu >> 4);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        int aq0 = act[m][j].q[sub * 2 + 0], aq1 = act[m][j].q[sub * 2 + 1];
                        if (sub < 2) {
                            vg0[m] = __dp4a(wg0, aq0, vg0[m]); vg0[m] = __dp4a(wg1, aq1, vg0[m]);
                            vu0[m] = __dp4a(wu0, aq0, vu0[m]); vu0[m] = __dp4a(wu1, aq1, vu0[m]);
                        } else {
                            vg1[m] = __dp4a(wg0, aq0, vg1[m]); vg1[m] = __dp4a(wg1, aq1, vg1[m]);
                            vu1[m] = __dp4a(wu0, aq0, vu1[m]); vu1[m] = __dp4a(wu1, aq1, vu1[m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float asc = act[m][j].scale;
                    ag[m] += (sg0 * float(vg0[m]) + sg1 * float(vg1[m])) * asc;
                    au[m] += (su0 * float(vu0[m]) + su1 * float(vu1[m])) * asc;
                }
            } else if constexpr (TY == 16) { // IQ2_XXS: 66B/256
                const uint8_t *pg = wg_r + blk * 66, *pu = wu_r + blk * 66;
                const uint8_t *rg = pg + 2 + 8 * g, *ru = pu + 2 + 8 * g;
                unsigned mg = d_u32(rg + 4), mu = d_u32(ru + 4);
                float sg = d_half_at(pg) * 0.25f * (0.5f + float(mg >> 28));
                float su = d_half_at(pu) * 0.25f * (0.5f + float(mu >> 28));
                int vg[M] = {}, vu[M] = {};
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    uint64_t gg = __ldg(&dev_tbl::iq2xxs_grid[rg[sub]]);
                    uint64_t gu = __ldg(&dev_tbl::iq2xxs_grid[ru[sub]]);
                    unsigned sgg = d_sign7((mg >> (7 * sub)) & 127u);
                    unsigned sgu = d_sign7((mu >> (7 * sub)) & 127u);
                    int wg0 = d_apply_sign4(unsigned(gg), sgg), wg1 = d_apply_sign4(unsigned(gg >> 32), sgg >> 4);
                    int wu0 = d_apply_sign4(unsigned(gu), sgu), wu1 = d_apply_sign4(unsigned(gu >> 32), sgu >> 4);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        int aq0 = act[m][j].q[sub * 2 + 0], aq1 = act[m][j].q[sub * 2 + 1];
                        vg[m] = __dp4a(wg0, aq0, vg[m]); vg[m] = __dp4a(wg1, aq1, vg[m]);
                        vu[m] = __dp4a(wu0, aq0, vu[m]); vu[m] = __dp4a(wu1, aq1, vu[m]);
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float asc = act[m][j].scale;
                    ag[m] += sg * float(vg[m]) * asc;
                    au[m] += su * float(vu[m]) * asc;
                }
            } else if constexpr (TY == 29) { // IQ1_M: 56B/256
                const uint8_t *pg = wg_r + blk * 56, *pu = wu_r + blk * 56;
                unsigned bg = 0, bu = 0;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    bg |= unsigned(pg[49 + h * 2] >> 4) << (4 * h);
                    bu |= unsigned(pu[49 + h * 2] >> 4) << (4 * h);
                }
                float dg = d_fp16(uint16_t(bg)) * 0.125f, du = d_fp16(uint16_t(bu)) * 0.125f;
                int u0 = 2 * g, u1 = 2 * g + 1;
                float sg0 = dg * float(1 + 2 * ((d_u16(pg + 48 + 2 * (u0 >> 2)) >> (3 * (u0 & 3))) & 7));
                float sg1 = dg * float(1 + 2 * ((d_u16(pg + 48 + 2 * (u1 >> 2)) >> (3 * (u1 & 3))) & 7));
                float su0 = du * float(1 + 2 * ((d_u16(pu + 48 + 2 * (u0 >> 2)) >> (3 * (u0 & 3))) & 7));
                float su1 = du * float(1 + 2 * ((d_u16(pu + 48 + 2 * (u1 >> 2)) >> (3 * (u1 & 3))) & 7));
                int vg0[M] = {}, vg1[M] = {}, vu0[M] = {}, vu1[M] = {};
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    int oct = g * 4 + sub, u = oct >> 1;
                    int mg = d_nibble(pg[32 + u], oct), mu = d_nibble(pu[32 + u], oct);
                    uint64_t gg = __ldg(&dev_tbl::iq1s_grid[pg[oct] + 256 * (mg & 7)]);
                    uint64_t gu = __ldg(&dev_tbl::iq1s_grid[pu[oct] + 256 * (mu & 7)]);
                    unsigned dg4 = (mg & 8) ? 0xFFFFFFFFu : 0x01010101u;
                    unsigned du4 = (mu & 8) ? 0xFFFFFFFFu : 0x01010101u;
                    int wg0 = int(__vadd4(int((unsigned(gg)       << 3) & 0xF8F8F8F8u), int(dg4)));
                    int wg1 = int(__vadd4(int((unsigned(gg >> 32) << 3) & 0xF8F8F8F8u), int(dg4)));
                    int wu0 = int(__vadd4(int((unsigned(gu)       << 3) & 0xF8F8F8F8u), int(du4)));
                    int wu1 = int(__vadd4(int((unsigned(gu >> 32) << 3) & 0xF8F8F8F8u), int(du4)));
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        int aq0 = act[m][j].q[sub * 2 + 0], aq1 = act[m][j].q[sub * 2 + 1];
                        if (sub < 2) {
                            vg0[m] = __dp4a(wg0, aq0, vg0[m]); vg0[m] = __dp4a(wg1, aq1, vg0[m]);
                            vu0[m] = __dp4a(wu0, aq0, vu0[m]); vu0[m] = __dp4a(wu1, aq1, vu0[m]);
                        } else {
                            vg1[m] = __dp4a(wg0, aq0, vg1[m]); vg1[m] = __dp4a(wg1, aq1, vg1[m]);
                            vu1[m] = __dp4a(wu0, aq0, vu1[m]); vu1[m] = __dp4a(wu1, aq1, vu1[m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float asc = act[m][j].scale;
                    ag[m] += (sg0 * float(vg0[m]) + sg1 * float(vg1[m])) * asc;
                    au[m] += (su0 * float(vu0[m]) + su1 * float(vu1[m])) * asc;
                }
            } else if constexpr (TY == 17) { // IQ2_XS: 74B/256 (Flash Next primary quant!)
                const uint8_t *pg = wg_r + blk * 74, *pu = wu_r + blk * 74;
                float dg = d_half_at(pg) * 0.25f, du = d_half_at(pu) * 0.25f;
                unsigned scbg = pg[66 + g], scbu = pu[66 + g];
                float sg0 = dg * (0.5f + float(scbg & 15)), sg1 = dg * (0.5f + float(scbg >> 4));
                float su0 = du * (0.5f + float(scbu & 15)), su1 = du * (0.5f + float(scbu >> 4));
                int vg0[M] = {}, vg1[M] = {}, vu0[M] = {}, vu1[M] = {};
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int oct = g * 4 + sub;
                    unsigned wdg = d_u16(pg + 2 + 2 * oct), wdu = d_u16(pu + 2 + 2 * oct);
                    uint64_t gg = __ldg(&dev_tbl::iq2xs_grid[wdg & 511u]);
                    uint64_t gu = __ldg(&dev_tbl::iq2xs_grid[wdu & 511u]);
                    unsigned sgg = d_sign7(wdg >> 9), sgu = d_sign7(wdu >> 9);
                    int wg0 = d_apply_sign4(unsigned(gg), sgg), wg1 = d_apply_sign4(unsigned(gg >> 32), sgg >> 4);
                    int wu0 = d_apply_sign4(unsigned(gu), sgu), wu1 = d_apply_sign4(unsigned(gu >> 32), sgu >> 4);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        int aq0 = act[m][j].q[sub * 2 + 0], aq1 = act[m][j].q[sub * 2 + 1];
                        if (sub < 2) {
                            vg0[m] = __dp4a(wg0, aq0, vg0[m]); vg0[m] = __dp4a(wg1, aq1, vg0[m]);
                            vu0[m] = __dp4a(wu0, aq0, vu0[m]); vu0[m] = __dp4a(wu1, aq1, vu0[m]);
                        } else {
                            vg1[m] = __dp4a(wg0, aq0, vg1[m]); vg1[m] = __dp4a(wg1, aq1, vg1[m]);
                            vu1[m] = __dp4a(wu0, aq0, vu1[m]); vu1[m] = __dp4a(wu1, aq1, vu1[m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float asc = act[m][j].scale;
                    ag[m] += (sg0 * float(vg0[m]) + sg1 * float(vg1[m])) * asc;
                    au[m] += (su0 * float(vu0[m]) + su1 * float(vu1[m])) * asc;
                }
            } else if constexpr (TY == 18) { // IQ3_XXS: 98B/256
                const uint8_t *pg = wg_r + blk * 98, *pu = wu_r + blk * 98;
                unsigned mg = d_u32(pg + 66 + 4 * g), mu = d_u32(pu + 66 + 4 * g);
                float sg = d_half_at(pg) * (0.5f + float(mg >> 28)) * 0.5f;
                float su = d_half_at(pu) * (0.5f + float(mu >> 28)) * 0.5f;
                int vg[M] = {}, vu[M] = {};
#pragma unroll
                for (int sub = 0; sub < 8; ++sub) {
                    unsigned wdg = __ldg(&dev_tbl::iq3xxs_grid[pg[2 + g * 8 + sub]]);
                    unsigned wdu = __ldg(&dev_tbl::iq3xxs_grid[pu[2 + g * 8 + sub]]);
                    unsigned sgg = d_sign7((mg >> (7 * (sub >> 1))) & 127u) >> (4 * (sub & 1));
                    unsigned sgu = d_sign7((mu >> (7 * (sub >> 1))) & 127u) >> (4 * (sub & 1));
                    int wg = d_apply_sign4(wdg, sgg), wu = d_apply_sign4(wdu, sgu);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        int aq = act[m][j].q[sub];
                        vg[m] = __dp4a(wg, aq, vg[m]);
                        vu[m] = __dp4a(wu, aq, vu[m]);
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float asc = act[m][j].scale;
                    ag[m] += sg * asc * float(vg[m]);
                    au[m] += su * asc * float(vu[m]);
                }
            } else if constexpr (TY == 21) { // IQ3_S: 110B/256
                const uint8_t *pg = wg_r + blk * 110, *pu = wu_r + blk * 110;
                float sg = d_half_at(pg) * float(1 + 2 * d_nibble(pg[106 + (g >> 1)], g));
                float su = d_half_at(pu) * float(1 + 2 * d_nibble(pu[106 + (g >> 1)], g));
                int vg[M] = {}, vu[M] = {};
#pragma unroll
                for (int sub = 0; sub < 8; ++sub) {
                    int idx = g * 8 + sub;
                    unsigned wdg = __ldg(&dev_tbl::iq3s_grid[pg[2 + idx] + 256 * ((pg[66 + g] >> sub) & 1)]);
                    unsigned wdu = __ldg(&dev_tbl::iq3s_grid[pu[2 + idx] + 256 * ((pu[66 + g] >> sub) & 1)]);
                    unsigned sgg = (pg[74 + (idx >> 1)] >> (4 * (sub & 1))) & 15u;
                    unsigned sgu = (pu[74 + (idx >> 1)] >> (4 * (sub & 1))) & 15u;
                    int wg = d_apply_sign4(wdg, sgg), wu = d_apply_sign4(wdu, sgu);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        int aq = act[m][j].q[sub];
                        vg[m] = __dp4a(wg, aq, vg[m]);
                        vu[m] = __dp4a(wu, aq, vu[m]);
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float asc = act[m][j].scale;
                    ag[m] += sg * asc * float(vg[m]);
                    au[m] += su * asc * float(vu[m]);
                }
            } else if constexpr (TY == 14) { // Q6_K: 210B/256
                const uint8_t *pg = wg_r + blk * 210, *pu = wu_r + blk * 210;
                float dg = d_half_at(pg + 208), du = d_half_at(pu + 208);
                const uint8_t *qlg = pg + 64 * (g >> 2) + 32 * (g & 1), *qhg = pg + 128 + 32 * (g >> 2);
                const uint8_t *qlu = pu + 64 * (g >> 2) + 32 * (g & 1), *qhu = pu + 128 + 32 * (g >> 2);
                int lsh = 4 * ((g >> 1) & 1), hsh = 2 * (g & 3);
                int sg0 = int(int8_t(pg[192 + 2 * g + 0])), sg1 = int(int8_t(pg[192 + 2 * g + 1]));
                int su0 = int(int8_t(pu[192 + 2 * g + 0])), su1 = int(int8_t(pu[192 + 2 * g + 1]));
                int vg0[M] = {}, vg1[M] = {}, vu0[M] = {}, vu1[M] = {};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int wg0 = int(__vsub4(int(((unsigned(d_pack4(qlg + 4 * i)) >> lsh) & 0x0f0f0f0fu) |
                                              (((unsigned(d_pack4(qhg + 4 * i)) >> hsh) & 0x03030303u) << 4)), 0x20202020));
                    int wg1 = int(__vsub4(int(((unsigned(d_pack4(qlg + 16 + 4 * i)) >> lsh) & 0x0f0f0f0fu) |
                                              (((unsigned(d_pack4(qhg + 16 + 4 * i)) >> hsh) & 0x03030303u) << 4)), 0x20202020));
                    int wu0 = int(__vsub4(int(((unsigned(d_pack4(qlu + 4 * i)) >> lsh) & 0x0f0f0f0fu) |
                                              (((unsigned(d_pack4(qhu + 4 * i)) >> hsh) & 0x03030303u) << 4)), 0x20202020));
                    int wu1 = int(__vsub4(int(((unsigned(d_pack4(qlu + 16 + 4 * i)) >> lsh) & 0x0f0f0f0fu) |
                                              (((unsigned(d_pack4(qhu + 16 + 4 * i)) >> hsh) & 0x03030303u) << 4)), 0x20202020));
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        int aq0 = act[m][j].q[i], aq1 = act[m][j].q[i + 4];
                        vg0[m] = __dp4a(wg0, aq0, vg0[m]); vg1[m] = __dp4a(wg1, aq1, vg1[m]);
                        vu0[m] = __dp4a(wu0, aq0, vu0[m]); vu1[m] = __dp4a(wu1, aq1, vu1[m]);
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float asc = act[m][j].scale;
                    ag[m] += dg * asc * float(sg0 * vg0[m] + sg1 * vg1[m]);
                    au[m] += du * asc * float(su0 * vu0[m] + su1 * vu1[m]);
                }
            } else if constexpr (TY == 8) { // Q8_0: 34B/32 (Shared Expert & Q8 layers!)
                const uint8_t *pg = wg_r + size_t(j) * 34u, *pu = wu_r + size_t(j) * 34u;
                float dg = d_half_at(pg), du = d_half_at(pu);
                const uintptr_t ag_a = reinterpret_cast<uintptr_t>(pg + 2);
                const uintptr_t au_a = reinterpret_cast<uintptr_t>(pu + 2);
                const unsigned ug = unsigned(ag_a & 2u), uu = unsigned(au_a & 2u);
                const unsigned shg = ug << 3, shu = uu << 3;
                const unsigned *ptrg = reinterpret_cast<const unsigned *>(ag_a & ~uintptr_t(3));
                const unsigned *ptru = reinterpret_cast<const unsigned *>(au_a & ~uintptr_t(3));
                unsigned prevg = __ldg(ptrg), prevu = __ldg(ptru);
                int vg[M] = {}, vu[M] = {};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    unsigned curg = (i < 7 || ug) ? __ldg(ptrg + i + 1) : 0u;
                    unsigned curu = (i < 7 || uu) ? __ldg(ptru + i + 1) : 0u;
                    int qwg = int(__funnelshift_r(prevg, curg, shg));
                    int qwu = int(__funnelshift_r(prevu, curu, shu));
                    prevg = curg; prevu = curu;
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        int aq = act[m][j].q[i];
                        vg[m] = __dp4a(qwg, aq, vg[m]);
                        vu[m] = __dp4a(qwu, aq, vu[m]);
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float asc = act[m][j].scale;
                    ag[m] += dg * asc * float(vg[m]);
                    au[m] += du * asc * float(vu[m]);
                }
            } else if constexpr (TY == 2) { // Q4_0: 18B/32
                const uint8_t *pg = wg_r + size_t(j) * 18u, *pu = wu_r + size_t(j) * 18u;
                float dg = d_half_at(pg), du = d_half_at(pu);
                int vg[M] = {}, vu[M] = {};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    unsigned rg = unsigned(d_pack4(pg + 2 + i * 4));
                    unsigned ru = unsigned(d_pack4(pu + 2 + i * 4));
                    int wg0 = int(__vsub4(int(rg & 0x0f0f0f0fu), 0x08080808));
                    int wg1 = int(__vsub4(int((rg >> 4) & 0x0f0f0f0fu), 0x08080808));
                    int wu0 = int(__vsub4(int(ru & 0x0f0f0f0fu), 0x08080808));
                    int wu1 = int(__vsub4(int((ru >> 4) & 0x0f0f0f0fu), 0x08080808));
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        int aq0 = act[m][j].q[i], aq1 = act[m][j].q[i + 4];
                        vg[m] = __dp4a(wg0, aq0, vg[m]); vg[m] = __dp4a(wg1, aq1, vg[m]);
                        vu[m] = __dp4a(wu0, aq0, vu[m]); vu[m] = __dp4a(wu1, aq1, vu[m]);
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float asc = act[m][j].scale;
                    ag[m] += dg * asc * float(vg[m]);
                    au[m] += du * asc * float(vu[m]);
                }
            } else if constexpr (TY == 42) { // Q2_0: 18B/64 elems (bias -1, exact match to warp_gemv_row_dp4a<42>!)
                const uint8_t *pg = wg_r + size_t(j >> 1) * 18u, *pu = wu_r + size_t(j >> 1) * 18u;
                float dg = d_half_at(pg), du = d_half_at(pu);
                const uint8_t *qsg = pg + 2 + (j & 1) * 8, *qsu = pu + 2 + (j & 1) * 8;
                auto load_q2_u64 = [](const uint8_t *qs, unsigned &raw0, unsigned &raw1) {
                    const uintptr_t addr = reinterpret_cast<uintptr_t>(qs);
                    const unsigned unal = unsigned(addr & 2u);
                    const unsigned sh = unal << 3;
                    const unsigned *w32 = reinterpret_cast<const unsigned *>(addr & ~uintptr_t(3));
                    const unsigned a0 = __ldg(w32);
                    const unsigned a1 = __ldg(w32 + 1);
                    const unsigned a2 = unal ? d_u16(qs + 6) : 0u;
                    raw0 = __funnelshift_r(a0, a1, sh);
                    raw1 = __funnelshift_r(a1, a2, sh);
                };
                unsigned rg0, rg1, ru0, ru1;
                load_q2_u64(qsg, rg0, rg1);
                load_q2_u64(qsu, ru0, ru1);
                int vg[M] = {}, vu[M] = {};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const unsigned bg = ((i < 4 ? rg0 : rg1) >> (8 * (i & 3))) & 0xFFu;
                    const unsigned bu = ((i < 4 ? ru0 : ru1) >> (8 * (i & 3))) & 0xFFu;
                    unsigned qg = (bg | (bg << 12)) & 0x000F000Fu;
                    qg = (qg | (qg << 6)) & 0x03030303u;
                    unsigned qu = (bu | (bu << 12)) & 0x000F000Fu;
                    qu = (qu | (qu << 6)) & 0x03030303u;
                    const int wg = int(__vsub4(int(qg), 0x01010101));
                    const int wu = int(__vsub4(int(qu), 0x01010101));
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        int aq = act[m][j].q[i];
                        vg[m] = __dp4a(wg, aq, vg[m]);
                        vu[m] = __dp4a(wu, aq, vu[m]);
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float asc = act[m][j].scale;
                    ag[m] += dg * asc * float(vg[m]);
                    au[m] += du * asc * float(vu[m]);
                }
            }
        }
        return;
    }
    warp_gemv_row_dp4a<TY, M>(wg_r, K, act, ag, lane);
    warp_gemv_row_dp4a<TY, M>(wu_r, K, act, au, lane);
}

// Fused Dual Gate+Up + SwiGLU kernel: computes `SiLU(W_gate * x) * (W_up * x)` in ONE launch,
// cutting kernel launches and global activation traffic for every MoE & shared expert!
template <int TY, int M>
__global__ void k_gemv_dual_swiglu_dp4a(
    const uint8_t *Wg, const uint8_t *Wu, size_t row_stride,
    const QAct32 *acts, int act_stride, float *Y, int y_stride, int rows, int K) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    const QAct32 *ap[M];
#pragma unroll
    for (int m = 0; m < M; ++m) ap[m] = acts + size_t(m) * act_stride;
    float ag[M] = {}, au[M] = {};
    warp_gemv_dual_row_dp4a<TY, M>(Wg + size_t(r) * row_stride, Wu + size_t(r) * row_stride, K, ap, ag, au, lane);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float sg = d_warp_sum(ag[m]);
        float su = d_warp_sum(au[m]);
        if (lane == 0) {
            float silu_g = sg / (1.0f + expf(-sg));
            Y[size_t(m) * y_stride + r] = silu_g * su;
        }
    }
}

// Multi-warp BF16 GEMV for wide-K medium-row matrices (hc_down: rows=256..320, K=8192..10240).
// Empirically 2.03x faster on Qwen4 hc_down (mw4) and 1.33x faster on Flash Next hc_down (mw8)!
template <int M, int NWARP>
__global__ void k_gemv_bf16_mw(
    const uint8_t *W, size_t row_stride, const float *X, int x_stride,
    float *Y, int y_stride, int rows, int K, bool accum, float alpha) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const uint4 *w_u4 = reinterpret_cast<const uint4 *>(W + size_t(r) * row_stride);
    const int n8 = K >> 3;
    float acc[M] = {};
    for (int i = tid; i < n8; i += NWARP * 32) {
        uint4 wv = __ldg(w_u4 + i);
        float w0 = __uint_as_float((wv.x & 0xFFFFu) << 16);
        float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
        float w2 = __uint_as_float((wv.y & 0xFFFFu) << 16);
        float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
        float w4 = __uint_as_float((wv.z & 0xFFFFu) << 16);
        float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
        float w6 = __uint_as_float((wv.w & 0xFFFFu) << 16);
        float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
        const int xoff = i << 3;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float *xm = X + size_t(m) * x_stride + xoff;
            float4 x0 = __ldg(reinterpret_cast<const float4 *>(xm));
            float4 x1 = __ldg(reinterpret_cast<const float4 *>(xm + 4));
            float s = acc[m];
            s = fmaf(w0, x0.x, s); s = fmaf(w1, x0.y, s);
            s = fmaf(w2, x0.z, s); s = fmaf(w3, x0.w, s);
            s = fmaf(w4, x1.x, s); s = fmaf(w5, x1.y, s);
            s = fmaf(w6, x1.z, s); s = fmaf(w7, x1.w, s);
            acc[m] = s;
        }
    }
    __shared__ float smem[M][NWARP];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float ws = d_warp_sum(acc[m]);
        if (lane == 0) smem[m][wid] = ws;
    }
    __syncthreads();
    if (wid == 0 && lane < M) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < NWARP; ++w) s += smem[lane][w];
        float &dst = Y[size_t(lane) * y_stride + r];
        dst = accum ? (dst + alpha * s) : (alpha * s);
    }
}

// 8-thread sub-warp BF16 GEMV for small-K tall matrices (hc_up: rows=8192..10240, K=256..320).
// Eliminates idle lanes on K=320 and cuts warp shuffle overhead (1.13x-1.17x faster!).
template <int M>
__global__ void k_gemv_bf16_sub8(
    const uint8_t *W, size_t row_stride, const float *X, int x_stride,
    float *Y, int y_stride, int rows, int K, bool accum, float alpha) {
    const int tid = threadIdx.x;
    const int sub_id = tid >> 3;
    const int lane8  = tid & 7;
    const int r = blockIdx.x * 16 + sub_id;
    if (r >= rows) return;
    const uint4 *w_u4 = reinterpret_cast<const uint4 *>(W + size_t(r) * row_stride);
    const int n8 = K >> 3;
    float acc[M] = {};
    for (int i = lane8; i < n8; i += 8) {
        uint4 wv = __ldg(w_u4 + i);
        float w0 = __uint_as_float((wv.x & 0xFFFFu) << 16);
        float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
        float w2 = __uint_as_float((wv.y & 0xFFFFu) << 16);
        float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
        float w4 = __uint_as_float((wv.z & 0xFFFFu) << 16);
        float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
        float w6 = __uint_as_float((wv.w & 0xFFFFu) << 16);
        float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
        const int xoff = i << 3;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float *xm = X + size_t(m) * x_stride + xoff;
            float4 x0 = __ldg(reinterpret_cast<const float4 *>(xm));
            float4 x1 = __ldg(reinterpret_cast<const float4 *>(xm + 4));
            float s = acc[m];
            s = fmaf(w0, x0.x, s); s = fmaf(w1, x0.y, s);
            s = fmaf(w2, x0.z, s); s = fmaf(w3, x0.w, s);
            s = fmaf(w4, x1.x, s); s = fmaf(w5, x1.y, s);
            s = fmaf(w6, x1.z, s); s = fmaf(w7, x1.w, s);
            acc[m] = s;
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float s = acc[m];
        s += __shfl_xor_sync(0xffffffff, s, 4);
        s += __shfl_xor_sync(0xffffffff, s, 2);
        s += __shfl_xor_sync(0xffffffff, s, 1);
        if (lane8 == 0) {
            float &dst = Y[size_t(m) * y_stride + r];
            dst = accum ? (dst + alpha * s) : (alpha * s);
        }
    }
}

// 128-bit Vectorized BF16 GEMV (8x BF16 per uint4 load -> saturates 504 GB/s GDDR6X!)
// Requires K % 8 == 0 and 16-byte aligned row start (guaranteed by AutoPack 64B align & K % 32 == 0).
template <int M, int WARPS_PER_BLK>
__global__ void k_gemv_bf16_vec8(
    const uint8_t *W, size_t row_stride, const float *X, int x_stride,
    float *Y, int y_stride, int rows, int K, bool accum, float alpha) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * WARPS_PER_BLK + warp;
    if (r >= rows) return;
    const uint4 *w_u4 = reinterpret_cast<const uint4 *>(W + size_t(r) * row_stride);
    const int n8 = K >> 3;
    float acc[M] = {};
    for (int i = lane; i < n8; i += 32) {
        uint4 wv = __ldg(w_u4 + i);
        float w0 = __uint_as_float((wv.x & 0xFFFFu) << 16);
        float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
        float w2 = __uint_as_float((wv.y & 0xFFFFu) << 16);
        float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
        float w4 = __uint_as_float((wv.z & 0xFFFFu) << 16);
        float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
        float w6 = __uint_as_float((wv.w & 0xFFFFu) << 16);
        float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
        int xoff = i << 3;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float *xm = X + size_t(m) * x_stride + xoff;
            float4 x0 = __ldg(reinterpret_cast<const float4 *>(xm));
            float4 x1 = __ldg(reinterpret_cast<const float4 *>(xm + 4));
            float s = acc[m];
            s = fmaf(w0, x0.x, s); s = fmaf(w1, x0.y, s);
            s = fmaf(w2, x0.z, s); s = fmaf(w3, x0.w, s);
            s = fmaf(w4, x1.x, s); s = fmaf(w5, x1.y, s);
            s = fmaf(w6, x1.z, s); s = fmaf(w7, x1.w, s);
            acc[m] = s;
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float s = d_warp_sum(acc[m]);
        if (lane == 0) {
            float &dst = Y[size_t(m) * y_stride + r];
            dst = accum ? (dst + alpha * s) : (alpha * s);
        }
    }
}

// Wide Multi-Warp BF16 GEMV for small-row / wide-K matrices (e.g. hc_inject rows=4 K=8192, ssm_alpha/beta rows=32..48 K=2048).
// Grid = (rows), Block = 256 (8 warps cooperatively reduce ONE row -> 8x higher SM utilization!).
template <int M>
__global__ void k_gemv_bf16_wide(
    const uint8_t *W, size_t row_stride, const float *X, int x_stride,
    float *Y, int y_stride, int rows, int K, bool accum, float alpha) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    const uint4 *w_u4 = reinterpret_cast<const uint4 *>(W + size_t(r) * row_stride);
    const int n8 = K >> 3;
    float acc[M] = {};
    for (int i = tid; i < n8; i += 256) {
        uint4 wv = __ldg(w_u4 + i);
        float w0 = __uint_as_float((wv.x & 0xFFFFu) << 16);
        float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
        float w2 = __uint_as_float((wv.y & 0xFFFFu) << 16);
        float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
        float w4 = __uint_as_float((wv.z & 0xFFFFu) << 16);
        float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
        float w6 = __uint_as_float((wv.w & 0xFFFFu) << 16);
        float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
        int xoff = i << 3;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float *xm = X + size_t(m) * x_stride + xoff;
            float4 x0 = __ldg(reinterpret_cast<const float4 *>(xm));
            float4 x1 = __ldg(reinterpret_cast<const float4 *>(xm + 4));
            float s = acc[m];
            s = fmaf(w0, x0.x, s); s = fmaf(w1, x0.y, s);
            s = fmaf(w2, x0.z, s); s = fmaf(w3, x0.w, s);
            s = fmaf(w4, x1.x, s); s = fmaf(w5, x1.y, s);
            s = fmaf(w6, x1.z, s); s = fmaf(w7, x1.w, s);
            acc[m] = s;
        }
    }
    __shared__ float smem[M][8];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float ws = d_warp_sum(acc[m]);
        if (lane == 0) smem[m][wid] = ws;
    }
    __syncthreads();
    if (wid == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = (lane < 8) ? smem[m][lane] : 0.0f;
            float s = d_warp_sum(v);
            if (lane == 0) {
                float &dst = Y[size_t(m) * y_stride + r];
                dst = accum ? (dst + alpha * s) : (alpha * s);
            }
        }
    }
}

// Universal multi-row compact subset GEMV (e.g. DFlash2 draft_vocab LM head across ALL M=1..7 slots
// reading each vocab row ONCE from VRAM — supports ALL fast DP4A quant types!).
template <int TY, int M>
__global__ void k_subset_gemv_dp4a(
    const uint8_t *W, size_t row_stride, const int *row_ids, int n_sub,
    const QAct32 *acts, int act_stride, int K,
    float *out_logits, int logit_stride) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * 4 + warp;
    if (idx >= n_sub) return;
    int tok = row_ids[idx];
    const uint8_t *w_row = W + size_t(tok) * row_stride;
    const QAct32 *ap[M];
#pragma unroll
    for (int m = 0; m < M; ++m) ap[m] = acts + size_t(m) * act_stride;
    float acc[M] = {};
    warp_gemv_row_dp4a<TY, M>(w_row, K, ap, acc, lane);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float s = d_warp_sum(acc[m]);
        if (lane == 0) out_logits[size_t(m) * logit_stride + idx] = s;
    }
}

// Fast FP32/BF16/F16 + universal fallback GEMV (exact for ALL 31 formats!).
template <int M>
__global__ void k_gemv_generic(
    int ty, const uint8_t *W, size_t row_stride, const float *X, int x_stride,
    float *Y, int y_stride, int rows, int K, bool accum, float alpha, int be, int bb) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    const uint8_t *w_row = W + size_t(r) * row_stride;
    float acc[M] = {};

    if (ty == 30) { // Fast BF16 vectorized
        const uint16_t *w16 = reinterpret_cast<const uint16_t *>(w_row);
        for (int i = lane; i < K; i += 32) {
            float w = __uint_as_float(uint32_t(w16[i]) << 16);
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = fmaf(w, X[size_t(m) * x_stride + i], acc[m]);
        }
    } else if (ty == 1) { // Fast F16
        const half *wh = reinterpret_cast<const half *>(w_row);
        for (int i = lane; i < K; i += 32) {
            float w = __half2float(wh[i]);
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = fmaf(w, X[size_t(m) * x_stride + i], acc[m]);
        }
    } else if (ty == 0) { // Fast F32
        const float *wf = reinterpret_cast<const float *>(w_row);
        for (int i = lane; i < K; i += 32) {
            float w = wf[i];
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = fmaf(w, X[size_t(m) * x_stride + i], acc[m]);
        }
    } else {
        for (int i = lane; i < K; i += 32) {
            int blk = i / be;
            int off = i - blk * be;
            float w = dev_coeff(ty, w_row + size_t(blk) * size_t(bb), off, be);
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = fmaf(w, X[size_t(m) * x_stride + i], acc[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float s = d_warp_sum(acc[m]);
        if (lane == 0) {
            float &dst = Y[size_t(m) * y_stride + r];
            dst = accum ? (dst + alpha * s) : (alpha * s);
        }
    }
}

static inline bool has_fast_dp4a(int ty) {
    return ty == 8 || ty == 2 || ty == 12 || ty == 13 || ty == 14 ||
           ty == 16 || ty == 17 || ty == 18 || ty == 20 || ty == 21 ||
           ty == 22 || ty == 23 || ty == 29 || ty == 39 || ty == 40 || ty == 42;
}

// Multi-warp branchless Q8_0 GEMV for wide-K medium-row matrices (e.g. Q8 HC down: rows=256..320, K=8192..10240).
// Grid = (rows), Block = NWARP * 32 -> 256..320 blocks saturating all SMs (vs only 64..80 blocks with 1 warp/row)!
template <int M, int NWARP>
__global__ void k_gemv_q8_mw(
    const uint8_t *W, size_t row_stride, const QAct32 *acts, int act_stride,
    float *Y, int y_stride, int rows, int K, bool accum, float alpha) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const uint8_t *w_row = W + size_t(r) * row_stride;
    const int nb32 = K >> 5;
    float acc[M] = {};
    for (int j = tid; j < nb32; j += NWARP * 32) {
        const uint8_t *p = w_row + size_t(j) * 34u;
        const float d = d_half_at(p);
        const uintptr_t a = reinterpret_cast<uintptr_t>(p + 2);
        const unsigned u = unsigned(a & 2u);
        const unsigned sh = u << 3;
        const unsigned *ptr = reinterpret_cast<const unsigned *>(a & ~uintptr_t(3));
        unsigned prev = __ldg(ptr);
        int v[M] = {};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned cur = (i < 7 || u) ? __ldg(ptr + i + 1) : 0u;
            int qw = int(__funnelshift_r(prev, cur, sh));
            prev = cur;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                v[m] = __dp4a(qw, acts[size_t(m) * act_stride + j].q[i], v[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += d * acts[size_t(m) * act_stride + j].scale * float(v[m]);
        }
    }
    __shared__ float smem[M][NWARP];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float ws = d_warp_sum(acc[m]);
        if (lane == 0) smem[m][wid] = ws;
    }
    __syncthreads();
    if (wid == 0 && lane < M) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < NWARP; ++w) s += smem[lane][w];
        float &dst = Y[size_t(lane) * y_stride + r];
        dst = accum ? (dst + alpha * s) : (alpha * s);
    }
}

template <int TY, int M, int WARPS_PER_BLK>
__global__ void k_gemv_dp4a_2row(
    const uint8_t *W, size_t row_stride, const QAct32 *acts, int act_stride,
    float *Y, int y_stride, int rows, int K, bool accum, float alpha) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * WARPS_PER_BLK + warp) * 2;
    if (r0 >= rows) return;
    const int r1 = r0 + 1;
    const bool has1 = (r1 < rows);
    const uint8_t *w0 = W + size_t(r0) * row_stride;
    const uint8_t *w1 = has1 ? (w0 + row_stride) : w0;
    const QAct32 *ap[M];
#pragma unroll
    for (int m = 0; m < M; ++m) ap[m] = acts + size_t(m) * act_stride;
    float acc0[M] = {}, acc1[M] = {};
    warp_gemv_dual_row_dp4a<TY, M>(w0, w1, K, ap, acc0, acc1, lane);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float s0 = d_warp_sum(acc0[m]);
        float s1 = d_warp_sum(acc1[m]);
        if (lane == 0) {
            float &dst0 = Y[size_t(m) * y_stride + r0];
            dst0 = accum ? (dst0 + alpha * s0) : (alpha * s0);
            if (has1) {
                float &dst1 = Y[size_t(m) * y_stride + r1];
                dst1 = accum ? (dst1 + alpha * s1) : (alpha * s1);
            }
        }
    }
}

template <int TY, int M>
static inline void dispatch_dp4a_1(
    const uint8_t *w, size_t row_stride, const QAct32 *acts_dev, int act_stride,
    float *Y_dev, int y_stride, int rows, int K, bool accum, float alpha, cudaStream_t stream) {
    if constexpr (TY == 8) {
        if (rows <= 384 && K >= 4096) {
            k_gemv_q8_mw<M, 4><<<rows, 128, 0, stream>>>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha);
            return;
        }
        if constexpr (M >= 4) {
            if (rows >= 512) {
                k_gemv_q8_2row<M, 4><<<(rows + 7) / 8, 128, 0, stream>>>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha);
                return;
            }
        }
    } else if constexpr ((TY == 12 || TY == 13 || TY == 16 || TY == 22 || TY == 23 || TY == 29) && M >= 4) {
        if (rows >= 512) {
            k_gemv_dp4a_2row<TY, M, 4><<<(rows + 7) / 8, 128, 0, stream>>>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha);
            return;
        }
    }
    if (rows <= 128) {
        k_gemv_dp4a<TY, M, 1><<<rows, 32, 0, stream>>>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha);
    } else {
        k_gemv_dp4a<TY, M, 4><<<(rows + 3) / 4, 128, 0, stream>>>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha);
    }
}

template <int M>
static inline void launch_gemv_m(
    int ty, const void *W_dev, int rows, int K,
    const float *X_dev, int x_stride, const QAct32 *acts_dev, int act_stride,
    float *Y_dev, int y_stride, bool accum, float alpha, cudaStream_t stream) {
    const int be = block_elems(ty);
    const int bb = block_bytes(ty);
    const size_t row_stride = size_t(K / be) * size_t(bb);
    const uint8_t *w = static_cast<const uint8_t *>(W_dev);

    if (acts_dev && has_fast_dp4a(ty)) {
        switch (ty) {
        case 8:  dispatch_dp4a_1<8,  M>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha, stream); return;
        case 2:  dispatch_dp4a_1<2,  M>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha, stream); return;
        case 12: dispatch_dp4a_1<12, M>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha, stream); return;
        case 13: dispatch_dp4a_1<13, M>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha, stream); return;
        case 14: dispatch_dp4a_1<14, M>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha, stream); return;
        case 16: dispatch_dp4a_1<16, M>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha, stream); return;
        case 17: dispatch_dp4a_1<17, M>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha, stream); return;
        case 18: dispatch_dp4a_1<18, M>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha, stream); return;
        case 20: dispatch_dp4a_1<20, M>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha, stream); return;
        case 21: dispatch_dp4a_1<21, M>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha, stream); return;
        case 22: dispatch_dp4a_1<22, M>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha, stream); return;
        case 23: dispatch_dp4a_1<23, M>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha, stream); return;
        case 29: dispatch_dp4a_1<29, M>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha, stream); return;
        case 39: dispatch_dp4a_1<39, M>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha, stream); return;
        case 40: dispatch_dp4a_1<40, M>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha, stream); return;
        case 42: dispatch_dp4a_1<42, M>(w, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K, accum, alpha, stream); return;
        default: break;
        }
    }
    if (ty == 30 && (K & 7) == 0 && (x_stride & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(w) & 15u) == 0u && (row_stride & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(X_dev) & 15u) == 0u) {
        if (rows <= 64 && K >= 1024) {
            k_gemv_bf16_wide<M><<<rows, 256, 0, stream>>>(w, row_stride, X_dev, x_stride, Y_dev, y_stride, rows, K, accum, alpha);
        } else if (rows <= 256 && K >= 4096) {
            k_gemv_bf16_mw<M, 4><<<rows, 128, 0, stream>>>(w, row_stride, X_dev, x_stride, Y_dev, y_stride, rows, K, accum, alpha);
        } else if (rows <= 384 && K >= 4096) {
            k_gemv_bf16_mw<M, 8><<<rows, 256, 0, stream>>>(w, row_stride, X_dev, x_stride, Y_dev, y_stride, rows, K, accum, alpha);
        } else if (K <= 384 && rows >= 512 && (K & 63) == 0) {
            k_gemv_bf16_sub8<M><<<(rows + 15) / 16, 128, 0, stream>>>(w, row_stride, X_dev, x_stride, Y_dev, y_stride, rows, K, accum, alpha);
        } else if (rows <= 384) {
            k_gemv_bf16_vec8<M, 1><<<rows, 32, 0, stream>>>(w, row_stride, X_dev, x_stride, Y_dev, y_stride, rows, K, accum, alpha);
        } else {
            k_gemv_bf16_vec8<M, 4><<<(rows + 3) / 4, 128, 0, stream>>>(w, row_stride, X_dev, x_stride, Y_dev, y_stride, rows, K, accum, alpha);
        }
        return;
    }
    const int grid = (rows + 3) / 4;
    k_gemv_generic<M><<<grid, 128, 0, stream>>>(ty, w, row_stride, X_dev, x_stride, Y_dev, y_stride, rows, K, accum, alpha, be, bb);
}

template <int M>
static inline bool launch_subset_gemv_m(
    int ty, const void *W_dev, const int *row_ids, int n_sub, int K,
    const QAct32 *acts_dev, int act_stride, float *out_logits, int logit_stride, cudaStream_t stream) {
    if (!acts_dev || !has_fast_dp4a(ty)) return false;
    const int be = block_elems(ty);
    const int bb = block_bytes(ty);
    const size_t row_stride = size_t(K / be) * size_t(bb);
    const int grid = (n_sub + 3) / 4;
    const uint8_t *w = static_cast<const uint8_t *>(W_dev);
    switch (ty) {
    case 8:  k_subset_gemv_dp4a<8,  M><<<grid, 128, 0, stream>>>(w, row_stride, row_ids, n_sub, acts_dev, act_stride, K, out_logits, logit_stride); return true;
    case 2:  k_subset_gemv_dp4a<2,  M><<<grid, 128, 0, stream>>>(w, row_stride, row_ids, n_sub, acts_dev, act_stride, K, out_logits, logit_stride); return true;
    case 12: k_subset_gemv_dp4a<12, M><<<grid, 128, 0, stream>>>(w, row_stride, row_ids, n_sub, acts_dev, act_stride, K, out_logits, logit_stride); return true;
    case 13: k_subset_gemv_dp4a<13, M><<<grid, 128, 0, stream>>>(w, row_stride, row_ids, n_sub, acts_dev, act_stride, K, out_logits, logit_stride); return true;
    case 14: k_subset_gemv_dp4a<14, M><<<grid, 128, 0, stream>>>(w, row_stride, row_ids, n_sub, acts_dev, act_stride, K, out_logits, logit_stride); return true;
    case 16: k_subset_gemv_dp4a<16, M><<<grid, 128, 0, stream>>>(w, row_stride, row_ids, n_sub, acts_dev, act_stride, K, out_logits, logit_stride); return true;
    case 17: k_subset_gemv_dp4a<17, M><<<grid, 128, 0, stream>>>(w, row_stride, row_ids, n_sub, acts_dev, act_stride, K, out_logits, logit_stride); return true;
    case 18: k_subset_gemv_dp4a<18, M><<<grid, 128, 0, stream>>>(w, row_stride, row_ids, n_sub, acts_dev, act_stride, K, out_logits, logit_stride); return true;
    case 20: k_subset_gemv_dp4a<20, M><<<grid, 128, 0, stream>>>(w, row_stride, row_ids, n_sub, acts_dev, act_stride, K, out_logits, logit_stride); return true;
    case 21: k_subset_gemv_dp4a<21, M><<<grid, 128, 0, stream>>>(w, row_stride, row_ids, n_sub, acts_dev, act_stride, K, out_logits, logit_stride); return true;
    case 22: k_subset_gemv_dp4a<22, M><<<grid, 128, 0, stream>>>(w, row_stride, row_ids, n_sub, acts_dev, act_stride, K, out_logits, logit_stride); return true;
    case 23: k_subset_gemv_dp4a<23, M><<<grid, 128, 0, stream>>>(w, row_stride, row_ids, n_sub, acts_dev, act_stride, K, out_logits, logit_stride); return true;
    case 29: k_subset_gemv_dp4a<29, M><<<grid, 128, 0, stream>>>(w, row_stride, row_ids, n_sub, acts_dev, act_stride, K, out_logits, logit_stride); return true;
    case 39: k_subset_gemv_dp4a<39, M><<<grid, 128, 0, stream>>>(w, row_stride, row_ids, n_sub, acts_dev, act_stride, K, out_logits, logit_stride); return true;
    case 40: k_subset_gemv_dp4a<40, M><<<grid, 128, 0, stream>>>(w, row_stride, row_ids, n_sub, acts_dev, act_stride, K, out_logits, logit_stride); return true;
    case 42: k_subset_gemv_dp4a<42, M><<<grid, 128, 0, stream>>>(w, row_stride, row_ids, n_sub, acts_dev, act_stride, K, out_logits, logit_stride); return true;
    default: return false;
    }
}

static inline bool launch_subset_gemv(
    int ty, const void *W_dev, const int *row_ids, int n_sub, int K, int M,
    const QAct32 *acts_dev, int act_stride, float *out_logits, int logit_stride, cudaStream_t stream) {
    if (!acts_dev || !has_fast_dp4a(ty)) return false;
    int off = 0;
    while (off < M) {
        int rem = M - off;
        const QAct32 *ap = acts_dev + size_t(off) * act_stride;
        float *yp = out_logits + size_t(off) * logit_stride;
        if (rem >= 7)      { launch_subset_gemv_m<7>(ty, W_dev, row_ids, n_sub, K, ap, act_stride, yp, logit_stride, stream); off += 7; }
        else if (rem >= 4) { launch_subset_gemv_m<4>(ty, W_dev, row_ids, n_sub, K, ap, act_stride, yp, logit_stride, stream); off += 4; }
        else if (rem >= 2) { launch_subset_gemv_m<2>(ty, W_dev, row_ids, n_sub, K, ap, act_stride, yp, logit_stride, stream); off += 2; }
        else               { launch_subset_gemv_m<1>(ty, W_dev, row_ids, n_sub, K, ap, act_stride, yp, logit_stride, stream); off += 1; }
    }
    return true;
}

template <int M>
static inline bool launch_gemv_dual_swiglu_m(
    int ty, const void *Wg_dev, const void *Wu_dev, int rows, int K,
    const QAct32 *acts_dev, int act_stride, float *Y_dev, int y_stride, cudaStream_t stream) {
    if (!acts_dev || !has_fast_dp4a(ty)) return false;
    const int be = block_elems(ty);
    const int bb = block_bytes(ty);
    const size_t row_stride = size_t(K / be) * size_t(bb);
    const int grid = (rows + 3) / 4;
    const uint8_t *wg = static_cast<const uint8_t *>(Wg_dev);
    const uint8_t *wu = static_cast<const uint8_t *>(Wu_dev);
    switch (ty) {
    case 8:  k_gemv_dual_swiglu_dp4a<8,  M><<<grid, 128, 0, stream>>>(wg, wu, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K); return true;
    case 2:  k_gemv_dual_swiglu_dp4a<2,  M><<<grid, 128, 0, stream>>>(wg, wu, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K); return true;
    case 12: k_gemv_dual_swiglu_dp4a<12, M><<<grid, 128, 0, stream>>>(wg, wu, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K); return true;
    case 13: k_gemv_dual_swiglu_dp4a<13, M><<<grid, 128, 0, stream>>>(wg, wu, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K); return true;
    case 14: k_gemv_dual_swiglu_dp4a<14, M><<<grid, 128, 0, stream>>>(wg, wu, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K); return true;
    case 16: k_gemv_dual_swiglu_dp4a<16, M><<<grid, 128, 0, stream>>>(wg, wu, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K); return true;
    case 17: k_gemv_dual_swiglu_dp4a<17, M><<<grid, 128, 0, stream>>>(wg, wu, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K); return true;
    case 18: k_gemv_dual_swiglu_dp4a<18, M><<<grid, 128, 0, stream>>>(wg, wu, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K); return true;
    case 20: k_gemv_dual_swiglu_dp4a<20, M><<<grid, 128, 0, stream>>>(wg, wu, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K); return true;
    case 21: k_gemv_dual_swiglu_dp4a<21, M><<<grid, 128, 0, stream>>>(wg, wu, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K); return true;
    case 22: k_gemv_dual_swiglu_dp4a<22, M><<<grid, 128, 0, stream>>>(wg, wu, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K); return true;
    case 23: k_gemv_dual_swiglu_dp4a<23, M><<<grid, 128, 0, stream>>>(wg, wu, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K); return true;
    case 29: k_gemv_dual_swiglu_dp4a<29, M><<<grid, 128, 0, stream>>>(wg, wu, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K); return true;
    case 39: k_gemv_dual_swiglu_dp4a<39, M><<<grid, 128, 0, stream>>>(wg, wu, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K); return true;
    case 40: k_gemv_dual_swiglu_dp4a<40, M><<<grid, 128, 0, stream>>>(wg, wu, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K); return true;
    case 42: k_gemv_dual_swiglu_dp4a<42, M><<<grid, 128, 0, stream>>>(wg, wu, row_stride, acts_dev, act_stride, Y_dev, y_stride, rows, K); return true;
    default: return false;
    }
}

static inline bool launch_gemv_dual_swiglu(
    int ty, const void *Wg_dev, const void *Wu_dev, int rows, int K, int M,
    const QAct32 *acts_dev, int act_stride, float *Y_dev, int y_stride, cudaStream_t stream) {
    if (!acts_dev || !has_fast_dp4a(ty)) return false;
    int off = 0;
    while (off < M) {
        int rem = M - off;
        const QAct32 *ap = acts_dev + size_t(off) * act_stride;
        float *yp = Y_dev + size_t(off) * y_stride;
        if (rem >= 8)      { launch_gemv_dual_swiglu_m<8>(ty, Wg_dev, Wu_dev, rows, K, ap, act_stride, yp, y_stride, stream); off += 8; }
        else if (rem >= 4) { launch_gemv_dual_swiglu_m<4>(ty, Wg_dev, Wu_dev, rows, K, ap, act_stride, yp, y_stride, stream); off += 4; }
        else if (rem >= 2) { launch_gemv_dual_swiglu_m<2>(ty, Wg_dev, Wu_dev, rows, K, ap, act_stride, yp, y_stride, stream); off += 2; }
        else               { launch_gemv_dual_swiglu_m<1>(ty, Wg_dev, Wu_dev, rows, K, ap, act_stride, yp, y_stride, stream); off += 1; }
    }
    return true;
}

static inline void launch_gemv(
    int ty, const void *W_dev, int rows, int K, int M,
    const float *X_dev, int x_stride, const QAct32 *acts_dev, int act_stride,
    float *Y_dev, int y_stride, bool accum, float alpha, cudaStream_t stream) {
    int off = 0;
    while (off < M) {
        int rem = M - off;
        const float *xp = X_dev + size_t(off) * x_stride;
        const QAct32 *ap = acts_dev ? (acts_dev + size_t(off) * act_stride) : nullptr;
        float *yp = Y_dev + size_t(off) * y_stride;
        if (rem >= 8) {
            launch_gemv_m<8>(ty, W_dev, rows, K, xp, x_stride, ap, act_stride, yp, y_stride, accum, alpha, stream);
            off += 8;
        } else if (rem >= 4) {
            launch_gemv_m<4>(ty, W_dev, rows, K, xp, x_stride, ap, act_stride, yp, y_stride, accum, alpha, stream);
            off += 4;
        } else if (rem >= 2) {
            launch_gemv_m<2>(ty, W_dev, rows, K, xp, x_stride, ap, act_stride, yp, y_stride, accum, alpha, stream);
            off += 2;
        } else {
            launch_gemv_m<1>(ty, W_dev, rows, K, xp, x_stride, ap, act_stride, yp, y_stride, accum, alpha, stream);
            off += 1;
        }
    }
}

} // namespace quant
} // namespace wizza
