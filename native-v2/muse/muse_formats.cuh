// Wizza Muse: GGUF storage views and scalar reference decoders for all 30 quant types.
// Format codebook constants live in gguf_numbers.cuh (data-only, separate from compute).
#pragma once
#include "gguf_numbers.cuh"

struct block_q8_0 { half d; int8_t qs[32]; };
struct block_q4_0 { half d; uint8_t qs[16]; };
struct block_mxfp4 { uint8_t e, qs[16]; };
struct block_q6_K { uint8_t ql[128], qh[64]; int8_t scales[16]; half d; };
struct block_q5_K { struct { half d, dmin; } data; uint8_t scales[12], qh[32], qs[128]; };
struct block_iq2_xxs { half d; uint16_t qs[32]; };
struct block_iq2_xs { half d; uint16_t qs[32]; uint8_t scales[8]; };
struct block_iq2_s { half d; uint8_t qs[64], qh[8], scales[8]; };
struct block_iq3_s { half d; uint8_t qs[64], qh[8], signs[32], scales[4]; };

static_assert(sizeof(block_q8_0) == 34 && sizeof(block_q4_0) == 18 && sizeof(block_mxfp4) == 17);
static_assert(sizeof(block_q6_K) == 210 && sizeof(block_q5_K) == 176);
static_assert(sizeof(block_iq2_xxs) == 66 && sizeof(block_iq2_xs) == 74 &&
              sizeof(block_iq2_s) == 82 && sizeof(block_iq3_s) == 110);

__device__ __forceinline__ float fp16_to_fp32(half v) { return float(v); }
__device__ __forceinline__ float fp16_to_fp32(uint16_t bits) { return float(__ushort_as_half(bits)); }
__device__ __forceinline__ float e8m0_to_fp32_half(unsigned e) {
    return __uint_as_float(e > 1 ? (e - 1) << 23 : 1u << (21 + e));
}
__device__ __forceinline__ unsigned sign_byte(unsigned s) { return s | ((__popc(s) & 1) << 7); }
__device__ __forceinline__ uint64_t sign_lanes(unsigned s) {
    unsigned b = sign_byte(s);
    auto spread = [](unsigned nibble) { return ~__vcmpeq4(0, (nibble * 0x01010101u) & 0x08040201u); };
    return uint64_t(spread(b)) | (uint64_t(spread(b >> 4)) << 32);
}
__device__ __forceinline__ void get_scale_min_k4(int g, const uint8_t *s, uint8_t *a, uint8_t *b) {
    const int lane = g & 3;
    const unsigned low = s[lane], high = s[4 + lane], both = s[8 + lane];
    *a = g < 4 ? low & 63 : (both & 15) | ((low >> 6) << 4);
    *b = g < 4 ? high & 63 : (both >> 4) | ((high >> 6) << 4);
}
__device__ __forceinline__ void get_scale_min_k4_reg(int g, uint32_t s0, uint32_t s1, uint32_t s2,
                                                     uint8_t &a, uint8_t &b) {
    int shift = 8 * (g & 3);
    unsigned low = (s0 >> shift) & 255u;
    unsigned high = (s1 >> shift) & 255u;
    unsigned both = (s2 >> shift) & 255u;
    a = uint8_t(g < 4 ? (low & 63u) : ((both & 15u) | ((low >> 6) << 4)));
    b = uint8_t(g < 4 ? (high & 63u) : ((both >> 4) | ((high >> 6) << 4)));
}
__device__ __forceinline__ unsigned rd16(const byte_t *p) { return p[0] + (unsigned(p[1]) << 8); }
__device__ __forceinline__ unsigned rd32(const byte_t *p) { return rd16(p) | (rd16(p + 2) << 16); }
__device__ __forceinline__ float rd_half(const byte_t *p) { return fp16_to_fp32(uint16_t(rd16(p))); }
__device__ __forceinline__ int nibble(unsigned v, int which) { return (v >> (4 * (which & 1))) & 15; }
__device__ __forceinline__ float fast_fp8(unsigned v) {
    int e = (v >> 3) & 15;
    unsigned m = v & 7;
    if (e) {
        unsigned bits = ((v & 128u) << 24) | (unsigned(e + 120) << 23) | (m << 20);
        return __uint_as_float(bits);
    }
    float mag = float(m) * 0.001953125f;
    return (v & 128u) ? -mag : mag;
}

static __device__ const signed char muse_nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Precomputed 128-entry parity-bit sign-mask lookup table (1 KB in L1/Tex read-only cache;
// NEVER __constant__ because 32 divergent lanes serialize on the constant-cache broadcast port!).
static __device__ const uint2 ksigns_mask[128] = {
    {0x00000000u,0x00000000u},{0x000000ffu,0xff000000u},{0x0000ff00u,0xff000000u},{0x0000ffffu,0x00000000u},
    {0x00ff0000u,0xff000000u},{0x00ff00ffu,0x00000000u},{0x00ffff00u,0x00000000u},{0x00ffffffu,0xff000000u},
    {0xff000000u,0xff000000u},{0xff0000ffu,0x00000000u},{0xff00ff00u,0x00000000u},{0xff00ffffu,0xff000000u},
    {0xffff0000u,0x00000000u},{0xffff00ffu,0xff000000u},{0xffffff00u,0xff000000u},{0xffffffffu,0x00000000u},
    {0x00000000u,0xff0000ffu},{0x000000ffu,0x000000ffu},{0x0000ff00u,0x000000ffu},{0x0000ffffu,0xff0000ffu},
    {0x00ff0000u,0x000000ffu},{0x00ff00ffu,0xff0000ffu},{0x00ffff00u,0xff0000ffu},{0x00ffffffu,0x000000ffu},
    {0xff000000u,0x000000ffu},{0xff0000ffu,0xff0000ffu},{0xff00ff00u,0xff0000ffu},{0xff00ffffu,0x000000ffu},
    {0xffff0000u,0xff0000ffu},{0xffff00ffu,0x000000ffu},{0xffffff00u,0x000000ffu},{0xffffffffu,0xff0000ffu},
    {0x00000000u,0xff00ff00u},{0x000000ffu,0x0000ff00u},{0x0000ff00u,0x0000ff00u},{0x0000ffffu,0xff00ff00u},
    {0x00ff0000u,0x0000ff00u},{0x00ff00ffu,0xff00ff00u},{0x00ffff00u,0xff00ff00u},{0x00ffffffu,0x0000ff00u},
    {0xff000000u,0x0000ff00u},{0xff0000ffu,0xff00ff00u},{0xff00ff00u,0xff00ff00u},{0xff00ffffu,0x0000ff00u},
    {0xffff0000u,0xff00ff00u},{0xffff00ffu,0x0000ff00u},{0xffffff00u,0x0000ff00u},{0xffffffffu,0xff00ff00u},
    {0x00000000u,0x0000ffffu},{0x000000ffu,0xff00ffffu},{0x0000ff00u,0xff00ffffu},{0x0000ffffu,0x0000ffffu},
    {0x00ff0000u,0xff00ffffu},{0x00ff00ffu,0x0000ffffu},{0x00ffff00u,0x0000ffffu},{0x00ffffffu,0xff00ffffu},
    {0xff000000u,0xff00ffffu},{0xff0000ffu,0x0000ffffu},{0xff00ff00u,0x0000ffffu},{0xff00ffffu,0xff00ffffu},
    {0xffff0000u,0x0000ffffu},{0xffff00ffu,0xff00ffffu},{0xffffff00u,0xff00ffffu},{0xffffffffu,0x0000ffffu},
    {0x00000000u,0xffff0000u},{0x000000ffu,0x00ff0000u},{0x0000ff00u,0x00ff0000u},{0x0000ffffu,0xffff0000u},
    {0x00ff0000u,0x00ff0000u},{0x00ff00ffu,0xffff0000u},{0x00ffff00u,0xffff0000u},{0x00ffffffu,0x00ff0000u},
    {0xff000000u,0x00ff0000u},{0xff0000ffu,0xffff0000u},{0xff00ff00u,0xffff0000u},{0xff00ffffu,0x00ff0000u},
    {0xffff0000u,0xffff0000u},{0xffff00ffu,0x00ff0000u},{0xffffff00u,0x00ff0000u},{0xffffffffu,0xffff0000u},
    {0x00000000u,0x00ff00ffu},{0x000000ffu,0xffff00ffu},{0x0000ff00u,0xffff00ffu},{0x0000ffffu,0x00ff00ffu},
    {0x00ff0000u,0xffff00ffu},{0x00ff00ffu,0x00ff00ffu},{0x00ffff00u,0x00ff00ffu},{0x00ffffffu,0xffff00ffu},
    {0xff000000u,0xffff00ffu},{0xff0000ffu,0x00ff00ffu},{0xff00ff00u,0x00ff00ffu},{0xff00ffffu,0xffff00ffu},
    {0xffff0000u,0x00ff00ffu},{0xffff00ffu,0xffff00ffu},{0xffffff00u,0xffff00ffu},{0xffffffffu,0x00ff00ffu},
    {0x00000000u,0x00ffff00u},{0x000000ffu,0xffffff00u},{0x0000ff00u,0xffffff00u},{0x0000ffffu,0x00ffff00u},
    {0x00ff0000u,0xffffff00u},{0x00ff00ffu,0x00ffff00u},{0x00ffff00u,0x00ffff00u},{0x00ffffffu,0xffffff00u},
    {0xff000000u,0xffffff00u},{0xff0000ffu,0x00ffff00u},{0xff00ff00u,0x00ffff00u},{0xff00ffffu,0xffffff00u},
    {0xffff0000u,0x00ffff00u},{0xffff00ffu,0xffffff00u},{0xffffff00u,0xffffff00u},{0xffffffffu,0x00ffff00u},
    {0x00000000u,0xffffffffu},{0x000000ffu,0x00ffffffu},{0x0000ff00u,0x00ffffffu},{0x0000ffffu,0xffffffffu},
    {0x00ff0000u,0x00ffffffu},{0x00ff00ffu,0xffffffffu},{0x00ffff00u,0xffffffffu},{0x00ffffffu,0x00ffffffu},
    {0xff000000u,0x00ffffffu},{0xff0000ffu,0xffffffffu},{0xff00ff00u,0xffffffffu},{0xff00ffffu,0x00ffffffu},
    {0xffff0000u,0xffffffffu},{0xffff00ffu,0x00ffffffu},{0xffffff00u,0x00ffffffu},{0xffffffffu,0xffffffffu}
};

__host__ __device__ inline int block_width_of(int ty) {
    switch (ty) {
    case 0: case 1: case 30: case 43: return 1;
    case 2: case 3: case 6: case 7: case 8: case 20: case 39: return 32;
    case 40: case 42: return 64;
    case 41: case 143: return 128;
    default: return 256;
    }
}

__host__ __device__ inline int block_bytes_of(int ty) {
    switch (ty) {
    case 0: return 4;
    case 1: case 30: return 2;
    case 43: return 1;
    case 2: case 20: case 41: case 42: return 18;
    case 3: return 20;
    case 6: return 22;
    case 7: return 24;
    case 8: return 34;
    case 10: return 84;
    case 11: case 21: return 110;
    case 12: return 144;
    case 13: return 176;
    case 14: return 210;
    case 16: case 35: return 66;
    case 17: return 74;
    case 18: return 98;
    case 19: return 50;
    case 22: return 82;
    case 23: return 136;
    case 29: return 56;
    case 34: return 54;
    case 39: return 17;
    case 40: return 36;
    case 143: return 28;
    default: return 0;
    }
}

// Scalar reference coefficient decoder covering all 30 GGUF types (used for embeddings,
// selector rows, and exact probe/test verification).
__device__ float coefficient(int ty, const byte_t *p, int i, int bw) {
    const int g = i / 32, lane = i % 32, u = i / 16, k = i & 15;
    switch (ty) {
    case 0: return __uint_as_float(rd32(p));
    case 1: return rd_half(p);
    case 30: return __uint_as_float(rd16(p) << 16);
    case 43: return fast_fp8(*p);
    case 8: return rd_half(p) * int(int8_t(p[i + 2]));
    case 2: case 3: case 6: case 7: {
        int header = (ty & 1) ? 4 : 2;
        int v = nibble(p[header + (ty >= 6 ? 4 : 0) + k], u);
        if (ty >= 6) v += ((rd32(p + header) >> i) & 1) * 16;
        if (ty & 1) return rd_half(p) * v + rd_half(p + 2);
        return rd_half(p) * (v - (ty >= 6 ? 16 : 8));
    }
    case 10: case 11: {
        int index = (g / 4) * 32 + lane;
        int raw = (p[(ty == 10 ? 16 : 32) + index] >> (2 * (g & 3))) & 3;
        if (ty == 10) return rd_half(p + 80) * int(p[u] & 15) * raw - rd_half(p + 82) * int(p[u] >> 4);
        int scale = nibble(p[96 + (u & 7)], u >> 3) + 16 * ((p[104 + (u & 3)] >> (2 * (u >> 2))) & 3);
        int q = raw - ((p[lane] & (1 << g)) ? 0 : 4);
        return rd_half(p + 108) * (scale - 32) * q;
    }
    case 12: case 13: {
        uint8_t a, b;
        get_scale_min_k4(g, p + 4, &a, &b);
        int v = nibble(p[(ty == 13 ? 48 : 16) + 32 * (g / 2) + lane], g);
        if (ty == 13) v += 16 * ((p[16 + lane] >> g) & 1);
        return rd_half(p) * a * v - rd_half(p + 2) * b;
    }
    case 14: {
        int lo = nibble(p[64 * (g / 4) + 32 * (g & 1) + lane], g / 2);
        int hi = (p[128 + 32 * (g / 4) + lane] >> (2 * (g & 3))) & 3;
        return rd_half(p + 208) * int(int8_t(p[192 + u])) * (lo + 16 * hi - 32);
    }
    case 16: case 17: case 22: {
        const int oct = i / 8, sub = lane / 8;
        unsigned scale, sign;
        uint64_t grid;
        if (ty == 16) {
            const byte_t *r = p + 2 + 8 * g;
            unsigned meta = rd32(r + 4);
            grid = iq2xxs_grid[r[sub]];
            scale = meta >> 28;
            sign = sign_byte((meta >> (7 * sub)) & 127);
        } else if (ty == 17) {
            unsigned word = rd16(p + 2 + 2 * oct);
            grid = iq2xs_grid[word & 511];
            scale = nibble(p[66 + g], sub / 2);
            sign = sign_byte(word >> 9);
        } else {
            int code = p[2 + oct] + 256 * ((p[66 + g] >> (2 * sub)) & 3);
            grid = iq2s_grid[code];
            sign = p[34 + oct];
            scale = nibble(p[74 + g], sub / 2);
        }
        int value = (grid >> (8 * (i & 7))) & 255;
        return rd_half(p) * (.5f + scale) * .25f * ((sign >> (i & 7)) & 1 ? -value : value);
    }
    case 18: case 21: {
        unsigned word, sign;
        float scale;
        if (ty == 18) {
            unsigned m = rd32(p + 66 + 4 * g);
            word = iq3xxs_grid[p[2 + i / 4]];
            sign = sign_byte((m >> (7 * (lane / 8))) & 127);
            scale = (.5f + (m >> 28)) * .5f;
        } else {
            word = iq3s_grid[p[2 + i / 4] + 256 * ((p[66 + g] >> (lane / 4)) & 1)];
            sign = p[74 + i / 8];
            scale = 1 + 2 * nibble(p[106 + g / 2], g);
        }
        int value = (word >> (8 * (i & 3))) & 255;
        return rd_half(p) * scale * ((sign >> (i & 7)) & 1 ? -value : value);
    }
    case 19: case 29: {
        unsigned code, polarity;
        float scale;
        if (ty == 19) {
            unsigned m = rd16(p + 34 + 2 * g);
            scale = rd_half(p) * (1 + 2 * ((m >> 12) & 7));
            code = p[2 + i / 8] + 256 * ((m >> (3 * (lane / 8))) & 7);
            polarity = m >> 15;
        } else {
            unsigned bits = 0;
            for (int h = 0; h < 4; h++) bits |= (p[49 + h * 2] >> 4) << (4 * h);
            int m = nibble(p[32 + u], i / 8);
            code = p[i / 8] + 256 * (m & 7);
            polarity = m >> 3;
            int sub = (rd16(p + 48 + 2 * (u / 4)) >> (3 * (u % 4))) & 7;
            scale = fp16_to_fp32(uint16_t(bits)) * (1 + sub * 2);
        }
        int coeff = int8_t(iq1s_grid[code] >> (8 * (i & 7)));
        return scale * (coeff + (polarity ? -.125f : .125f));
    }
    case 20: case 23: {
        int scale = 1;
        if (ty == 23) scale = nibble(p[4 + g / 2], g) + 16 * ((rd16(p + 2) >> (2 * g)) & 3) - 32;
        int value = nibble(p[(ty == 23 ? 8 : 2) + g * 16 + k], u);
        return rd_half(p) * scale * muse_nl[value];
    }
    case 34: case 143: {
        const int tail = bw / 64, len = bw == 256 ? 48 : 24;
        int pos = i, offset = 0;
        for (int span = bw / 8; span > tail; span /= 2) {
            if (pos < 5 * span) {
                int v = p[offset + pos % span];
                for (int j = 0; j < pos / span; j++) v = uint8_t(v * 3);
                return rd_half(p + len + tail) * (int((v * 3) >> 8) - 1);
            }
            offset += span; pos -= 5 * span;
            if (offset == len) break;
        }
        int v = p[len + pos % tail];
        for (int j = 0; j < pos / tail; j++) v = uint8_t(v * 3);
        return rd_half(p + len + tail) * (int((3 * v) >> 8) - 1);
    }
    case 35: return rd_half(p + 64) * (int((p[32 * (g / 4) + lane] >> (2 * (g & 3))) & 3) - 1);
    case 39: case 40: {
        int block = ty == 39 ? 32 : 16;
        int code = nibble(p[(ty == 39 ? 1 : 4) + (i / block) * (block / 2) + i % (block / 2)], (i * 2) / block);
        int mag = (0xc8643210u >> (4 * (code & 7))) & 15;
        float scale = ty == 39 ? e8m0_to_fp32_half(*p) : ((p[i / block] == 127) ? 0.f : fast_fp8(p[i / block]) * .5f);
        return scale * ((code & 8) ? -mag : mag);
    }
    case 41: return rd_half(p) * (((p[2 + i / 8] >> (i & 7)) & 1) ? 1.f : -1.f);
    case 42: return rd_half(p) * (float((p[2 + i / 4] >> (2 * (i % 4))) & 3) - 1.f);
    default: asm("trap;"); return 0.f;
    }
}

__device__ inline void decode_block(int ty, const byte_t *src, float *out, int n) {
    for (int i = 0; i < n; i++) out[i] = coefficient(ty, src, i, n);
}
