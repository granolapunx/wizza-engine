// Wizza Nano: Universal all-30-quant DP4A + FP32 kernels, multi-row weight reuse,
// and exact expert coalescing across batched verification/prefill rows.
// Compatible with all NVIDIA RTX / Datacenter / DGX GPUs (SM 75 through SM 121+).
#pragma once

struct alignas(4) Act {
    float scale;
    short qsum16[2];
    int q[8];
};

// Expand four low bits to four sign bytes. PRMT replicates the selected
// byte's high bit. IQ2 magnitudes are nonzero, so adding one to a
// complemented byte below cannot carry into its neighbour.
__device__ __forceinline__ unsigned iq_sign4(unsigned bits) {
    unsigned v=(bits & 15u)*0x10204080u, mask;
    asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(mask) : "r"(v));
    return mask;
}

__device__ __forceinline__ void quant_warp_write(float v, Act *dst, int lane) {
    float d = mx(fabsf(v)) / 127.f;
    int qi = d ? __float2int_rn(__fdiv_rn(v, d)) : 0;
    int half_s = qi;
#pragma unroll
    for (int off = 8; off; off >>= 1)
        half_s += __shfl_xor_sync(0xffffffff, half_s, off);
    if (lane == 0) {
        dst->scale = float(__float2half(d));
        dst->qsum16[0] = short(half_s);
    } else if (lane == 16) {
        dst->qsum16[1] = short(half_s);
    }
    ((signed char *)dst->q)[lane] = (signed char)qi;
}

__global__ void quant(const float *x, Act *out, int n) {
    x += blockIdx.z * P;
    out += blockIdx.z * 2048;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    quant_warp_write(x[i], out + (i >> 5), i & 31);
}

__device__ __forceinline__ int pack4(const byte_t *p) {
    return p[0] | (p[1] << 8) | (p[2] << 16) | (unsigned(p[3]) << 24);
}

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

__device__ __forceinline__ int tq1_trit(const byte_t *p, int i, int blk_w) {
    const int tail = blk_w / 64;
    const int len = blk_w == 256 ? 48 : 24;
    int pos = i, offset = 0;
#pragma unroll
    for (int span = blk_w / 8; span > tail; span /= 2) {
        if (pos < 5 * span) {
            int v = p[offset + pos % span];
            int rep = pos / span;
            for (int r = 0; r < rep; ++r) v = uint8_t(v * 3);
            return int((v * 3) >> 8) - 1;
        }
        offset += span;
        pos -= 5 * span;
        if (offset == len) break;
    }
    int v = p[len + pos % tail];
    int rep = pos / tail;
    for (int r = 0; r < rep; ++r) v = uint8_t(v * 3);
    return int((3 * v) >> 8) - 1;
}

__device__ __forceinline__ int pack4_nl(unsigned nibs) {
    int w0 = nano_nl[nibs & 15] & 0xff;
    int w1 = nano_nl[(nibs >> 8) & 15] & 0xff;
    int w2 = nano_nl[(nibs >> 16) & 15] & 0xff;
    int w3 = nano_nl[(nibs >> 24) & 15] & 0xff;
    return w0 | (w1 << 8) | (w2 << 16) | (w3 << 24);
}

inline bool is_dp4a_type(int ty) {
    switch (ty) {
    case 2: case 3: case 6: case 7: case 8:
    case 10: case 11: case 12:
    case 16: case 17: case 19: case 20: case 22: case 23:
    case 34: case 35: case 40: case 41: case 42: case 143:
        return true;
    default:
        return false;
    }
}

// Unified multi-row 32-element DP4A block dot product.
// Decodes weight block ONCE into registers and accumulates across M independent
// token activations (passed as M pointers into quantbuf). For M=1 this reduces
// to the exact scalar inner loop with zero overhead; for M>1 every token preserves
// bit-identical accumulation order with M=1.
template <int Q, int M, bool Signed=false>
__device__ __forceinline__ void dot32_m(const byte_t *row, int j, const Act *const (&act)[M], float (&acc)[M],const uint2 *table=nullptr) {
    if constexpr (Q == 8) {
        const auto &b = ((const block_q8_0 *)row)[j];
        int v[M] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint16_t *q = (const uint16_t *)(b.qs + 4 * i);
            int w = int(q[0] | (unsigned(q[1]) << 16));
#pragma unroll
            for (int t = 0; t < M; t++) v[t] = __dp4a(w, act[t]->q[i], v[t]);
        }
        float d = float(b.d);
#pragma unroll
        for (int t = 0; t < M; t++) acc[t] += d * act[t]->scale * v[t];
    } else if constexpr (Q == 2) {
        const auto &b = ((const block_q4_0 *)row)[j];
        int v[M] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int q = (unsigned(pack4(b.qs + (i % 4) * 4)) >> (4 * (i / 4))) & 0x0f0f0f0f;
            int w = int(__vsub4(q, 0x08080808));
#pragma unroll
            for (int t = 0; t < M; t++) v[t] = __dp4a(w, act[t]->q[i], v[t]);
        }
        float d = float(b.d);
#pragma unroll
        for (int t = 0; t < M; t++) acc[t] += d * act[t]->scale * v[t];
    } else if constexpr (Q == 3) {
        const byte_t *p = row + j * 20;
        float d = nano_half(p), m = nano_half(p + 2);
        int v[M] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int w = (unsigned(pack4(p + 4 + (i % 4) * 4)) >> (4 * (i / 4))) & 0x0f0f0f0f;
#pragma unroll
            for (int t = 0; t < M; t++) v[t] = __dp4a(w, act[t]->q[i], v[t]);
        }
#pragma unroll
        for (int t = 0; t < M; t++) {
            int qs = int(act[t]->qsum16[0]) + int(act[t]->qsum16[1]);
            acc[t] += (d * v[t] + m * qs) * act[t]->scale;
        }
    } else if constexpr (Q == 6) {
        const byte_t *p = row + j * 22;
        float d = nano_half(p);
        unsigned qh = nano32(p + 2);
        int v[M] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            unsigned lo = (unsigned(pack4(p + 6 + (i % 4) * 4)) >> (4 * (i / 4))) & 0x0f0f0f0fu;
            unsigned hb = ((((qh >> (4 * i)) & 15u) * 0x01010101u) & 0x08040201u);
            unsigned hi = (~__vcmpeq4(0, hb)) & 0x10101010u;
            int w = int(__vsub4(lo | hi, 0x10101010u));
#pragma unroll
            for (int t = 0; t < M; t++) v[t] = __dp4a(w, act[t]->q[i], v[t]);
        }
#pragma unroll
        for (int t = 0; t < M; t++) acc[t] += d * act[t]->scale * v[t];
    } else if constexpr (Q == 7) {
        const byte_t *p = row + j * 24;
        float d = nano_half(p), m = nano_half(p + 2);
        unsigned qh = nano32(p + 4);
        int v[M] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            unsigned lo = (unsigned(pack4(p + 8 + (i % 4) * 4)) >> (4 * (i / 4))) & 0x0f0f0f0fu;
            unsigned hb = ((((qh >> (4 * i)) & 15u) * 0x01010101u) & 0x08040201u);
            unsigned hi = (~__vcmpeq4(0, hb)) & 0x10101010u;
            int w = int(lo | hi);
#pragma unroll
            for (int t = 0; t < M; t++) v[t] = __dp4a(w, act[t]->q[i], v[t]);
        }
#pragma unroll
        for (int t = 0; t < M; t++) {
            int qs = int(act[t]->qsum16[0]) + int(act[t]->qsum16[1]);
            acc[t] += (d * v[t] + m * qs) * act[t]->scale;
        }
    } else if constexpr (Q == 10) {
        const byte_t *b = row + (j / 8) * 84;
        float d = nano_half(b + 80), m = nano_half(b + 82);
        const byte_t *q = b + 16 + 32 * ((j >> 2) & 1);
        int shift = 2 * (j & 3);
        float s[M] = {};
#pragma unroll
        for (int k = 0; k < 2; k++) {
            int sc = b[(j & 7) * 2 + k];
            int z[M] = {};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int l = k * 4 + i;
                int val = (unsigned(pack4(q + 4 * l)) >> shift) & 0x03030303u;
#pragma unroll
                for (int t = 0; t < M; t++) z[t] = __dp4a(val, act[t]->q[l], z[t]);
            }
            float ds = d * (sc & 15), ms = m * (sc >> 4);
#pragma unroll
            for (int t = 0; t < M; t++) s[t] += ds * z[t] - ms * int(act[t]->qsum16[k]);
        }
#pragma unroll
        for (int t = 0; t < M; t++) acc[t] += s[t] * act[t]->scale;
    } else if constexpr (Q == 11) {
        const byte_t *p = row + (j / 8) * 110;
        int g = j & 7;
        float d = nano_half(p + 108);
        const byte_t *qs = p + 32 + 32 * (g >> 2);
        int shift = 2 * (g & 3);
        float s[M] = {};
#pragma unroll
        for (int k = 0; k < 2; k++) {
            int u = 2 * g + k;
            int sc = nibble(p[96 + (u & 7)], u >> 3) + 16 * ((p[104 + (u & 3)] >> (2 * (u >> 2))) & 3) - 32;
            int z[M] = {};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int l = k * 4 + i;
                unsigned raw = (unsigned(pack4(qs + 4 * l)) >> shift) & 0x03030303u;
                unsigned hm = (unsigned(pack4(p + 4 * l)) >> g) & 0x01010101u;
                unsigned sub4 = __vcmpeq4(hm, 0) & 0x04040404u;
                int w = int(__vsub4(raw, sub4));
#pragma unroll
                for (int t = 0; t < M; t++) z[t] = __dp4a(w, act[t]->q[l], z[t]);
            }
#pragma unroll
            for (int t = 0; t < M; t++) s[t] += float(sc * z[t]);
        }
#pragma unroll
        for (int t = 0; t < M; t++) acc[t] += d * s[t] * act[t]->scale;
    } else if constexpr (Q == 12) {
        const byte_t *p = row + (j / 8) * 144;
        int g = j & 7;
        uint8_t sc, mn;
        get_scale_min_k4(g, p + 4, &sc, &mn);
        float ds = nano_half(p) * sc, ms = nano_half(p + 2) * mn;
        const byte_t *qs = p + 16 + (g >> 1) * 32;
        int shift = 4 * (g & 1);
        int z[M] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int w = (unsigned(pack4(qs + 4 * i)) >> shift) & 0x0f0f0f0fu;
#pragma unroll
            for (int t = 0; t < M; t++) z[t] = __dp4a(w, act[t]->q[i], z[t]);
        }
#pragma unroll
        for (int t = 0; t < M; t++) {
            int qsum = int(act[t]->qsum16[0]) + int(act[t]->qsum16[1]);
            acc[t] += (ds * z[t] - ms * qsum) * act[t]->scale;
        }
    } else if constexpr (Q == 16 || Q == 17 || Q == 22) {
        int u = j & 7;
        float s[M] = {};
        if constexpr (Q == 16) {
            const auto &b = ((const block_iq2_xxs *)row)[j / 8];
            const uint16_t *q = b.qs + 4 * u;
            uint32_t q_idx = uint32_t(q[0]) | (uint32_t(q[1]) << 16);
            uint32_t bits = uint32_t(q[2]) | (uint32_t(q[3]) << 16);
            float d = float(b.d) * (0.5f + (bits >> 28)) * 0.25f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                unsigned signs = (bits >> (7 * i)) & 127u;
                unsigned idx = (q_idx >> (8 * i)) & 255u;
                int w0, w1;
                if constexpr (Signed) {
                    uint2 g=__ldg(table + ((signs<<8)|idx));
                    w0=int(g.x); w1=int(g.y);
                } else {
                    const unsigned *g = reinterpret_cast<const unsigned *>(iq2xxs_grid + idx);
                    unsigned mask = sign_byte(signs);
                    unsigned m0 = iq_sign4(mask), m1 = iq_sign4(mask >> 4);
                    w0 = int((g[0] ^ m0) + (m0 & 0x01010101u));
                    w1 = int((g[1] ^ m1) + (m1 & 0x01010101u));
                }
#pragma unroll
                for (int t = 0; t < M; t++) {
                    int z = __dp4a(w0, act[t]->q[2 * i], 0);
                    z = __dp4a(w1, act[t]->q[2 * i + 1], z);
                    s[t] += z * d;
                }
            }
        } else if constexpr (Q == 22) {
            const auto &b = ((const block_iq2_s *)row)[j / 8];
            float bd = float(b.d) * 0.25f;
            unsigned qh_u = b.qh[u], sc_u = b.scales[u];
            float d0 = bd * (0.5f + (sc_u & 15u));
            float d1 = bd * (0.5f + ((sc_u >> 4) & 15u));
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int idx = b.qs[4 * u + i] | (((qh_u >> (2 * i)) & 3u) << 8);
                unsigned signs = b.qs[32 + 4 * u + i];
                const unsigned *g = reinterpret_cast<const unsigned *>(iq2s_grid + idx);
                unsigned m0 = iq_sign4(signs);
                unsigned m1 = iq_sign4(signs >> 4);
                int w0 = int((g[0] ^ m0) + (m0 & 0x01010101u));
                int w1 = int((g[1] ^ m1) + (m1 & 0x01010101u));
                float d = (i < 2) ? d0 : d1;
#pragma unroll
                for (int t = 0; t < M; t++) {
                    int z = __dp4a(w0, act[t]->q[2 * i], 0);
                    z = __dp4a(w1, act[t]->q[2 * i + 1], z);
                    s[t] += z * d;
                }
            }
        } else {
            const auto &b = ((const block_iq2_xs *)row)[j / 8];
            float bd = float(b.d) * 0.25f;
            unsigned sc_u = b.scales[u];
            float d0 = bd * (0.5f + (sc_u & 15u));
            float d1 = bd * (0.5f + ((sc_u >> 4) & 15u));
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int idx = b.qs[4 * u + i];
                unsigned signs = idx >> 9;
                const unsigned *g = reinterpret_cast<const unsigned *>(iq2xs_grid + (idx & 511));
                unsigned mask = sign_byte(signs);
                unsigned m0 = iq_sign4(mask), m1 = iq_sign4(mask >> 4);
                int w0 = int((g[0] ^ m0) + (m0 & 0x01010101u));
                int w1 = int((g[1] ^ m1) + (m1 & 0x01010101u));
                float d = (i < 2) ? d0 : d1;
#pragma unroll
                for (int t = 0; t < M; t++) {
                    int z = __dp4a(w0, act[t]->q[2 * i], 0);
                    z = __dp4a(w1, act[t]->q[2 * i + 1], z);
                    s[t] += z * d;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < M; t++) acc[t] += s[t] * act[t]->scale;
    } else if constexpr (Q == 18) {
        const byte_t *p = row + (j / 8) * 98;
        int g = j & 7;
        unsigned aux = nano32(p + 66 + 4 * g);
        float scale = nano_half(p) * (0.5f + (aux >> 28)) * 0.5f;
        int z[M] = {};
#pragma unroll
        for (int l = 0; l < 4; l++) {
            uint64_t sm = sign_lanes((aux >> (7 * l)) & 127);
            unsigned m0 = unsigned(sm), m1 = unsigned(sm >> 32);
            unsigned v0 = iq3xxs_grid[p[2 + 8 * g + 2 * l]];
            unsigned v1 = iq3xxs_grid[p[2 + 8 * g + 2 * l + 1]];
            int w0 = int(__vsub4(v0 ^ m0, m0));
            int w1 = int(__vsub4(v1 ^ m1, m1));
#pragma unroll
            for (int t = 0; t < M; t++) {
                z[t] = __dp4a(w0, act[t]->q[2 * l], z[t]);
                z[t] = __dp4a(w1, act[t]->q[2 * l + 1], z[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < M; t++) acc[t] += scale * z[t] * act[t]->scale;
    } else if constexpr (Q == 21) {
        const byte_t *p = row + (j / 8) * 110;
        int g = j & 7;
        float scale = nano_half(p) * (1 + 2 * nibble(p[106 + (g >> 1)], g));
        unsigned qh = p[66 + g];
        int z[M] = {};
#pragma unroll
        for (int l = 0; l < 4; l++) {
            unsigned sb = p[74 + 4 * g + l];
            unsigned m0 = ~__vcmpeq4(0, (sb * 0x01010101u) & 0x08040201u);
            unsigned m1 = ~__vcmpeq4(0, ((sb >> 4) * 0x01010101u) & 0x08040201u);
            unsigned v0 = iq3s_grid[p[2 + 8 * g + 2 * l] | (((qh >> (2 * l)) & 1) << 8)];
            unsigned v1 = iq3s_grid[p[2 + 8 * g + 2 * l + 1] | (((qh >> (2 * l + 1)) & 1) << 8)];
            int w0 = int(__vsub4(v0 ^ m0, m0));
            int w1 = int(__vsub4(v1 ^ m1, m1));
#pragma unroll
            for (int t = 0; t < M; t++) {
                z[t] = __dp4a(w0, act[t]->q[2 * l], z[t]);
                z[t] = __dp4a(w1, act[t]->q[2 * l + 1], z[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < M; t++) acc[t] += scale * z[t] * act[t]->scale;
    } else if constexpr (Q == 19) {
        const byte_t *p = row + (j / 8) * 50;
        int g = j & 7;
        unsigned m = nano16(p + 34 + 2 * g);
        float scale = nano_half(p) * (1 + 2 * ((m >> 12) & 7));
        float delta = (m >> 15) ? -0.125f : 0.125f;
        int z[M] = {};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned code = p[2 + 4 * g + i] | (((m >> (3 * i)) & 7) << 8);
            uint64_t grid = iq1s_grid[code];
            int w0 = int(unsigned(grid)), w1 = int(unsigned(grid >> 32));
#pragma unroll
            for (int t = 0; t < M; t++) {
                z[t] = __dp4a(w0, act[t]->q[2 * i], z[t]);
                z[t] = __dp4a(w1, act[t]->q[2 * i + 1], z[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < M; t++) {
            int qsum = int(act[t]->qsum16[0]) + int(act[t]->qsum16[1]);
            acc[t] += scale * (float(z[t]) + delta * float(qsum)) * act[t]->scale;
        }
    } else if constexpr (Q == 29) {
        const byte_t *p = row + (j / 8) * 56;
        int g = j & 7;
        unsigned bits = ((p[49] >> 4)) | ((p[51] >> 4) << 4) | ((p[53] >> 4) << 8) | ((p[55] >> 4) << 12);
        float d = fp16_to_fp32(uint16_t(bits));
        float s[M] = {};
#pragma unroll
        for (int k = 0; k < 2; k++) {
            int u = 2 * g + k;
            int sub = (nano16(p + 48 + 2 * (u >> 2)) >> (3 * (u & 3))) & 7;
            float sc = d * float(1 + 2 * sub);
            int s8[M] = {};
#pragma unroll
            for (int o = 0; o < 2; o++) {
                int m = nibble(p[32 + u], o);
                unsigned code = p[4 * g + 2 * k + o] | ((m & 7) << 8);
                bool neg = (m & 8) != 0;
                uint64_t grid = iq1s_grid[code];
                int w0 = int(unsigned(grid)), w1 = int(unsigned(grid >> 32));
#pragma unroll
                for (int t = 0; t < M; t++) {
                    int zo = __dp4a(w0, act[t]->q[4 * k + 2 * o], 0);
                    zo = __dp4a(w1, act[t]->q[4 * k + 2 * o + 1], zo);
                    int ys = __dp4a(0x01010101, act[t]->q[4 * k + 2 * o], 0);
                    ys = __dp4a(0x01010101, act[t]->q[4 * k + 2 * o + 1], ys);
                    s8[t] += 8 * zo + (neg ? -ys : ys);
                }
            }
#pragma unroll
            for (int t = 0; t < M; t++) s[t] += sc * (0.125f * float(s8[t]));
        }
#pragma unroll
        for (int t = 0; t < M; t++) acc[t] += s[t] * act[t]->scale;
    } else if constexpr (Q == 20 || Q == 23) {
        const byte_t *p;
        float sc;
        const byte_t *qs;
        if constexpr (Q == 20) {
            p = row + j * 18;
            sc = nano_half(p);
            qs = p + 2;
        } else {
            p = row + (j / 8) * 136;
            int g = j & 7;
            int isc = nibble(p[4 + (g >> 1)], g) + 16 * ((nano16(p + 2) >> (2 * g)) & 3) - 32;
            sc = nano_half(p) * float(isc);
            qs = p + 8 + g * 16;
        }
        int v[M] = {};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned raw = unsigned(pack4(qs + 4 * i));
            int wlo = pack4_nl(raw);
            int whi = pack4_nl(raw >> 4);
#pragma unroll
            for (int t = 0; t < M; t++) {
                v[t] = __dp4a(wlo, act[t]->q[i], v[t]);
                v[t] = __dp4a(whi, act[t]->q[i + 4], v[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < M; t++) acc[t] += sc * v[t] * act[t]->scale;
    } else if constexpr (Q == 34 || Q == 143) {
        constexpr int BW = (Q == 34) ? 256 : 128;
        constexpr int BY = (Q == 34) ? 54 : 28;
        constexpr int SO = (Q == 34) ? 52 : 26;
        constexpr int SUBS = BW / 32;
        const byte_t *p = row + (j / SUBS) * BY;
        int base_i = (j % SUBS) * 32;
        float d = nano_half(p + SO);
        int v[M] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int w0 = tq1_trit(p, base_i + 4 * i + 0, BW) & 0xff;
            int w1 = tq1_trit(p, base_i + 4 * i + 1, BW) & 0xff;
            int w2 = tq1_trit(p, base_i + 4 * i + 2, BW) & 0xff;
            int w3 = tq1_trit(p, base_i + 4 * i + 3, BW) & 0xff;
            int w4 = w0 | (w1 << 8) | (w2 << 16) | (w3 << 24);
#pragma unroll
            for (int t = 0; t < M; t++) v[t] = __dp4a(w4, act[t]->q[i], v[t]);
        }
#pragma unroll
        for (int t = 0; t < M; t++) acc[t] += d * act[t]->scale * v[t];
    } else if constexpr (Q == 35) {
        const byte_t *p = row + (j / 8) * 66;
        int g = j & 7;
        float d = nano_half(p + 64);
        const byte_t *qs = p + 32 * (g >> 2);
        int shift = 2 * (g & 3);
        int v[M] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            unsigned raw = (unsigned(pack4(qs + 4 * i)) >> shift) & 0x03030303u;
            int w = int(__vsub4(raw, 0x01010101u));
#pragma unroll
            for (int t = 0; t < M; t++) v[t] = __dp4a(w, act[t]->q[i], v[t]);
        }
#pragma unroll
        for (int t = 0; t < M; t++) acc[t] += d * act[t]->scale * v[t];
    } else if constexpr (Q == 40) {
        const byte_t *p = row + (j / 2) * 36;
        int pair = j & 1;
        float s[M] = {};
#pragma unroll
        for (int sub = 0; sub < 2; sub++) {
            int sidx = 2 * pair + sub;
            unsigned sb = p[sidx];
            float sc = (sb == 127) ? 0.f : fast_fp8(sb) * 0.5f;
            const byte_t *qs = p + 4 + 8 * sidx;
            int z[M] = {};
#pragma unroll
            for (int k = 0; k < 2; k++) {
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    unsigned u = (unsigned(pack4(qs + 4 * i)) >> (4 * k)) & 0x0f0f0f0fu;
                    unsigned pick = (u & 7) | ((u >> 4) & 0x70) | ((u >> 8) & 0x700) | ((u >> 12) & 0x7000);
                    unsigned mags = __byte_perm(0x03020100, 0x0c080604, pick);
                    unsigned mask = ~__vcmpeq4(u & 0x08080808u, 0);
                    int w = int(__vsub4(mags ^ mask, mask));
#pragma unroll
                    for (int t = 0; t < M; t++) z[t] = __dp4a(w, act[t]->q[4 * sub + 2 * k + i], z[t]);
                }
            }
#pragma unroll
            for (int t = 0; t < M; t++) s[t] += sc * z[t];
        }
#pragma unroll
        for (int t = 0; t < M; t++) acc[t] += s[t] * act[t]->scale;
    } else if constexpr (Q == 41) {
        const byte_t *p = row + (j / 4) * 18;
        int sub = j & 3;
        float d = nano_half(p);
        unsigned bits = nano32(p + 2 + 4 * sub);
        int v[M] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            unsigned hb = ((((bits >> (4 * i)) & 15u) * 0x01010101u) & 0x08040201u);
            unsigned m = ~__vcmpeq4(0, hb);
            int w = int(__vsub4(m & 0x02020202u, 0x01010101u));
#pragma unroll
            for (int t = 0; t < M; t++) v[t] = __dp4a(w, act[t]->q[i], v[t]);
        }
#pragma unroll
        for (int t = 0; t < M; t++) acc[t] += d * act[t]->scale * v[t];
    } else if constexpr (Q == 42) {
        const byte_t *p = row + (j / 2) * 18;
        int sub = j & 1;
        float d = nano_half(p);
        const byte_t *qs = p + 2 + 8 * sub;
        int v[M] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            unsigned b = qs[i];
            int w0 = ((b & 3) - 1) & 0xff;
            int w1 = (((b >> 2) & 3) - 1) & 0xff;
            int w2 = (((b >> 4) & 3) - 1) & 0xff;
            int w3 = (((b >> 6) & 3) - 1) & 0xff;
            int w4 = w0 | (w1 << 8) | (w2 << 16) | (w3 << 24);
#pragma unroll
            for (int t = 0; t < M; t++) v[t] = __dp4a(w4, act[t]->q[i], v[t]);
        }
#pragma unroll
        for (int t = 0; t < M; t++) acc[t] += d * act[t]->scale * v[t];
    }
}

template <int Q>
__device__ __forceinline__ float dot32(const byte_t *row, int j, const Act &a) {
    const Act *ptrs[1] = {&a};
    float acc[1] = {0.f};
    dot32_m<Q, 1>(row, j, ptrs, acc);
    return acc[0];
}

// Multi-row dense DP4A matvec: reads each quantized weight block ONCE across M token rows.
template <int Q, int M>
__global__ void tile_dot32(W w, const Act *a, float *y, int lim) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (r >= lim) return;
    int lane = threadIdx.x & 31;
    const byte_t *row = w.p + size_t(w.row(r)) * w.bytes;
    int z0 = blockIdx.z * M;
    const Act *base_a = a + z0 * 2048;
    float acc[M] = {};
    int groups = w.n / 32;
    for (int j = lane; j < groups; j += 32) {
        const Act *ptrs[M];
#pragma unroll
        for (int t = 0; t < M; t++) ptrs[t] = base_a + t * 2048 + j;
        dot32_m<Q, M>(row, j, ptrs, acc);
    }
    int pitch = (w.m == V) ? V : P;
#pragma unroll
    for (int t = 0; t < M; t++) {
        float v = sum(acc[t]);
        if (!lane) y[(z0 + t) * pitch + r] = v;
    }
}

// Vectorized multi-row dense FP32/FP16/BF16/FP8 matvec (128-bit LDG.E.128 on F32/F16/BF16).
template <int Q, int M>
__global__ void dense_fp_tile(W w, const float *x, float *y, int lim) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (r >= lim) return;
    int lane = threadIdx.x & 31;
    const byte_t *row = w.p + size_t(w.row(r)) * w.bytes;
    int z0 = blockIdx.z * M;
    const float *bx = x + z0 * P;
    float acc[M] = {};
    if constexpr (Q == 0) {
        if ((w.n & 3) == 0 && (reinterpret_cast<uintptr_t>(row) & 15) == 0) {
            const float4 *w4 = reinterpret_cast<const float4 *>(row);
            int n4 = w.n >> 2;
            for (int i = lane; i < n4; i += 32) {
                float4 wv = w4[i];
#pragma unroll
                for (int t = 0; t < M; t++) {
                    float4 xv = reinterpret_cast<const float4 *>(bx + t * P)[i];
                    acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
                }
            }
        } else {
            for (int i = lane; i < w.n; i += 32) {
                float v = ((const float *)row)[i];
#pragma unroll
                for (int t = 0; t < M; t++) acc[t] += v * bx[t * P + i];
            }
        }
    } else if constexpr (Q == 1) {
        if ((w.n & 3) == 0 && (reinterpret_cast<uintptr_t>(row) & 7) == 0) {
            const uint2 *w4 = reinterpret_cast<const uint2 *>(row);
            int n4 = w.n >> 2;
            for (int i = lane; i < n4; i += 32) {
                uint2 raw = w4[i];
                float2 a0 = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
                float2 a1 = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
#pragma unroll
                for (int t = 0; t < M; t++) {
                    float4 xv = reinterpret_cast<const float4 *>(bx + t * P)[i];
                    acc[t] = fmaf(a0.x, xv.x, fmaf(a0.y, xv.y, fmaf(a1.x, xv.z, fmaf(a1.y, xv.w, acc[t]))));
                }
            }
        } else {
            for (int i = lane; i < w.n; i += 32) {
                float v = float(((const half *)row)[i]);
#pragma unroll
                for (int t = 0; t < M; t++) acc[t] += v * bx[t * P + i];
            }
        }
    } else if constexpr (Q == 30) {
        if ((w.n & 3) == 0 && (reinterpret_cast<uintptr_t>(row) & 7) == 0) {
            const uint2 *w4 = reinterpret_cast<const uint2 *>(row);
            int n4 = w.n >> 2;
            for (int i = lane; i < n4; i += 32) {
                uint2 raw = w4[i];
                float w0 = __uint_as_float((raw.x & 0xffffu) << 16);
                float w1 = __uint_as_float(raw.x & 0xffff0000u);
                float w2 = __uint_as_float((raw.y & 0xffffu) << 16);
                float w3 = __uint_as_float(raw.y & 0xffff0000u);
#pragma unroll
                for (int t = 0; t < M; t++) {
                    float4 xv = reinterpret_cast<const float4 *>(bx + t * P)[i];
                    acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
                }
            }
        } else {
            for (int i = lane; i < w.n; i += 32) {
                float v = __uint_as_float(unsigned(((const uint16_t *)row)[i]) << 16);
#pragma unroll
                for (int t = 0; t < M; t++) acc[t] += v * bx[t * P + i];
            }
        }
    } else {
        if ((w.n & 3) == 0 && (reinterpret_cast<uintptr_t>(row) & 3) == 0) {
            const uint32_t *w4 = reinterpret_cast<const uint32_t *>(row);
            int n4 = w.n >> 2;
            for (int i = lane; i < n4; i += 32) {
                uint32_t raw = w4[i];
                float w0 = fast_fp8(raw & 255u), w1 = fast_fp8((raw >> 8) & 255u),
                      w2 = fast_fp8((raw >> 16) & 255u), w3 = fast_fp8(raw >> 24);
#pragma unroll
                for (int t = 0; t < M; t++) {
                    float4 xv = reinterpret_cast<const float4 *>(bx + t * P)[i];
                    acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
                }
            }
        } else {
            for (int i = lane; i < w.n; i += 32) {
                float v = fast_fp8(row[i]);
#pragma unroll
                for (int t = 0; t < M; t++) acc[t] += v * bx[t * P + i];
            }
        }
    }
    int pitch = (w.m == V) ? V : P;
#pragma unroll
    for (int t = 0; t < M; t++) {
        float v = sum(acc[t]);
        if (!lane) y[(z0 + t) * pitch + r] = v;
    }
}

// Multi-row exact FP32 kernel for non-striped Q5_K (13), Q6_K (14), and MXFP4 (39).
// Preserves bit-exact accumulation order per row with mixed_linear<Q>.
template <int Q, int M>
__global__ void mixed_linear_tile(W w, const float *x, float *y, int lim) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (r >= lim) return;
    int lane = threadIdx.x & 31;
    const byte_t *row = w.p + size_t(w.row(r)) * w.bytes;
    int z0 = blockIdx.z * M;
    const float *bx = x + z0 * P;
    float s[M] = {};
    constexpr int N = (Q == 39) ? 32 : 256;
    for (int j = lane; j < w.n / N; j += 32) {
        if constexpr (Q == 39) {
            if ((w.bytes & 3) == 0) {
                const unsigned *b = reinterpret_cast<const unsigned *>(row) + 4 * j + (j >> 2);
                unsigned rr[5], vv[4];
#pragma unroll
                for (int i = 0; i < 5; i++) rr[i] = b[i];
                int shift = 8 * (j & 3);
                float d = e8m0_to_fp32_half((rr[0] >> shift) & 255);
#pragma unroll
                for (int i = 0; i < 4; i++) vv[i] = __funnelshift_rc(rr[i], rr[i + 1], shift + 8);
#pragma unroll
                for (int k = 0; k < 2; k++) {
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        unsigned p = vv[i] >> (4 * k);
                        unsigned pick = (p & 7) | ((p >> 4) & 0x70) | ((p >> 8) & 0x700) | ((p >> 12) & 0x7000);
                        unsigned mags = __byte_perm(0x03020100, 0x0c080604, pick);
                        unsigned mask = ~__vcmpeq4(p & 0x08080808u, 0);
                        unsigned vals = __vsub4(mags ^ mask, mask);
                        float w0 = d * int8_t(vals), w1 = d * int8_t(vals >> 8),
                              w2 = d * int8_t(vals >> 16), w3 = d * int8_t(vals >> 24);
#pragma unroll
                        for (int t = 0; t < M; t++) {
                            float4 act = reinterpret_cast<const float4 *>(bx + t * P + j * 32)[4 * k + i];
                            s[t] = fmaf(act.x, w0, s[t]);
                            s[t] = fmaf(act.y, w1, s[t]);
                            s[t] = fmaf(act.z, w2, s[t]);
                            s[t] = fmaf(act.w, w3, s[t]);
                        }
                    }
                }
            } else {
                const auto &b = ((const block_mxfp4 *)row)[j];
                const float d = e8m0_to_fp32_half(b.e);
#pragma unroll
                for (int h = 0; h < 32; h++) {
                    unsigned q = b.qs[h % 16] >> (4 * (h / 16));
                    int mag = int((0xc8643210u >> ((q & 7) * 4)) & 15);
                    float wv = d * ((q & 8) ? -mag : mag);
#pragma unroll
                    for (int t = 0; t < M; t++) s[t] += bx[t * P + j * 32 + h] * wv;
                }
            }
        } else if constexpr (Q == 18 || Q == 21) {
            const byte_t *p = row + j * (Q == 18 ? 98 : sizeof(block_iq3_s));
            const float d = fp16_to_fp32(((const uint16_t *)p)[0]);
#pragma unroll 1
            for (int g = 0; g < 8; g++) {
                const auto *qs = p + 2 + 8 * g;
                unsigned aux = 0;
                float scale;
                if constexpr (Q == 18) {
                    memcpy(&aux, p + 66 + 4 * g, sizeof(aux));
                    scale = d * (0.5f + (aux >> 28)) * 0.5f;
                } else {
                    const auto &b = *(const block_iq3_s *)p;
                    aux = b.qh[g];
                    scale = d * (1 + 2 * ((b.scales[g / 2] >> (4 * (g % 2))) & 15));
                }
#pragma unroll
                for (int l = 0; l < 4; l++) {
                    unsigned signs;
                    if constexpr (Q == 18) signs = sign_byte((aux >> (7 * l)) & 127);
                    else signs = ((const block_iq3_s *)p)->signs[g * 4 + l];
#pragma unroll
                    for (int u = 0; u < 2; u++) {
                        int k = 2 * l + u;
                        unsigned v = (Q == 18) ? iq3xxs_grid[qs[k]] : iq3s_grid[qs[k] | (((aux >> k) & 1) << 8)];
#pragma unroll
                        for (int h = 0; h < 4; h++) {
                            const float wv = scale * ((v >> (8 * h)) & 255);
                            const float sw = ((signs >> (4 * u + h)) & 1) ? -wv : wv;
#pragma unroll
                            for (int t = 0; t < M; t++) s[t] += bx[t * P + j * 256 + g * 32 + k * 4 + h] * sw;
                        }
                    }
                }
            }
        } else if constexpr (Q == 29) {
            const byte_t *p = row + j * 56;
            unsigned bits = ((p[49] >> 4)) | ((p[51] >> 4) << 4) | ((p[53] >> 4) << 8) | ((p[55] >> 4) << 12);
            const float d = fp16_to_fp32(uint16_t(bits));
#pragma unroll 1
            for (int u = 0; u < 16; u++) {
                int sub = (nano16(p + 48 + 2 * (u >> 2)) >> (3 * (u & 3))) & 7;
                float scale = d * float(1 + 2 * sub);
#pragma unroll
                for (int o = 0; o < 2; o++) {
                    int m = nibble(p[32 + u], o);
                    unsigned code = p[2 * u + o] | ((m & 7) << 8);
                    float delta = (m & 8) ? -0.125f : 0.125f;
                    uint64_t grid = iq1s_grid[code];
#pragma unroll
                    for (int h = 0; h < 8; h++) {
                        int coeff = int8_t(grid >> (8 * h));
                        float wv = scale * (coeff + delta);
#pragma unroll
                        for (int t = 0; t < M; t++) s[t] += bx[t * P + j * 256 + u * 16 + o * 8 + h] * wv;
                    }
                }
            }
        } else if constexpr (Q == 14) {
            const auto &b = ((const block_q6_K *)row)[j];
            const float d = fp16_to_fp32(b.d);
#pragma unroll 1
            for (int g = 0; g < 8; g++) {
                const int tt = g % 4;
                const uint8_t *lo = b.ql + 64 * (g / 4) + 32 * (tt % 2), *hi = b.qh + 32 * (g / 4);
#pragma unroll
                for (int k = 0; k < 32; k++) {
                    const int q = ((lo[k] >> (4 * (tt / 2))) & 15) | (((hi[k] >> (2 * tt)) & 3) << 4);
                    float wv = d * b.scales[2 * g + k / 16] * (q - 32);
#pragma unroll
                    for (int t = 0; t < M; t++) s[t] += bx[t * P + j * 256 + g * 32 + k] * wv;
                }
            }
        } else {
            const auto &b = ((const block_q5_K *)row)[j];
#pragma unroll 1
            for (int g = 0; g < 8; g++) {
                uint8_t sc, mn;
                get_scale_min_k4(g, b.scales, &sc, &mn);
                const float d = fp16_to_fp32(b.data.d) * sc, off = fp16_to_fp32(b.data.dmin) * mn;
#pragma unroll
                for (int k = 0; k < 32; k++) {
                    int q = ((b.qs[(g / 2) * 32 + k] >> (4 * (g % 2))) & 15) | (((b.qh[k] >> g) & 1) << 4);
                    float wv = d * q - off;
#pragma unroll
                    for (int t = 0; t < M; t++) s[t] += bx[t * P + j * 256 + g * 32 + k] * wv;
                }
            }
        }
    }
    int pitch = (w.m == V) ? V : P;
#pragma unroll
    for (int t = 0; t < M; t++) {
        float v = sum(s[t]);
        if (!lane) y[(z0 + t) * pitch + r] = v;
    }
}

// Coalesced MoE expert grouping across batched verification/prefill rows.
// Groups all (row, k) pairs routed to the same cached expert slot so the expert's
// weight matrix is read ONCE from VRAM instead of 2..8 times, while preserving
// exact per-(row, k) accumulation order.
struct ExpGroups {
    int count;
    const byte_t *up[8 * K];
    const byte_t *dn[8 * K];
    int deg[8 * K];
    int rows[8 * K][8];
    int ks[8 * K][8];
};

// Parallel lock-free MoE expert grouping (launch with 1 block of 128 threads, lanes*K <= 80).
__global__ void build_exp_groups(const byte_t **slots, int lanes, ExpGroups *grp) {
    __shared__ const byte_t *su[8 * K], *sd[8 * K];
    __shared__ int owner[8 * K], warp_cnt[4];
    int tid = threadIdx.x, n = lanes * K;
    if (tid < n) {
        int t = tid / K, k = tid % K;
        su[tid] = slots[t * 2 * K + k];
        sd[tid] = slots[t * 2 * K + k + K];
    }
    __syncthreads();
    bool is_head = false;
    if (tid < n) {
        const byte_t *u = su[tid];
        int own = tid;
        if (u != nullptr) {
            for (int j = 0; j < tid; ++j) {
                if (su[j] == u) { own = j; break; }
            }
        }
        owner[tid] = own;
        is_head = (own == tid);
    }
    unsigned mask = __ballot_sync(0xffffffff, is_head);
    int warp = tid >> 5, lane = tid & 31;
    if (!lane) warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int g = __popc(mask & ((1u << lane) - 1u));
    if (warp >= 1) g += warp_cnt[0];
    if (warp >= 2) g += warp_cnt[1];
    if (warp >= 3) g += warp_cnt[2];
    if (tid == 0) grp->count = warp_cnt[0] + warp_cnt[1] + warp_cnt[2] + warp_cnt[3];
    __syncthreads();
    if (is_head) {
        grp->up[g] = su[tid];
        grp->dn[g] = sd[tid];
        int c = 0;
        for (int j = tid; j < n; ++j) {
            if (owner[j] == tid) {
                grp->rows[g][c] = j / K;
                grp->ks[g][c] = j % K;
                ++c;
            }
        }
        grp->deg[g] = c;
    }
}

// Parallel lock-free MoE expert grouping skipping nullptr slots (for hits-first / misses-second).
__global__ void build_exp_groups_filtered(const byte_t **slots, int lanes, ExpGroups *grp) {
    __shared__ const byte_t *su[8 * K], *sd[8 * K];
    __shared__ int owner[8 * K], warp_cnt[4];
    int tid = threadIdx.x, n = lanes * K;
    if (tid < n) {
        int t = tid / K, k = tid % K;
        su[tid] = slots[t * 2 * K + k];
        sd[tid] = slots[t * 2 * K + k + K];
    }
    __syncthreads();
    bool is_head = false;
    if (tid < n) {
        const byte_t *u = su[tid];
        if (u != nullptr) {
            int own = tid;
            for (int j = 0; j < tid; ++j) {
                if (su[j] == u) { own = j; break; }
            }
            owner[tid] = own;
            is_head = (own == tid);
        } else {
            owner[tid] = -1;
        }
    }
    unsigned mask = __ballot_sync(0xffffffff, is_head);
    int warp = tid >> 5, lane = tid & 31;
    if (!lane) warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int g = __popc(mask & ((1u << lane) - 1u));
    if (warp >= 1) g += warp_cnt[0];
    if (warp >= 2) g += warp_cnt[1];
    if (warp >= 3) g += warp_cnt[2];
    if (tid == 0) grp->count = warp_cnt[0] + warp_cnt[1] + warp_cnt[2] + warp_cnt[3];
    __syncthreads();
    if (is_head) {
        grp->up[g] = su[tid];
        grp->dn[g] = sd[tid];
        int c = 0;
        for (int j = tid; j < n; ++j) {
            if (owner[j] == tid) {
                grp->rows[g][c] = j / K;
                grp->ks[g][c] = j % K;
                ++c;
            }
        }
        grp->deg[g] = c;
    }
}

// Applies activation (+ optional Act quantization) ONLY to (row, k) pairs in grp.
__global__ void act_quant_groups(const float *y_up, Act *qout, const ExpGroups *grp) {
    int g = blockIdx.y;
    if (g >= grp->count) return;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= F) return;
    int deg = grp->deg[g];
    int lane = i & 31;
    int grp_idx = i >> 5;
    for (int c = 0; c < deg; ++c) {
        int t = grp->rows[g][c], k = grp->ks[g][c];
        float v = y_up[t * P + k * F + i];
        float y = fmaxf(0.f, 16.f * tanhf(v / 16.f));
        y = y * y;
        quant_warp_write(y, qout + t * 2048 + k * (F / 32) + grp_idx, lane);
    }
}

__global__ void act_groups(float *y_up, const ExpGroups *grp) {
    int g = blockIdx.y;
    if (g >= grp->count) return;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= F) return;
    int deg = grp->deg[g];
    for (int c = 0; c < deg; ++c) {
        int t = grp->rows[g][c], k = grp->ks[g][c];
        float *p = y_up + t * P + k * F + i;
        float y = fmaxf(0.f, 16.f * tanhf(*p / 16.f));
        *p = y * y;
    }
}

// Partitions resolved expert slot pointers into hit-only and miss-only arrays
// (defined in nemo.cu after struct Bank).
// Decode the complete IQ2_XXS grid once per Engine. 256 KiB of uint2
// entries retain the exact signed magnitudes, without re-quantizing weights.
__global__ void make_xxs_grid(uint2 *table) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    auto g = reinterpret_cast<const unsigned *>(iq2xxs_grid + (i & 255u));
    unsigned mask=sign_byte(i>>8);
    unsigned a=iq_sign4(mask), b=iq_sign4(mask>>4);
    table[i]=make_uint2((g[0]^a)+(a&0x01010101u),(g[1]^b)+(b&0x01010101u));
}
template <int Q, int Groups = 0, bool Signed = false>
__global__ void linear_exps_grouped(W w, const Act *a, float *y, int is_down, const ExpGroups *grp, const uint2 *table=nullptr) {
    int g = blockIdx.y;
    if (g >= grp->count) return;
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (r >= w.m) return;
    int lane = threadIdx.x & 31;
    const byte_t *base = is_down ? grp->dn[g] : grp->up[g];
    int deg = grp->deg[g];
    if (!base) {
        if (!lane) {
            for (int c = 0; c < deg; ++c)
                y[grp->rows[g][c] * P + grp->ks[g][c] * w.m + r] = 0.f;
        }
        return;
    }
    const byte_t *row = base + size_t(r) * w.bytes;
    int ng = Groups ? Groups : (w.n / 32);
    int stride_q = is_down ? (w.n / 32) : 0;
    int off = 0;
    while (off < deg) {
        int rem = deg - off;
        if (rem >= 4) {
            int t0 = grp->rows[g][off + 0], k0 = grp->ks[g][off + 0];
            int t1 = grp->rows[g][off + 1], k1 = grp->ks[g][off + 1];
            int t2 = grp->rows[g][off + 2], k2 = grp->ks[g][off + 2];
            int t3 = grp->rows[g][off + 3], k3 = grp->ks[g][off + 3];
            const Act *a0 = a + t0 * 2048 + k0 * stride_q;
            const Act *a1 = a + t1 * 2048 + k1 * stride_q;
            const Act *a2 = a + t2 * 2048 + k2 * stride_q;
            const Act *a3 = a + t3 * 2048 + k3 * stride_q;
            float acc[4] = {};
            for (int j = lane; j < ng; j += 32) {
                const Act *ptrs[4] = {a0 + j, a1 + j, a2 + j, a3 + j};
                dot32_m<Q, 4, Signed>(row, j, ptrs, acc,table);
            }
            float v0 = sum(acc[0]), v1 = sum(acc[1]), v2 = sum(acc[2]), v3 = sum(acc[3]);
            if (!lane) {
                y[t0 * P + k0 * w.m + r] = v0;
                y[t1 * P + k1 * w.m + r] = v1;
                y[t2 * P + k2 * w.m + r] = v2;
                y[t3 * P + k3 * w.m + r] = v3;
            }
            off += 4;
        } else if (rem == 3) {
            int t0 = grp->rows[g][off + 0], k0 = grp->ks[g][off + 0];
            int t1 = grp->rows[g][off + 1], k1 = grp->ks[g][off + 1];
            int t2 = grp->rows[g][off + 2], k2 = grp->ks[g][off + 2];
            const Act *a0 = a + t0 * 2048 + k0 * stride_q;
            const Act *a1 = a + t1 * 2048 + k1 * stride_q;
            const Act *a2 = a + t2 * 2048 + k2 * stride_q;
            float acc[3] = {};
            for (int j = lane; j < ng; j += 32) {
                const Act *ptrs[3] = {a0 + j, a1 + j, a2 + j};
                dot32_m<Q, 3, Signed>(row, j, ptrs, acc,table);
            }
            float v0 = sum(acc[0]), v1 = sum(acc[1]), v2 = sum(acc[2]);
            if (!lane) {
                y[t0 * P + k0 * w.m + r] = v0;
                y[t1 * P + k1 * w.m + r] = v1;
                y[t2 * P + k2 * w.m + r] = v2;
            }
            off += 3;
        } else if (rem == 2) {
            int t0 = grp->rows[g][off + 0], k0 = grp->ks[g][off + 0];
            int t1 = grp->rows[g][off + 1], k1 = grp->ks[g][off + 1];
            const Act *a0 = a + t0 * 2048 + k0 * stride_q;
            const Act *a1 = a + t1 * 2048 + k1 * stride_q;
            float acc[2] = {};
            for (int j = lane; j < ng; j += 32) {
                const Act *ptrs[2] = {a0 + j, a1 + j};
                dot32_m<Q, 2, Signed>(row, j, ptrs, acc,table);
            }
            float v0 = sum(acc[0]), v1 = sum(acc[1]);
            if (!lane) {
                y[t0 * P + k0 * w.m + r] = v0;
                y[t1 * P + k1 * w.m + r] = v1;
            }
            off += 2;
        } else {
            int t0 = grp->rows[g][off + 0], k0 = grp->ks[g][off + 0];
            const Act *a0 = a + t0 * 2048 + k0 * stride_q;
            float acc[1] = {};
            for (int j = lane; j < ng; j += 32) {
                const Act *ptrs[1] = {a0 + j};
                dot32_m<Q, 1, Signed>(row, j, ptrs, acc,table);
            }
            float v0 = sum(acc[0]);
            if (!lane) y[t0 * P + k0 * w.m + r] = v0;
            off += 1;
        }
    }
}

// Exact coalesced MXFP4 (type 39) expert kernel for batched rows.
__global__ void linear_exps_grouped_mx(W w, const float *x, float *y, int is_down, const ExpGroups *grp) {
    int g = blockIdx.y;
    if (g >= grp->count) return;
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (r >= w.m) return;
    int lane = threadIdx.x & 31;
    const byte_t *base = is_down ? grp->dn[g] : grp->up[g];
    int deg = grp->deg[g];
    if (!base) {
        if (!lane) {
            for (int c = 0; c < deg; ++c)
                y[grp->rows[g][c] * P + grp->ks[g][c] * w.m + r] = 0.f;
        }
        return;
    }
    const byte_t *row = base + size_t(r) * w.bytes;
    int stride_x = is_down ? w.n : 0;
    int off = 0;
    while (off < deg) {
        int chunk = min(4, deg - off);
        const float *xp[4];
        int ts[4], ks[4];
        for (int c = 0; c < chunk; ++c) {
            ts[c] = grp->rows[g][off + c];
            ks[c] = grp->ks[g][off + c];
            xp[c] = x + ts[c] * P + ks[c] * stride_x;
        }
        float s[4] = {};
        if ((w.bytes & 3) == 0) {
            const unsigned *urow = reinterpret_cast<const unsigned *>(row);
            for (int j = lane; j < w.n / 32; j += 32) {
                const unsigned *b = urow + 4 * j + (j >> 2);
                unsigned rr[5], vv[4];
#pragma unroll
                for (int i = 0; i < 5; i++) rr[i] = b[i];
                int shift = 8 * (j & 3);
                float d = e8m0_to_fp32_half((rr[0] >> shift) & 255);
#pragma unroll
                for (int i = 0; i < 4; i++) vv[i] = __funnelshift_rc(rr[i], rr[i + 1], shift + 8);
#pragma unroll
                for (int k = 0; k < 2; k++) {
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        unsigned p = vv[i] >> (4 * k);
                        unsigned pick = (p & 7) | ((p >> 4) & 0x70) | ((p >> 8) & 0x700) | ((p >> 12) & 0x7000);
                        unsigned mags = __byte_perm(0x03020100, 0x0c080604, pick);
                        unsigned mask = ~__vcmpeq4(p & 0x08080808u, 0);
                        unsigned vals = __vsub4(mags ^ mask, mask);
                        float w0 = d * int8_t(vals), w1 = d * int8_t(vals >> 8),
                              w2 = d * int8_t(vals >> 16), w3 = d * int8_t(vals >> 24);
                        for (int c = 0; c < chunk; ++c) {
                            float4 act = reinterpret_cast<const float4 *>(xp[c] + j * 32)[4 * k + i];
                            s[c] = fmaf(act.x, w0, s[c]);
                            s[c] = fmaf(act.y, w1, s[c]);
                            s[c] = fmaf(act.z, w2, s[c]);
                            s[c] = fmaf(act.w, w3, s[c]);
                        }
                    }
                }
            }
        } else {
            for (int j = lane; j < w.n / 32; j += 32) {
                const auto &b = ((const block_mxfp4 *)row)[j];
                const float d = e8m0_to_fp32_half(b.e);
#pragma unroll
                for (int h = 0; h < 32; h++) {
                    unsigned q = b.qs[h % 16] >> (4 * (h / 16));
                    int mag = int((0xc8643210u >> ((q & 7) * 4)) & 15);
                    float wv = d * ((q & 8) ? -mag : mag);
                    for (int c = 0; c < chunk; ++c) s[c] += xp[c][j * 32 + h] * wv;
                }
            }
        }
        for (int c = 0; c < chunk; ++c) {
            float v = sum(s[c]);
            if (!lane) y[ts[c] * P + ks[c] * w.m + r] = v;
        }
        off += chunk;
    }
}
