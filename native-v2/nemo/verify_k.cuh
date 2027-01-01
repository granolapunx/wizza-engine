// Vectorized 32-bit coalesced K-quant kernels (Q4_K DP4A, bit-exact FP32 Q5_K & Q6_K).
// Direct [tile][blk][u32_word][lane] striping: full 128-byte warp sectors, zero integer division,
// float4 activation loads, and exact XOR reduction trees.

template <int Words32, int NB>
__global__ void transpose_k_u32(const uint32_t *src, uint32_t *dst) {
    __shared__ uint32_t sh[32][Words32 + 1];
    int tile = blockIdx.x, blk = blockIdx.y, t = threadIdx.x;
    const uint32_t *sbase = src + (size_t(tile) * 32 * NB + blk) * Words32;
    for (int idx = t; idx < 32 * Words32; idx += 256) {
        int r = idx / Words32, w = idx % Words32;
        sh[r][w] = sbase[size_t(r) * NB * Words32 + w];
    }
    __syncthreads();
    uint32_t *dbase = dst + (size_t(tile) * NB + blk) * Words32 * 32;
    for (int idx = t; idx < 32 * Words32; idx += 256) {
        int w = idx >> 5, lane = idx & 31;
        dbase[idx] = sh[lane][w];
    }
}

// Q6_K blocks are 210 bytes (2-byte aligned in source). Pack the first 208 bytes as 52 coalesced
// uint32_t words followed by the 32 fp16 scales (64 bytes), keeping exact 6,720 bytes per (tile, blk).
template <int NB>
__global__ void transpose_k_q6(const uint16_t *src, byte_t *dst) {
    __shared__ uint16_t sh[32][106];
    int tile = blockIdx.x, blk = blockIdx.y, t = threadIdx.x;
    const uint16_t *sbase = src + (size_t(tile) * 32 * NB + blk) * 105;
    for (int idx = t; idx < 32 * 105; idx += 256) {
        int r = idx / 105, w = idx % 105;
        sh[r][w] = sbase[size_t(r) * NB * 105 + w];
    }
    __syncthreads();
    byte_t *blk_dst = dst + (size_t(tile) * NB + blk) * 6720;
    uint32_t *dst32 = reinterpret_cast<uint32_t *>(blk_dst);
    for (int idx = t; idx < 32 * 52; idx += 256) {
        int w = idx >> 5, lane = idx & 31;
        dst32[idx] = uint32_t(sh[lane][2 * w]) | (uint32_t(sh[lane][2 * w + 1]) << 16);
    }
    if (t < 32) {
        uint16_t *dst_d = reinterpret_cast<uint16_t *>(blk_dst + 6656);
        dst_d[t] = sh[t][104];
    }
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

// 32-bit coalesced DP4A Q4_K striped kernel (covers n = 1536, 3072, 4096, and 12288 via LOOPS).
template <int NB, int M = 1, int LOOPS = 1>
__global__ void striped_k_q4k_dp4a(W w, const Act *a, float *y) {
    __shared__ float partial[M][NB][32];
    const int j = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 32 + lane;
    int row = w.row(r);
    constexpr int NB_TOTAL = NB * LOOPS;
    const Act *base_a = a + blockIdx.z * M * 2048;
    float s[M] = {};
#pragma unroll 1
    for (int lp = 0; lp < LOOPS; ++lp) {
        int blk = lp * NB + j;
        const uint32_t *base = reinterpret_cast<const uint32_t *>(w.p) +
                               (size_t(row >> 5) * NB_TOTAL + blk) * 36 * 32 + (row & 31);
        uint32_t hdr = base[0];
        const float scale = fp16_to_fp32(uint16_t(hdr));
        const float offset = fp16_to_fp32(uint16_t(hdr >> 16));
        const uint32_t s0 = base[32], s1 = base[64], s2 = base[96];
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            uint8_t a0, b0, a1, b1;
            get_scale_min_k4_reg(2 * p, s0, s1, s2, a0, b0);
            get_scale_min_k4_reg(2 * p + 1, s0, s1, s2, a1, b1);
            int g0 = blk * 8 + 2 * p, g1 = g0 + 1;
            int v0[M] = {}, v1[M] = {};
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                uint32_t q = base[(4 + 8 * p + h) * 32];
                int wlo = int(q & 0x0f0f0f0fu);
                int whi = int((q >> 4) & 0x0f0f0f0fu);
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    v0[t] = __dp4a(wlo, base_a[t * 2048 + g0].q[h], v0[t]);
                    v1[t] = __dp4a(whi, base_a[t * 2048 + g1].q[h], v1[t]);
                }
            }
            float d0 = scale * float(a0), off0 = offset * float(b0);
            float d1 = scale * float(a1), off1 = offset * float(b1);
#pragma unroll
            for (int t = 0; t < M; ++t) {
                const Act &act0 = base_a[t * 2048 + g0];
                const Act &act1 = base_a[t * 2048 + g1];
                int ys0 = int(act0.qsum16[0]) + int(act0.qsum16[1]);
                int ys1 = int(act1.qsum16[0]) + int(act1.qsum16[1]);
                s[t] += (d0 * float(v0[t]) - off0 * float(ys0)) * act0.scale +
                        (d1 * float(v1[t]) - off1 * float(ys1)) * act1.scale;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) partial[t][j][lane] = s[t];
    __syncthreads();
    int pitch = (w.m == V) ? V : P;
    for (int t = j; t < M; t += NB) {
        float res;
        if constexpr (NB == 6) {
            float a0 = partial[t][0][lane] + partial[t][4][lane];
            float a1 = partial[t][1][lane] + partial[t][5][lane];
            res = (a0 + partial[t][2][lane]) + (a1 + partial[t][3][lane]);
        } else if constexpr (NB == 12) {
            float a_[4];
#pragma unroll
            for (int h = 0; h < 4; ++h)
                a_[h] = (partial[t][h][lane] + partial[t][h + 8][lane]) + partial[t][h + 4][lane];
            res = (a_[0] + a_[2]) + (a_[1] + a_[3]);
        } else {
            static_assert(NB == 16);
            float a_[8], b_[4];
#pragma unroll
            for (int h = 0; h < 8; ++h) a_[h] = partial[t][h][lane] + partial[t][h + 8][lane];
#pragma unroll
            for (int h = 0; h < 4; ++h) b_[h] = a_[h] + a_[h + 4];
            res = (b_[0] + b_[2]) + (b_[1] + b_[3]);
        }
        y[(blockIdx.z * M + t) * pitch + r] = res;
    }
}

// 32-bit coalesced exact-FP32 Q5_K (13) and Q6_K (14) striped kernels with float4 activation loads.
// Bit-for-bit identical to scalar generic() across all NB in {6, 12, 16} and M in {1, 2, 3, 4, 8}.
template <int Q, int NB, int M = 1>
__global__ void striped_k(W w, const float *x, float *y) {
    static_assert(Q == 13 || Q == 14);
    __shared__ float partial[M][NB][32];
    const int j = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 32 + lane;
    int row = w.row(r);
    x += blockIdx.z * M * P + j * 256;
    float s[M] = {};
    if constexpr (Q == 13) {
        const uint32_t *base = reinterpret_cast<const uint32_t *>(w.p) +
                               (size_t(row >> 5) * NB + j) * 44 * 32 + (row & 31);
        uint32_t hdr = __ldg(&base[0]);
        const float scale = fp16_to_fp32(uint16_t(hdr));
        const float offset = fp16_to_fp32(uint16_t(hdr >> 16));
        const uint32_t s0 = __ldg(&base[32]), s1 = __ldg(&base[64]), s2 = __ldg(&base[96]);
        uint32_t qh_buf[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) qh_buf[h] = __ldg(&base[(4 + h) * 32]);
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            uint32_t lo_buf[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) lo_buf[h] = __ldg(&base[(12 + 8 * p + h) * 32]);
#pragma unroll 2
            for (int sub = 0; sub < 2; ++sub) {
                int g = 2 * p + sub;
                uint8_t a, b;
                get_scale_min_k4_reg(g, s0, s1, s2, a, b);
                float d = scale * a, off = offset * b;
#pragma unroll 2
                for (int h = 0; h < 8; ++h) {
                    uint32_t lo = lo_buf[h], hi = qh_buf[h];
                    int v0 = int((lo >> (4 * sub)) & 15u) | (int((hi >> g) & 1u) << 4);
                    int v1 = int((lo >> (8 + 4 * sub)) & 15u) | (int((hi >> (8 + g)) & 1u) << 4);
                    int v2 = int((lo >> (16 + 4 * sub)) & 15u) | (int((hi >> (16 + g)) & 1u) << 4);
                    int v3 = int((lo >> (24 + 4 * sub)) & 15u) | (int((hi >> (24 + g)) & 1u) << 4);
                    float w0 = d * v0 - off, w1 = d * v1 - off, w2 = d * v2 - off, w3 = d * v3 - off;
#pragma unroll
                    for (int t = 0; t < M; ++t) {
                        float4 xv = __ldg(reinterpret_cast<const float4 *>(x + t * P + g * 32) + h);
                        s[t] += xv.x * w0;
                        s[t] += xv.y * w1;
                        s[t] += xv.z * w2;
                        s[t] += xv.w * w3;
                    }
                }
            }
        }
    } else {
        const byte_t *blk_ptr = w.p + (size_t(row >> 5) * NB + j) * 6720;
        const uint32_t *base = reinterpret_cast<const uint32_t *>(blk_ptr) + (row & 31);
        const float scale = fp16_to_fp32(reinterpret_cast<const uint16_t *>(blk_ptr + 6656)[row & 31]);
#pragma unroll 1
        for (int hf = 0; hf < 2; ++hf) {
            uint32_t hi_buf[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) hi_buf[h] = base[(32 + hf * 8 + h) * 32];
            uint32_t sc_pair0 = base[(48 + 2 * hf) * 32];
            uint32_t sc_pair1 = base[(49 + 2 * hf) * 32];
#pragma unroll 1
            for (int t_sub = 0; t_sub < 4; ++t_sub) {
                int g = 4 * hf + t_sub;
                uint32_t sc32 = (t_sub < 2) ? sc_pair0 : sc_pair1;
                unsigned sc16 = (t_sub & 1) ? (sc32 >> 16) : (sc32 & 0xffffu);
                float d_lo = scale * int8_t(sc16 & 255u);
                float d_hi = scale * int8_t(sc16 >> 8);
                int lo_shift = 4 * (t_sub >> 1);
                int hi_shift = 2 * t_sub;
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    uint32_t lo = base[(hf * 16 + (t_sub & 1) * 8 + h) * 32];
                    uint32_t hi = hi_buf[h];
                    float d = (h < 4) ? d_lo : d_hi;
                    int v0 = int((lo >> lo_shift) & 15u) | (int((hi >> hi_shift) & 3u) << 4);
                    int v1 = int((lo >> (8 + lo_shift)) & 15u) | (int((hi >> (8 + hi_shift)) & 3u) << 4);
                    int v2 = int((lo >> (16 + lo_shift)) & 15u) | (int((hi >> (16 + hi_shift)) & 3u) << 4);
                    int v3 = int((lo >> (24 + lo_shift)) & 15u) | (int((hi >> (24 + hi_shift)) & 3u) << 4);
                    float w0 = d * (v0 - 32), w1 = d * (v1 - 32), w2 = d * (v2 - 32), w3 = d * (v3 - 32);
#pragma unroll
                    for (int t = 0; t < M; ++t) {
                        float4 xv = reinterpret_cast<const float4 *>(x + t * P + g * 32)[h];
                        s[t] += xv.x * w0;
                        s[t] += xv.y * w1;
                        s[t] += xv.z * w2;
                        s[t] += xv.w * w3;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) partial[t][j][lane] = s[t];
    __syncthreads();
    // Exact XOR reduction tree matching warp sum() with lanes >= NB zero.
    int pitch = (w.m == V) ? V : P;
    for (int t = j; t < M; t += NB) {
        float res;
        if constexpr (NB == 6) {
            float a0 = partial[t][0][lane] + partial[t][4][lane];
            float a1 = partial[t][1][lane] + partial[t][5][lane];
            res = (a0 + partial[t][2][lane]) + (a1 + partial[t][3][lane]);
        } else if constexpr (NB == 12) {
            float a[4];
#pragma unroll
            for (int h = 0; h < 4; ++h)
                a[h] = (partial[t][h][lane] + partial[t][h + 8][lane]) + partial[t][h + 4][lane];
            res = (a[0] + a[2]) + (a[1] + a[3]);
        } else {
            static_assert(NB == 16);
            float a[8], b[4];
#pragma unroll
            for (int h = 0; h < 8; ++h) a[h] = partial[t][h][lane] + partial[t][h + 8][lane];
#pragma unroll
            for (int h = 0; h < 4; ++h) b[h] = a[h] + a[h + 4];
            res = (b[0] + b[2]) + (b[1] + b[3]);
        }
        y[(blockIdx.z * M + t) * pitch + r] = res;
    }
}
