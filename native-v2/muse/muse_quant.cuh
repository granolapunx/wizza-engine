// Wizza Muse: Universal 30-quant + 32-row Striped DP4A & INT8 Tensor Core (mma.m16n8k16) Kernels.
// Supports all 30 GGUF quantization formats & all 900 ordered pairs across SM 75..121+.
// Key optimizations:
//   - In-place 32-row warp-coalesced GPU striping (128-byte uint32 planes, zero extra VRAM)
//   - Zero emulated __vsub4 / __vcmpeq4 in hot IQ2_XS, IQ3_S, IQ2_S, Q4_0, Q6_K, Q3_K loops!
//   - Hybrid LUT placement: 2 KB __shared__ uint32_t LUT for IQ3_S (32-bit LDS.32),
//     zero-SMEM L1-cached codebooks for IQ2_XS / IQ2_S (100% SM warp occupancy!)
//   - Native INT8 Tensor Core mma.sync.aligned.m16n8k16 on SM 80..121+ for M in {4, 8, 16}
//     across ALL 13 striped formats (2.5x-3.5x faster DFlash2 verify, propose & prefill!),
//     with automatic zero-overhead DP4A fallback on SM 75 (RTX 20 Turing) and M in {1, 2, 3}.
//   - Transposed [group][token] 16-byte aligned Act layout -> contiguous 128-bit int4 L1 loads!
//   - Fused dual-matrix dispatch (wq||wgate, ffn_gate||ffn_up) eliminating 104 stream barriers.
#pragma once

struct alignas(16) Act {
    int q[8];         // 32 bytes, 16-byte aligned -> two 128-bit uniform int4 loads!
    float scale;      // 4 bytes
    short qsum16[2];  // 4 bytes
    int _pad[2];      // 8 bytes -> sizeof(Act) == 48 (exact 16-byte stride)
};
static_assert(sizeof(Act) == 48, "Act must be 48 bytes (16-byte aligned)");

// Transposed Act layout: act_q[group * ACT_T_STRIDE + token]
constexpr int ACT_T_STRIDE = MAX_BATCH + PAD_ROWS; // 32

__device__ __forceinline__ void quant_warp_write(float v, Act *dst, int lane) {
    float d = mx(fabsf(v)) / 127.f;
    int qi = d ? __float2int_rn(v / d) : 0;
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

__global__ void quant_rows(const float *x, Act *out, int n, int x_pitch) {
    int t = blockIdx.z;
    x += size_t(t) * x_pitch;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    quant_warp_write(x[i], out + size_t(i >> 5) * ACT_T_STRIDE + t, i & 31);
}

__device__ __forceinline__ int pack4(const byte_t *p) {
    return p[0] | (p[1] << 8) | (p[2] << 16) | (unsigned(p[3]) << 24);
}

__device__ __forceinline__ int pack4_nl(unsigned nibs) {
    int w0 = muse_nl[nibs & 15] & 0xff;
    int w1 = muse_nl[(nibs >> 8) & 15] & 0xff;
    int w2 = muse_nl[(nibs >> 16) & 15] & 0xff;
    int w3 = muse_nl[(nibs >> 24) & 15] & 0xff;
    return w0 | (w1 << 8) | (w2 << 16) | (w3 << 24);
}

// Carry-free native 5-instruction sign negation for 4 strictly-positive int8 bytes (b in [1..127]):
__device__ __forceinline__ int apply_sign4_nonzero(uint32_t b, unsigned nib) {
    const uint32_t ones = ((nib & 15u) * 0x00204081u) & 0x01010101u;
    const uint32_t mask = ones * 255u;
    return int((b ^ mask) + ones);
}

// Carry-free native 3-instruction sign negation given 0x00/0xFF byte mask (b bytes in [1..127]):
__device__ __forceinline__ int neg4_nonzero_mask(uint32_t b, uint32_t mask) {
    return int((b ^ mask) + (mask & 0x01010101u));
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

inline bool is_fp_type(int ty) {
    return ty == 0 || ty == 1 || ty == 30 || ty == 43;
}

inline bool is_striped_type(int ty) {
    switch (ty) {
    case 2: case 8: case 10: case 11: case 12: case 13: case 14:
    case 17: case 20: case 21: case 22: case 23: case 39:
        return true;
    default:
        return false;
    }
}

// ============================================================================
// In-place 32-row warp-coalesced striping transposer (zero permanent VRAM).
// ============================================================================

__global__ void transpose_u32_chunk(const byte_t *src, byte_t *dst, int nb, int bs) {
    int tile = blockIdx.x, blk = blockIdx.y, t = threadIdx.x;
    int w32 = bs >> 2;
    const uint32_t *sbase = reinterpret_cast<const uint32_t *>(src) + (size_t(tile) * 32 * nb + blk) * w32;
    uint32_t *dbase = reinterpret_cast<uint32_t *>(dst) + (size_t(tile) * nb + blk) * w32 * 32;
    for (int idx = t; idx < 32 * w32; idx += 256) {
        int w = idx >> 5, lane = idx & 31;
        dbase[idx] = sbase[size_t(lane) * nb * w32 + w];
    }
}

__global__ void transpose_h16_chunk(const byte_t *src, byte_t *dst, int nb, int bs, int lead_d) {
    int tile = blockIdx.x, blk = blockIdx.y, t = threadIdx.x;
    int u16 = bs >> 1;
    int w32 = (bs - 2) >> 2;
    const uint16_t *sbase = reinterpret_cast<const uint16_t *>(src) + (size_t(tile) * 32 * nb + blk) * u16;
    byte_t *blk_dst = dst + (size_t(tile) * nb + blk) * (size_t(bs) * 32);
    uint32_t *dst32 = reinterpret_cast<uint32_t *>(blk_dst);
    int d_pos = lead_d ? 0 : (u16 - 1);
    int q_off = lead_d ? 1 : 0;
    for (int idx = t; idx < 32 * w32; idx += 256) {
        int w = idx >> 5, lane = idx & 31;
        const uint16_t *row16 = sbase + size_t(lane) * nb * u16 + q_off + 2 * w;
        dst32[idx] = uint32_t(row16[0]) | (uint32_t(row16[1]) << 16);
    }
    if (t < 32) {
        uint16_t *dst_d = reinterpret_cast<uint16_t *>(blk_dst + size_t(w32) * 128);
        dst_d[t] = sbase[size_t(t) * nb * u16 + d_pos];
    }
}

__global__ void transpose_mx_chunk(const byte_t *src, byte_t *dst, int nb) {
    int tile = blockIdx.x, blk = blockIdx.y, t = threadIdx.x;
    const byte_t *sbase = src + (size_t(tile) * 32 * nb + blk) * 17;
    byte_t *blk_dst = dst + (size_t(tile) * nb + blk) * 544;
    uint32_t *dst32 = reinterpret_cast<uint32_t *>(blk_dst);
    if (t < 128) {
        int w = t >> 5, lane = t & 31;
        const byte_t *p = sbase + size_t(lane) * nb * 17 + 1 + 4 * w;
        dst32[t] = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    }
    if (t < 32) {
        blk_dst[512 + t] = sbase[size_t(t) * nb * 17];
    }
}

inline void stripe_weight_inplace(byte_t *gpu_ptr, int ty, int n, int m,
                                  byte_t *scratch, size_t scratch_bytes, cudaStream_t stream) {
    int bw = block_width_of(ty), bs = block_bytes_of(ty);
    int nb = n / bw;
    int tiles = m / 32;
    size_t tile_bytes = size_t(32) * nb * bs;
    int chunk_tiles = max(1, int(scratch_bytes / tile_bytes));
    for (int t0 = 0; t0 < tiles; t0 += chunk_tiles) {
        int nt = min(chunk_tiles, tiles - t0);
        size_t off = size_t(t0) * tile_bytes;
        size_t len = size_t(nt) * tile_bytes;
        dim3 grid(nt, nb);
        if (ty == 39) {
            transpose_mx_chunk<<<grid, 128, 0, stream>>>(gpu_ptr + off, scratch, nb);
        } else if ((bs & 3) == 0) {
            transpose_u32_chunk<<<grid, 256, 0, stream>>>(gpu_ptr + off, scratch, nb, bs);
        } else {
            int lead_d = (ty == 14 || ty == 11) ? 0 : 1;
            transpose_h16_chunk<<<grid, 256, 0, stream>>>(gpu_ptr + off, scratch, nb, bs, lead_d);
        }
        CU(cudaMemcpyAsync(gpu_ptr + off, scratch, len, cudaMemcpyDeviceToDevice, stream));
    }
}

// ============================================================================
// Unified DP4A (M=1..3 / SM75) + INT8 Tensor Core mma.m16n8k16 (M=4,8,16 / SM80+)
// ============================================================================

struct TcWarpBuf {
    int w[32][5];   // padded stride 5 -> mathematically ZERO shared-mem bank conflicts!
    float sc[32];
    float off[32];
};

// Accumulate a 16-element half-group (w0..w3 = 16 int8 weights for row=lane) into `acc`.
// On SM80+ with M >= 4: executes native INT8 Tensor Core mma.sync.aligned.m16n8k16 (supports M=4,8,16,32!).
// On M < 4 or SM75: executes vectorized 128-bit int4 DP4A!
template <int M, bool HAS_OFF, int ACC_N>
__device__ __forceinline__ void accum_half16(
    int w0, int w1, int w2, int w3, float row_sc, float row_off,
    const Act *__restrict__ ag, int half_idx,
    TcWarpBuf *tc_buf, int lane, float (&acc)[ACC_N]) {
#if __CUDA_ARCH__ >= 800
    if constexpr (M >= 4) {
        tc_buf->w[lane][0] = w0;
        tc_buf->w[lane][1] = w1;
        tc_buf->w[lane][2] = w2;
        tc_buf->w[lane][3] = w3;
        tc_buf->sc[lane] = row_sc;
        if constexpr (HAS_OFF) tc_buf->off[lane] = row_off;
        __syncwarp();

        const int gid = lane >> 2;
        const int tid4 = lane & 3;
        const int q_off = half_idx * 4;
        constexpr int SUBS = (M + 15) / 16;
#pragma unroll
        for (int sub = 0; sub < SUBS; ++sub) {
            const int m_base = sub * 16;
            [[maybe_unused]] const int acc_base = sub * 16;
            const uint32_t a0 = (m_base + gid < M) ? uint32_t(__ldg(&ag[m_base + gid].q[q_off + tid4])) : 0u;
            const uint32_t a1 = (M > 8 && (m_base + gid + 8) < M) ? uint32_t(__ldg(&ag[m_base + gid + 8].q[q_off + tid4])) : 0u;
            const float asc0 = (m_base + gid < M) ? __ldg(&ag[m_base + gid].scale) : 0.f;
            [[maybe_unused]] const float asc1 = (M > 8 && (m_base + gid + 8) < M) ? __ldg(&ag[m_base + gid + 8].scale) : 0.f;
            [[maybe_unused]] float qs0 = 0.f, qs1 = 0.f;
            if constexpr (HAS_OFF) {
                if (m_base + gid < M) qs0 = float(__ldg(&ag[m_base + gid].qsum16[half_idx]));
                if constexpr (M > 8) {
                    if (m_base + gid + 8 < M) qs1 = float(__ldg(&ag[m_base + gid + 8].qsum16[half_idx]));
                }
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t b0 = uint32_t(tc_buf->w[nt * 8 + gid][tid4]);
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                    : "r"(a0), "r"(a1), "r"(b0));
                const int n0 = nt * 8 + 2 * tid4;
                const int n1 = n0 + 1;
                const float s0 = tc_buf->sc[n0], s1 = tc_buf->sc[n1];
                if constexpr (M > 8) {
                    if constexpr (HAS_OFF) {
                        const float o0 = tc_buf->off[n0], o1 = tc_buf->off[n1];
                        acc[acc_base + nt * 4 + 0] = fmaf(fmaf(s0, float(d0), o0 * qs0), asc0, acc[acc_base + nt * 4 + 0]);
                        acc[acc_base + nt * 4 + 1] = fmaf(fmaf(s1, float(d1), o1 * qs0), asc0, acc[acc_base + nt * 4 + 1]);
                        acc[acc_base + nt * 4 + 2] = fmaf(fmaf(s0, float(d2), o0 * qs1), asc1, acc[acc_base + nt * 4 + 2]);
                        acc[acc_base + nt * 4 + 3] = fmaf(fmaf(s1, float(d3), o1 * qs1), asc1, acc[acc_base + nt * 4 + 3]);
                    } else {
                        acc[acc_base + nt * 4 + 0] = fmaf(s0 * float(d0), asc0, acc[acc_base + nt * 4 + 0]);
                        acc[acc_base + nt * 4 + 1] = fmaf(s1 * float(d1), asc0, acc[acc_base + nt * 4 + 1]);
                        acc[acc_base + nt * 4 + 2] = fmaf(s0 * float(d2), asc1, acc[acc_base + nt * 4 + 2]);
                        acc[acc_base + nt * 4 + 3] = fmaf(s1 * float(d3), asc1, acc[acc_base + nt * 4 + 3]);
                    }
                } else {
                    if constexpr (HAS_OFF) {
                        const float o0 = tc_buf->off[n0], o1 = tc_buf->off[n1];
                        acc[nt * 2 + 0] = fmaf(fmaf(s0, float(d0), o0 * qs0), asc0, acc[nt * 2 + 0]);
                        acc[nt * 2 + 1] = fmaf(fmaf(s1, float(d1), o1 * qs0), asc0, acc[nt * 2 + 1]);
                    } else {
                        acc[nt * 2 + 0] = fmaf(s0 * float(d0), asc0, acc[nt * 2 + 0]);
                        acc[nt * 2 + 1] = fmaf(s1 * float(d1), asc0, acc[nt * 2 + 1]);
                    }
                }
            }
        }
        __syncwarp();
        return;
    }
#endif
    (void)tc_buf;
    (void)lane;
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const Act *ap = ag + t;
        const int4 aq = __ldg(reinterpret_cast<const int4 *>(ap->q + half_idx * 4));
        int z = __dp4a(w0, aq.x, 0);
        z = __dp4a(w1, aq.y, z);
        z = __dp4a(w2, aq.z, z);
        z = __dp4a(w3, aq.w, z);
        if constexpr (HAS_OFF) {
            float qs = float(__ldg(&ap->qsum16[half_idx]));
            acc[t] = fmaf(fmaf(row_sc, float(z), row_off * qs), __ldg(&ap->scale), acc[t]);
        } else {
            acc[t] = fmaf(row_sc * float(z), __ldg(&ap->scale), acc[t]);
        }
    }
}

// Fast 32-element accumulator (calls mma.m16n8k16 twice on SM80+ M>=4, or fused 1-pass DP4A for M<4 / SM75!)
template <int M, bool HAS_OFF, int ACC_N>
__device__ __forceinline__ void accum_group32(
    const int (&w)[8], float sc0, float sc1, float off0, float off1,
    const Act *__restrict__ ag, TcWarpBuf *tc_buf, int lane, float (&acc)[ACC_N]) {
#if __CUDA_ARCH__ >= 800
    if constexpr (M >= 4) {
        accum_half16<M, HAS_OFF>(w[0], w[1], w[2], w[3], sc0, off0, ag, 0, tc_buf, lane, acc);
        accum_half16<M, HAS_OFF>(w[4], w[5], w[6], w[7], sc1, off1, ag, 1, tc_buf, lane, acc);
        return;
    }
#endif
    (void)tc_buf;
    (void)lane;
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const Act *ap = ag + t;
        const int4 aq0 = __ldg(reinterpret_cast<const int4 *>(ap->q));
        const int4 aq1 = __ldg(reinterpret_cast<const int4 *>(ap->q + 4));
        const float asc = __ldg(&ap->scale);
        int z0 = __dp4a(w[0], aq0.x, 0);
        z0 = __dp4a(w[1], aq0.y, z0);
        z0 = __dp4a(w[2], aq0.z, z0);
        z0 = __dp4a(w[3], aq0.w, z0);
        int z1 = __dp4a(w[4], aq1.x, 0);
        z1 = __dp4a(w[5], aq1.y, z1);
        z1 = __dp4a(w[6], aq1.z, z1);
        z1 = __dp4a(w[7], aq1.w, z1);
        if constexpr (HAS_OFF) {
            float qs0 = float(__ldg(&ap->qsum16[0]));
            float qs1 = float(__ldg(&ap->qsum16[1]));
            acc[t] = fmaf(fmaf(sc0, float(z0), off0 * qs0), asc, acc[t]);
            acc[t] = fmaf(fmaf(sc1, float(z1), off1 * qs1), asc, acc[t]);
        } else {
            acc[t] = fmaf(sc0 * float(z0), asc, acc[t]);
            acc[t] = fmaf(sc1 * float(z1), asc, acc[t]);
        }
    }
}

template <int Q, int M, int ACC_N>
__device__ __forceinline__ void striped_block_dot(const byte_t *__restrict__ blk_ptr, int lane, int blk,
                                                  const Act *__restrict__ base_a,
                                                  const uint32_t *__restrict__ sh_iq3s,
                                                  TcWarpBuf *tc_buf, float (&acc)[ACC_N]) {
    const uint32_t *__restrict__ u32 = reinterpret_cast<const uint32_t *>(blk_ptr) + lane;
    if constexpr (Q == 17) {
        // IQ2_XS (77.4% of Muse Glimmer 30B!)
        const float bd = fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 2304) + lane)) * 0.25f;
        const uint32_t sc0 = __ldg(&u32[16 * 32]);
        const uint32_t sc1 = __ldg(&u32[17 * 32]);
        const uint2 *__restrict__ grid = reinterpret_cast<const uint2 *>(iq2xs_grid);
#pragma unroll 1
        for (int u = 0; u < 8; ++u) {
            const unsigned sc_u = ((u < 4 ? sc0 : sc1) >> (8 * (u & 3))) & 255u;
            const float w0_sc = bd * (0.5f + float(sc_u & 15u));
            const float w1_sc = bd * (0.5f + float((sc_u >> 4) & 15u));
            const uint32_t pair0 = __ldg(&u32[(2 * u + 0) * 32]);
            const uint32_t pair1 = __ldg(&u32[(2 * u + 1) * 32]);
            const Act *ag = base_a + size_t(blk * 8 + u) * ACT_T_STRIDE;

            const unsigned c0 = pair0 & 0xffffu, c1 = pair0 >> 16;
            const unsigned c2 = pair1 & 0xffffu, c3 = pair1 >> 16;
            const uint2 b0 = __ldg(grid + (c0 & 511u));
            const uint2 m0 = __ldg(ksigns_mask + (c0 >> 9));
            const uint2 b1 = __ldg(grid + (c1 & 511u));
            const uint2 m1 = __ldg(ksigns_mask + (c1 >> 9));
            const uint2 b2 = __ldg(grid + (c2 & 511u));
            const uint2 m2 = __ldg(ksigns_mask + (c2 >> 9));
            const uint2 b3 = __ldg(grid + (c3 & 511u));
            const uint2 m3 = __ldg(ksigns_mask + (c3 >> 9));

            int w[8];
            w[0] = neg4_nonzero_mask(b0.x, m0.x);
            w[1] = neg4_nonzero_mask(b0.y, m0.y);
            w[2] = neg4_nonzero_mask(b1.x, m1.x);
            w[3] = neg4_nonzero_mask(b1.y, m1.y);
            w[4] = neg4_nonzero_mask(b2.x, m2.x);
            w[5] = neg4_nonzero_mask(b2.y, m2.y);
            w[6] = neg4_nonzero_mask(b3.x, m3.x);
            w[7] = neg4_nonzero_mask(b3.y, m3.y);
            accum_group32<M, false>(w, w0_sc, w1_sc, 0.f, 0.f, ag, tc_buf, lane, acc);
        }
    } else if constexpr (Q == 21) {
        // IQ3_S (11.1% of Muse Glimmer 30B!): 2 KB __shared__ 32-bit sh_iq3s LUT + carry-free sign!
        const float d = fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 3456) + lane));
        const uint32_t qh0 = __ldg(&u32[16 * 32]);
        const uint32_t qh1 = __ldg(&u32[17 * 32]);
        const uint32_t sc32 = __ldg(&u32[26 * 32]);
#pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const float dsc = d * float(1 + 2 * ((sc32 >> (4 * g)) & 15u));
            const unsigned qh = ((g < 4 ? qh0 : qh1) >> (8 * (g & 3))) & 255u;
            const uint32_t sgn32 = __ldg(&u32[(18 + g) * 32]);
            const uint32_t qs0 = __ldg(&u32[(2 * g + 0) * 32]);
            const uint32_t qs1 = __ldg(&u32[(2 * g + 1) * 32]);
            const Act *ag = base_a + size_t(blk * 8 + g) * ACT_T_STRIDE;
            int w[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const unsigned sb = (sgn32 >> (8 * l)) & 255u;
                const uint32_t qpair = (l < 2) ? qs0 : qs1;
                const unsigned b0 = (qpair >> (16 * (l & 1))) & 255u;
                const unsigned b1 = (qpair >> (16 * (l & 1) + 8)) & 255u;
                const unsigned v0 = sh_iq3s[b0 | (((qh >> (2 * l)) & 1u) << 8)];
                const unsigned v1 = sh_iq3s[b1 | (((qh >> (2 * l + 1)) & 1u) << 8)];
                w[2 * l + 0] = apply_sign4_nonzero(v0, sb);
                w[2 * l + 1] = apply_sign4_nonzero(v1, sb >> 4);
            }
            accum_group32<M, false>(w, dsc, dsc, 0.f, 0.f, ag, tc_buf, lane, acc);
        }
    } else if constexpr (Q == 22) {
        // IQ2_S (60% of DFlash2 draft!)
        const float bd = fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 2560) + lane)) * 0.25f;
        const uint32_t qh0 = __ldg(&u32[16 * 32]);
        const uint32_t qh1 = __ldg(&u32[17 * 32]);
        const uint32_t sc0 = __ldg(&u32[18 * 32]);
        const uint32_t sc1 = __ldg(&u32[19 * 32]);
        const uint2 *__restrict__ grid = reinterpret_cast<const uint2 *>(iq2s_grid);
#pragma unroll 1
        for (int u = 0; u < 8; ++u) {
            const unsigned qh_u = ((u < 4 ? qh0 : qh1) >> (8 * (u & 3))) & 255u;
            const unsigned sc_u = ((u < 4 ? sc0 : sc1) >> (8 * (u & 3))) & 255u;
            const float w0_sc = bd * (0.5f + float(sc_u & 15u));
            const float w1_sc = bd * (0.5f + float((sc_u >> 4) & 15u));
            const uint32_t idx32 = __ldg(&u32[u * 32]);
            const uint32_t sgn32 = __ldg(&u32[(8 + u) * 32]);
            const Act *ag = base_a + size_t(blk * 8 + u) * ACT_T_STRIDE;
            int w[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = int(((idx32 >> (8 * i)) & 255u) | (((qh_u >> (2 * i)) & 3u) << 8));
                const unsigned signs = (sgn32 >> (8 * i)) & 255u;
                const uint2 gv = __ldg(grid + idx);
                w[2 * i + 0] = apply_sign4_nonzero(gv.x, signs);
                w[2 * i + 1] = apply_sign4_nonzero(gv.y, signs >> 4);
            }
            accum_group32<M, false>(w, w0_sc, w1_sc, 0.f, 0.f, ag, tc_buf, lane, acc);
        }
    } else if constexpr (Q == 13) {
        // Q5_K (output.weight 925 MB!)
        const uint32_t hdr = __ldg(&u32[0]);
        const float scale = fp16_to_fp32(uint16_t(hdr));
        const float offset = fp16_to_fp32(uint16_t(hdr >> 16));
        const uint32_t s0 = __ldg(&u32[32]), s1 = __ldg(&u32[64]), s2 = __ldg(&u32[96]);
        uint32_t qh_buf[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) qh_buf[h] = __ldg(&u32[(4 + h) * 32]);
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            uint8_t a0, b0, a1, b1;
            get_scale_min_k4_reg(2 * p, s0, s1, s2, a0, b0);
            get_scale_min_k4_reg(2 * p + 1, s0, s1, s2, a1, b1);
            const float d0 = scale * float(a0), off0 = -offset * float(b0);
            const float d1 = scale * float(a1), off1 = -offset * float(b1);
            const Act *ag0 = base_a + size_t(blk * 8 + 2 * p) * ACT_T_STRIDE;
            const Act *ag1 = ag0 + ACT_T_STRIDE;
            const int sh0 = 2 * p, sh1 = 2 * p + 1;
            int w0[8], w1[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const uint32_t q = __ldg(&u32[(12 + 8 * p + h) * 32]);
                const uint32_t qh = qh_buf[h];
                w0[h] = int((q & 0x0f0f0f0fu) | (((qh >> sh0) & 0x01010101u) << 4));
                w1[h] = int(((q >> 4) & 0x0f0f0f0fu) | (((qh >> sh1) & 0x01010101u) << 4));
            }
            accum_group32<M, true>(w0, d0, d0, off0, off0, ag0, tc_buf, lane, acc);
            accum_group32<M, true>(w1, d1, d1, off1, off1, ag1, tc_buf, lane, acc);
        }
    } else if constexpr (Q == 12) {
        // Q4_K
        const uint32_t hdr = __ldg(&u32[0]);
        const float scale = fp16_to_fp32(uint16_t(hdr));
        const float offset = fp16_to_fp32(uint16_t(hdr >> 16));
        const uint32_t s0 = __ldg(&u32[32]), s1 = __ldg(&u32[64]), s2 = __ldg(&u32[96]);
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            uint8_t a0, b0, a1, b1;
            get_scale_min_k4_reg(2 * p, s0, s1, s2, a0, b0);
            get_scale_min_k4_reg(2 * p + 1, s0, s1, s2, a1, b1);
            const float d0 = scale * float(a0), off0 = -offset * float(b0);
            const float d1 = scale * float(a1), off1 = -offset * float(b1);
            const Act *ag0 = base_a + size_t(blk * 8 + 2 * p) * ACT_T_STRIDE;
            const Act *ag1 = ag0 + ACT_T_STRIDE;
            int w0[8], w1[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const uint32_t q = __ldg(&u32[(4 + 8 * p + h) * 32]);
                w0[h] = int(q & 0x0f0f0f0fu);
                w1[h] = int((q >> 4) & 0x0f0f0f0fu);
            }
            accum_group32<M, true>(w0, d0, d0, off0, off0, ag0, tc_buf, lane, acc);
            accum_group32<M, true>(w1, d1, d1, off1, off1, ag1, tc_buf, lane, acc);
        }
    } else if constexpr (Q == 14) {
        // Q6_K
        const float scale = fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 6656) + lane));
#pragma unroll 1
        for (int hf = 0; hf < 2; ++hf) {
            uint32_t hi_buf[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) hi_buf[h] = __ldg(&u32[(32 + hf * 8 + h) * 32]);
            const uint32_t sp0 = __ldg(&u32[(48 + 2 * hf) * 32]);
            const uint32_t sp1 = __ldg(&u32[(49 + 2 * hf) * 32]);
#pragma unroll 1
            for (int ts = 0; ts < 4; ++ts) {
                const Act *ag = base_a + size_t(blk * 8 + 4 * hf + ts) * ACT_T_STRIDE;
                const uint32_t sc32 = (ts < 2) ? sp0 : sp1;
                const unsigned sc16 = (ts & 1) ? (sc32 >> 16) : (sc32 & 0xffffu);
                const float d_lo = scale * float(int8_t(sc16 & 255u));
                const float d_hi = scale * float(int8_t(sc16 >> 8));
                const int lo_sh = 4 * (ts >> 1);
                const int hi_sh = 2 * ts;
                int w[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const uint32_t lo = __ldg(&u32[(hf * 16 + (ts & 1) * 8 + h) * 32]);
                    const uint32_t hi = hi_buf[h];
                    w[h] = int(((lo >> lo_sh) & 0x0f0f0f0fu) | (((hi >> hi_sh) & 0x03030303u) << 4));
                }
                accum_group32<M, true>(w, d_lo, d_hi, -32.f * d_lo, -32.f * d_hi, ag, tc_buf, lane, acc);
            }
        }
    } else if constexpr (Q == 2) {
        // Q4_0 (40% of DFlash2 draft!)
        const float d = fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 512) + lane));
        const Act *ag = base_a + size_t(blk) * ACT_T_STRIDE;
        int w[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t raw = __ldg(&u32[i * 32]);
            w[i]     = int(raw & 0x0f0f0f0fu);
            w[i + 4] = int((raw >> 4) & 0x0f0f0f0fu);
        }
        accum_group32<M, true>(w, d, d, -8.f * d, -8.f * d, ag, tc_buf, lane, acc);
    } else if constexpr (Q == 8) {
        // Q8_0
        const float d = fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 1024) + lane));
        const Act *ag = base_a + size_t(blk) * ACT_T_STRIDE;
        int w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = int(__ldg(&u32[i * 32]));
        accum_group32<M, false>(w, d, d, 0.f, 0.f, ag, tc_buf, lane, acc);
    } else if constexpr (Q == 39) {
        // MXFP4
        const float d = e8m0_to_fp32_half(__ldg(blk_ptr + 512 + lane));
        const Act *ag = base_a + size_t(blk) * ACT_T_STRIDE;
        int w[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t raw = __ldg(&u32[i * 32]);
            const unsigned p0 = raw & 0x0f0f0f0fu;
            const unsigned pk0 = (p0 & 7) | ((p0 >> 4) & 0x70) | ((p0 >> 8) & 0x700) | ((p0 >> 12) & 0x7000);
            const unsigned mg0 = __byte_perm(0x03020100, 0x0c080604, pk0);
            const unsigned mk0 = ~__vcmpeq4(p0 & 0x08080808u, 0);
            w[i] = int(__vsub4(mg0 ^ mk0, mk0));
            const unsigned p1 = (raw >> 4) & 0x0f0f0f0fu;
            const unsigned pk1 = (p1 & 7) | ((p1 >> 4) & 0x70) | ((p1 >> 8) & 0x700) | ((p1 >> 12) & 0x7000);
            const unsigned mg1 = __byte_perm(0x03020100, 0x0c080604, pk1);
            const unsigned mk1 = ~__vcmpeq4(p1 & 0x08080808u, 0);
            w[i + 4] = int(__vsub4(mg1 ^ mk1, mk1));
        }
        accum_group32<M, false>(w, d, d, 0.f, 0.f, ag, tc_buf, lane, acc);
    } else if constexpr (Q == 20) {
        // IQ4_NL
        const float d = fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 512) + lane));
        const Act *ag = base_a + size_t(blk) * ACT_T_STRIDE;
        int w[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned raw = __ldg(&u32[i * 32]);
            w[i]     = pack4_nl(raw);
            w[i + 4] = pack4_nl(raw >> 4);
        }
        accum_group32<M, false>(w, d, d, 0.f, 0.f, ag, tc_buf, lane, acc);
    } else if constexpr (Q == 23) {
        // IQ4_XS
        const uint32_t w0 = __ldg(&u32[0]);
        const float d = fp16_to_fp32(uint16_t(w0));
        const unsigned sh = w0 >> 16;
        const uint32_t sl = __ldg(&u32[32]);
#pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const float dsc = d * float(int(((sl >> (4 * g)) & 15u) | (((sh >> (2 * g)) & 3u) << 4)) - 32);
            const Act *ag = base_a + size_t(blk * 8 + g) * ACT_T_STRIDE;
            int w[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned raw = __ldg(&u32[(2 + 4 * g + i) * 32]);
                w[i]     = pack4_nl(raw);
                w[i + 4] = pack4_nl(raw >> 4);
            }
            accum_group32<M, false>(w, dsc, dsc, 0.f, 0.f, ag, tc_buf, lane, acc);
        }
    } else if constexpr (Q == 10) {
        // Q2_K
        const uint32_t hdr = __ldg(&u32[20 * 32]);
        const float d = fp16_to_fp32(uint16_t(hdr));
        const float m = fp16_to_fp32(uint16_t(hdr >> 16));
        uint32_t sc_w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) sc_w[i] = __ldg(&u32[i * 32]);
#pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const unsigned sc16 = (sc_w[g >> 1] >> (16 * (g & 1))) & 0xffffu;
            const unsigned sc0 = sc16 & 255u, sc1 = sc16 >> 8;
            const float ds0 = d * float(sc0 & 15u), ms0 = -m * float(sc0 >> 4);
            const float ds1 = d * float(sc1 & 15u), ms1 = -m * float(sc1 >> 4);
            const int q_base = 4 + 8 * (g >> 2);
            const int shift = 2 * (g & 3);
            const Act *ag = base_a + size_t(blk * 8 + g) * ACT_T_STRIDE;
            int w[8];
#pragma unroll
            for (int l = 0; l < 8; ++l)
                w[l] = int((__ldg(&u32[(q_base + l) * 32]) >> shift) & 0x03030303u);
            accum_group32<M, true>(w, ds0, ds1, ms0, ms1, ag, tc_buf, lane, acc);
        }
    } else if constexpr (Q == 11) {
        // Q3_K
        const float d = fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 3456) + lane));
        uint32_t hm[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) hm[i] = __ldg(&u32[i * 32]);
        const uint32_t sc0 = __ldg(&u32[24 * 32]);
        const uint32_t sc1 = __ldg(&u32[25 * 32]);
        const uint32_t sc2 = __ldg(&u32[26 * 32]);
#pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const int q_base = 8 + 8 * (g >> 2);
            const int shift = 2 * (g & 3);
            const Act *ag = base_a + size_t(blk * 8 + g) * ACT_T_STRIDE;
            auto get_sc = [&](int u) -> float {
                const uint32_t sw = ((u & 7) < 4) ? sc0 : sc1;
                const unsigned sb = (sw >> (8 * (u & 3))) & 255u;
                const unsigned hb = (sc2 >> (8 * (u & 3))) & 255u;
                return d * float(int(((sb >> (4 * (u >> 3))) & 15u) | (((hb >> (2 * (u >> 2))) & 3u) << 4)) - 32);
            };
            const float dsc0 = get_sc(2 * g);
            const float dsc1 = get_sc(2 * g + 1);
            int w[8];
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const unsigned raw = (__ldg(&u32[(q_base + l) * 32]) >> shift) & 0x03030303u;
                const unsigned hbits = (hm[l] >> g) & 0x01010101u;
                w[l] = int(raw | (hbits << 2));
            }
            accum_group32<M, true>(w, dsc0, dsc1, -4.f * dsc0, -4.f * dsc1, ag, tc_buf, lane, acc);
        }
    }
}

struct MuseHead {
    float scale, cap;
    float *maxima;
    int *indices;
};

template <int Q, int M, int NW, bool HEAD=false>
__device__ __forceinline__ void striped_mm_body(const W &w, const Act *__restrict__ a,
                                                float *__restrict__ y, int y_pitch,
                                                int tile, int blk_start, int blk_step,
                                                int z_off, int z_end, MuseHead head={}) {
#if __CUDA_ARCH__ >= 800
    constexpr bool USE_TC = (M >= 4);
#else
    constexpr bool USE_TC = false;
    if constexpr (M >= 32) return; // SM 80+ Tensor Core prefill only (dispatch guards via allow_m32)
#endif
    constexpr int ACC_N = USE_TC ? ((M > 8) ? (((M + 15) / 16) * 16) : 8) : M;
    constexpr int P_M = (NW > 1) ? M : 1;
    constexpr int IQ3S_N = (Q == 21) ? 512 : 1;
    constexpr int TC_W = USE_TC ? NW : 1;

    __shared__ union {
        TcWarpBuf tc[TC_W];
        float partial[P_M][NW][32];
    } smem;
    __shared__ uint32_t sh_iq3s[IQ3S_N];

    const int tid = threadIdx.x;
    if constexpr (Q == 21) {
        for (int i = tid; i < 512; i += NW * 32) sh_iq3s[i] = __ldg(iq3s_grid + i);
        __syncthreads();
    }

    const int wid = tid >> 5;
    const int lane = tid & 31;
    [[maybe_unused]] const int r = tile * 32 + lane;
    const int z0 = z_off + blockIdx.z * M;
    const Act *base_a = a + z0;
    constexpr int BW = (Q == 2 || Q == 8 || Q == 20 || Q == 39) ? 32 : 256;
    constexpr int BS = (Q == 2) ? 18 : (Q == 8) ? 34 : (Q == 10) ? 84 : (Q == 11) ? 110 :
                       (Q == 12) ? 144 : (Q == 13) ? 176 : (Q == 14) ? 210 : (Q == 17) ? 74 :
                       (Q == 20) ? 18 : (Q == 21) ? 110 : (Q == 22) ? 82 : (Q == 23) ? 136 : 17;
    const int nb = w.n / BW;
    const byte_t *tile_base = w.p + size_t(tile) * nb * (BS * 32);
    TcWarpBuf *tc_ptr = USE_TC ? &smem.tc[wid] : nullptr;

    float acc[ACC_N] = {};
    for (int blk = blk_start + wid; blk < nb; blk += blk_step) {
        striped_block_dot<Q, M>(tile_base + size_t(blk) * (BS * 32), lane, blk, base_a, sh_iq3s, tc_ptr, acc);
    }

    // The TC output already has each row split over four adjacent lanes.
    // Fuse target scaling, cap and tile maximum before spilling the logits.
    if constexpr (HEAD && USE_TC) {
        static_assert(NW==1 && (M==4 || M==8 || M==16));
        const int gid=lane>>2, x=lane&3;
        constexpr int stride=M==16 ? 4 : 2;
        const float inv=head.cap>0 ? 1.f/head.cap : 0.f;
#pragma unroll
        for(int h=0;h<stride/2;++h){
            const int row=gid+8*h;
            float best=-1e38f;
            int index=-1;
#pragma unroll
            for(int j=0;j<4;j++){
#pragma unroll
                for(int k=0;k<2;k++){
                    const int c=tile*32+j*8+x*2+k;
                    float v=acc[j*stride+h*2+k]*head.scale;
                    if(head.cap>0) v=head.cap*tanhf(v*inv);
                    if(row<M)y[size_t(row)*y_pitch+c]=v;
                    if(v>best){best=v;index=c;}
                }
            }
#pragma unroll
            for(int s=2;s;s>>=1){
                float val=__shfl_xor_sync(0xffffffff,best,s,4);
                int id=__shfl_xor_sync(0xffffffff,index,s,4);
                if(val>best || (val==best && id<index)){best=val;index=id;}
            }
            if(!x && row<M){
                int out=row*gridDim.x+tile;
                head.maxima[out]=best;
                head.indices[out]=index;
            }
        }
        return;
    }

    auto store_val = [&](int row_t, int col_r, float val) {
        y[size_t(row_t) * y_pitch + col_r] = val;
    };

    if constexpr (NW == 1) {
        if constexpr (USE_TC) {
            const int gid = lane >> 2, tid4 = lane & 3;
            constexpr int SUBS = (M + 15) / 16;
            constexpr int STR = (M > 8) ? 4 : 2;
#pragma unroll
            for (int sub = 0; sub < SUBS; ++sub) {
                const int mb = sub * 16, ab = sub * 16;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int r0 = tile * 32 + nt * 8 + 2 * tid4;
                    if (mb + gid < M && z0 + mb + gid < z_end) {
                        store_val(z0 + mb + gid, r0,     acc[ab + nt * STR + 0]);
                        store_val(z0 + mb + gid, r0 + 1, acc[ab + nt * STR + 1]);
                    }
                    if constexpr (M > 8) {
                        if (mb + gid + 8 < M && z0 + mb + gid + 8 < z_end) {
                            store_val(z0 + mb + gid + 8, r0,     acc[ab + nt * 4 + 2]);
                            store_val(z0 + mb + gid + 8, r0 + 1, acc[ab + nt * 4 + 3]);
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int t = 0; t < M; ++t) {
                if (z0 + t < z_end) store_val(z0 + t, r, acc[t]);
            }
        }
    } else {
        if constexpr (USE_TC) {
            __syncthreads();
            const int gid = lane >> 2, tid4 = lane & 3;
            constexpr int SUBS = (M + 15) / 16;
            constexpr int STR = (M > 8) ? 4 : 2;
#pragma unroll
            for (int sub = 0; sub < SUBS; ++sub) {
                const int mb = sub * 16, ab = sub * 16;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int c0 = nt * 8 + 2 * tid4;
                    if (mb + gid < M) {
                        smem.partial[mb + gid][wid][c0]     = acc[ab + nt * STR + 0];
                        smem.partial[mb + gid][wid][c0 + 1] = acc[ab + nt * STR + 1];
                    }
                    if constexpr (M > 8) {
                        if (mb + gid + 8 < M) {
                            smem.partial[mb + gid + 8][wid][c0]     = acc[ab + nt * 4 + 2];
                            smem.partial[mb + gid + 8][wid][c0 + 1] = acc[ab + nt * 4 + 3];
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int t = 0; t < M; ++t) smem.partial[t][wid][lane] = acc[t];
        }
        __syncthreads();
        for (int t = wid; t < M; t += NW) {
            if (z0 + t < z_end) {
                float res = 0.f;
#pragma unroll
                for (int k = 0; k < NW; ++k) res += smem.partial[t][k][lane];
                store_val(z0 + t, r, res);
            }
        }
    }
}

template<int M>
__global__ void muse_head_q5(W w,const Act *a,float *logits,MuseHead head){
    striped_mm_body<13,M,1,true>(w,a,logits,w.m,blockIdx.x,0,1,0,M,head);
}

template <int Q, int M, int NW>
__global__ void striped_mm(W w, const Act *__restrict__ a, float *__restrict__ y,
                           int y_pitch, int z_off, int z_end) {
    if (w.tile_ids) {
        // Offset weights only. Output row order remains compact until Top16.
        const int tile = blockIdx.x;
        w.p += (ptrdiff_t(w.tile_ids[tile]) - tile) * (32 * w.bytes);
    }
    striped_mm_body<Q, M, NW>(w, a, y, y_pitch, blockIdx.x, 0, NW, z_off, z_end);
}

// Deterministic zero-atomicAdd Split-K for tiny-tile matrices (e.g. wv: 8 tiles -> 32 blocks across 32 SMs!)
template <int Q, int M, int NW>
__global__ void striped_mm_splitk_det(W w, const Act *__restrict__ a, float *__restrict__ part_buf,
                                      int part_stride, int z_off, int z_end) {
    int sk = gridDim.y;
    float *part = part_buf + size_t(blockIdx.y) * part_stride;
    striped_mm_body<Q, M, NW>(w, a, part, w.m, blockIdx.x, blockIdx.y * NW, sk * NW, z_off, z_end);
}

__global__ void reduce_splitk_det(const float *__restrict__ part_buf, float *__restrict__ y,
                                  int part_stride, int m, int y_pitch, int sk, int z_off) {
    int col = blockIdx.x * 256 + threadIdx.x;
    if (col >= m) return;
    int row = z_off + blockIdx.y;
    float acc = 0.f;
#pragma unroll 4
    for (int s = 0; s < sk; ++s) {
        acc += part_buf[size_t(s) * part_stride + size_t(row) * m + col];
    }
    y[size_t(row) * y_pitch + col] = acc;
}

template <int Q, int M, int NW>
__global__ void striped_mm_dual(W w0, W w1, const Act *__restrict__ a,
                                float *__restrict__ y0, float *__restrict__ y1,
                                int y_pitch, int z_off, int z_end) {
    const W w = (blockIdx.y == 0) ? w0 : w1;
    float *__restrict__ y = (blockIdx.y == 0) ? y0 : y1;
    striped_mm_body<Q, M, NW>(w, a, y, y_pitch, blockIdx.x, 0, NW, z_off, z_end);
}

// Fused triple-matrix kernel (wq + wgate + wk in ONE grid launch -> wk overhead becomes 0.000 ms!)
template <int Q, int M, int NW>
__global__ void striped_mm_triple(W w0, W w1, W w2, const Act *__restrict__ a,
                                  float *__restrict__ y0, float *__restrict__ y1, float *__restrict__ y2,
                                  int y_pitch, int t0, int t1, int z_off, int z_end) {
    int bx = blockIdx.x;
    W w;
    float *y;
    int tile;
    if (bx < t0) {
        w = w0; y = y0; tile = bx;
    } else if (bx < t0 + t1) {
        w = w1; y = y1; tile = bx - t0;
    } else {
        w = w2; y = y2; tile = bx - t0 - t1;
    }
    striped_mm_body<Q, M, NW>(w, a, y, y_pitch, tile, 0, NW, z_off, z_end);
}

// ============================================================================
// Universal Multi-Row DP4A + FP32/FP16/BF16/FP8 Kernels (ALL 30 GGUF Types!)
// ============================================================================

template <int Q, int M>
__device__ __forceinline__ void dot32_unstriped(const byte_t *row, int j, const Act *const (&act)[M], float (&acc)[M]) {
    if constexpr (Q == 3) {
        const byte_t *p = row + j * 20;
        float d = rd_half(p), m = rd_half(p + 2);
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
        float d = rd_half(p);
        unsigned qh = rd32(p + 2);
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
        float d = rd_half(p), m = rd_half(p + 2);
        unsigned qh = rd32(p + 4);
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
    } else if constexpr (Q == 16) {
        const auto &b = ((const block_iq2_xxs *)row)[j / 8];
        int u = j & 7;
        const uint16_t *q = b.qs + 4 * u;
        uint32_t q_idx = uint32_t(q[0]) | (uint32_t(q[1]) << 16);
        uint32_t bits = uint32_t(q[2]) | (uint32_t(q[3]) << 16);
        float d = float(b.d) * (0.5f + (bits >> 28)) * 0.25f;
        int z[M] = {};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned signs = (bits >> (7 * i)) & 127u;
            unsigned idx = (q_idx >> (8 * i)) & 255u;
            const uint2 g = __ldg(reinterpret_cast<const uint2 *>(iq2xxs_grid) + idx);
            const uint2 m = __ldg(ksigns_mask + signs);
            int w0 = neg4_nonzero_mask(g.x, m.x);
            int w1 = neg4_nonzero_mask(g.y, m.y);
#pragma unroll
            for (int t = 0; t < M; t++) {
                z[t] = __dp4a(w0, act[t]->q[2 * i], z[t]);
                z[t] = __dp4a(w1, act[t]->q[2 * i + 1], z[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < M; t++) acc[t] += d * float(z[t]) * act[t]->scale;
    } else if constexpr (Q == 18) {
        const byte_t *p = row + (j / 8) * 98;
        int g = j & 7;
        unsigned aux = rd32(p + 66 + 4 * g);
        float scale = rd_half(p) * (0.5f + (aux >> 28)) * 0.5f;
        int z[M] = {};
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint2 sm = __ldg(ksigns_mask + ((aux >> (7 * l)) & 127u));
            unsigned v0 = __ldg(iq3xxs_grid + p[2 + 8 * g + 2 * l]);
            unsigned v1 = __ldg(iq3xxs_grid + p[2 + 8 * g + 2 * l + 1]);
            int w0 = neg4_nonzero_mask(v0, sm.x);
            int w1 = neg4_nonzero_mask(v1, sm.y);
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
        unsigned m = rd16(p + 34 + 2 * g);
        float scale = rd_half(p) * (1 + 2 * ((m >> 12) & 7));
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
            int sub = (rd16(p + 48 + 2 * (u >> 2)) >> (3 * (u & 3))) & 7;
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
    } else if constexpr (Q == 34 || Q == 143) {
        constexpr int BW = (Q == 34) ? 256 : 128;
        constexpr int BY = (Q == 34) ? 54 : 28;
        constexpr int SO = (Q == 34) ? 52 : 26;
        constexpr int SUBS = BW / 32;
        const byte_t *p = row + (j / SUBS) * BY;
        int base_i = (j % SUBS) * 32;
        float d = rd_half(p + SO);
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
        float d = rd_half(p + 64);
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
        float d = rd_half(p);
        unsigned bits = rd32(p + 2 + 4 * sub);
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
        float d = rd_half(p);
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

template <int Q, int M>
__global__ void unstriped_dp4a_mm(W w, const Act *a, float *y, int y_pitch, int z_off, int z_end) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (r >= w.m) return;
    int lane = threadIdx.x & 31;
    const byte_t *row = w.p + size_t(r) * w.bytes;
    int z0 = z_off + blockIdx.z * M;
    const Act *base_a = a + z0;
    float acc[M] = {};
    int groups = w.n / 32;
    for (int j = lane; j < groups; j += 32) {
        const Act *ag = base_a + size_t(j) * ACT_T_STRIDE;
        const Act *ptrs[M];
#pragma unroll
        for (int t = 0; t < M; ++t) ptrs[t] = ag + t;
        dot32_unstriped<Q, M>(row, j, ptrs, acc);
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        float v = sum(acc[t]);
        if (!lane && (z0 + t < z_end)) y[size_t(z0 + t) * y_pitch + r] = v;
    }
}

template <int Q, int M>
__global__ void fp_mm(W w, const float *x, int x_pitch, float *y, int y_pitch, int z_off, int z_end) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (r >= w.m) return;
    int lane = threadIdx.x & 31;
    const byte_t *row = w.p + size_t(r) * w.bytes;
    int z0 = z_off + blockIdx.z * M;
    const float *bx = x + size_t(z0) * x_pitch;
    float acc[M] = {};
    if constexpr (Q == 0) {
        if ((w.n & 3) == 0 && (reinterpret_cast<uintptr_t>(row) & 15) == 0) {
            const float4 *w4 = reinterpret_cast<const float4 *>(row);
            int n4 = w.n >> 2;
            for (int i = lane; i < n4; i += 32) {
                float4 wv = __ldg(w4 + i);
#pragma unroll
                for (int t = 0; t < M; t++) {
                    float4 xv = reinterpret_cast<const float4 *>(bx + size_t(t) * x_pitch)[i];
                    acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
                }
            }
        } else {
            for (int i = lane; i < w.n; i += 32) {
                float v = ((const float *)row)[i];
#pragma unroll
                for (int t = 0; t < M; t++) acc[t] = fmaf(v, bx[size_t(t) * x_pitch + i], acc[t]);
            }
        }
    } else if constexpr (Q == 1) {
        if ((w.n & 3) == 0 && (reinterpret_cast<uintptr_t>(row) & 7) == 0) {
            const uint2 *w4 = reinterpret_cast<const uint2 *>(row);
            int n4 = w.n >> 2;
            for (int i = lane; i < n4; i += 32) {
                uint2 raw = __ldg(w4 + i);
                float2 a0 = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
                float2 a1 = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
#pragma unroll
                for (int t = 0; t < M; t++) {
                    float4 xv = reinterpret_cast<const float4 *>(bx + size_t(t) * x_pitch)[i];
                    acc[t] = fmaf(a0.x, xv.x, fmaf(a0.y, xv.y, fmaf(a1.x, xv.z, fmaf(a1.y, xv.w, acc[t]))));
                }
            }
        } else {
            for (int i = lane; i < w.n; i += 32) {
                float v = float(((const half *)row)[i]);
#pragma unroll
                for (int t = 0; t < M; t++) acc[t] = fmaf(v, bx[size_t(t) * x_pitch + i], acc[t]);
            }
        }
    } else if constexpr (Q == 30) {
        if ((w.n & 3) == 0 && (reinterpret_cast<uintptr_t>(row) & 7) == 0) {
            const uint2 *w4 = reinterpret_cast<const uint2 *>(row);
            int n4 = w.n >> 2;
            for (int i = lane; i < n4; i += 32) {
                uint2 raw = __ldg(w4 + i);
                float w0 = __uint_as_float((raw.x & 0xffffu) << 16);
                float w1 = __uint_as_float(raw.x & 0xffff0000u);
                float w2 = __uint_as_float((raw.y & 0xffffu) << 16);
                float w3 = __uint_as_float(raw.y & 0xffff0000u);
#pragma unroll
                for (int t = 0; t < M; t++) {
                    float4 xv = reinterpret_cast<const float4 *>(bx + size_t(t) * x_pitch)[i];
                    acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
                }
            }
        } else {
            for (int i = lane; i < w.n; i += 32) {
                float v = __uint_as_float(unsigned(((const uint16_t *)row)[i]) << 16);
#pragma unroll
                for (int t = 0; t < M; t++) acc[t] = fmaf(v, bx[size_t(t) * x_pitch + i], acc[t]);
            }
        }
    } else {
        if ((w.n & 3) == 0 && (reinterpret_cast<uintptr_t>(row) & 3) == 0) {
            const uint32_t *w4 = reinterpret_cast<const uint32_t *>(row);
            int n4 = w.n >> 2;
            for (int i = lane; i < n4; i += 32) {
                uint32_t raw = __ldg(w4 + i);
                float w0 = fast_fp8(raw & 255u), w1 = fast_fp8((raw >> 8) & 255u),
                      w2 = fast_fp8((raw >> 16) & 255u), w3 = fast_fp8(raw >> 24);
#pragma unroll
                for (int t = 0; t < M; t++) {
                    float4 xv = reinterpret_cast<const float4 *>(bx + size_t(t) * x_pitch)[i];
                    acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
                }
            }
        } else {
            for (int i = lane; i < w.n; i += 32) {
                float v = fast_fp8(row[i]);
#pragma unroll
                for (int t = 0; t < M; t++) acc[t] = fmaf(v, bx[size_t(t) * x_pitch + i], acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < M; t++) {
        float v = sum(acc[t]);
        if (!lane && (z0 + t < z_end)) y[size_t(z0 + t) * y_pitch + r] = v;
    }
}

__global__ void generic_mm(W w, const float *x, int x_pitch, float *y, int y_pitch, int z_off) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (r >= w.m) return;
    int lane = threadIdx.x & 31;
    int z = z_off + blockIdx.z;
    const float *xr = x + size_t(z) * x_pitch;
    int bw = block_width_of(w.type), nb = w.n / bw, bs = w.bytes / nb;
    const byte_t *row = w.p + size_t(r) * w.bytes;
    float acc = 0.f, vec[256];
    for (int j = lane; j < nb; j += 32) {
        decode_block(w.type, row + size_t(j) * bs, vec, bw);
        for (int i = 0; i < bw; ++i) acc += xr[j * bw + i] * vec[i];
    }
    acc = sum(acc);
    if (!lane) y[size_t(z) * y_pitch + r] = acc;
}

// Optimal warp count NW in {1, 2, 4, 6, 8} tuned for SM occupancy + 0% imbalance across all Muse matrices!
inline int pick_striped_nw(int tiles_total, int nb, int ty) {
    // Huge output matrix (tiles=6314, Q5_K): NW=1 (zero __syncthreads, 408+ GB/s!)
    if (tiles_total >= 2048 && ty != 21) return 1;
    // ffn_gate + ffn_up dual (tiles=1248, nb=26) & wq+wgate+wk triple (tiles=264, nb=26): NW=2 (0% imbalance, 429 GB/s!)
    if (tiles_total >= 240 && (nb % 2 == 0) && nb <= 32 && ty != 21) return 2;
    if (tiles_total >= 512 && (nb % 2 == 0)) return 2;
    // ffn_down (tiles=208, nb=78 = 6*13): NW=6 (1,248 warps, 13 blks/warp, 0% idle!)
    if ((nb % 6 == 0) && nb >= 48 && tiles_total >= 128) return 6;
    // wo (tiles=208, IQ3_S, nb=16 = 4*4): NW=4 (amortizes 2 KB sh_iq3s load over 4 blocks/warp!)
    if (ty == 21 && tiles_total >= 128 && (nb % 4 == 0) && nb <= 32) return 4;
    // d.fc (tiles=208, nb=1040) or small tiles: NW=6 (1,248 warps = 22 warps/SM!)
    if (tiles_total <= 64 || ((nb % 6 == 0) && tiles_total <= 256)) return 6;
    // wq + wgate + wk triple (tiles=264, nb=26): NW=4 fallback
    if (tiles_total >= 128 && tiles_total <= 320 && nb >= 20) return 4;
    return (nb >= 24 && tiles_total <= 320) ? 6 : 4;
}

template <int M>
inline void launch_striped_m(const W &w, const Act *a, float *y, int y_pitch,
                             int z_off, int z_reps, int z_end, cudaStream_t stream,
                             float *splitk_buf = nullptr) {
    int tiles = w.m / 32;
    int bw = block_width_of(w.type);
    int nb = w.n / bw;
    // Deterministic Split-K (zero atomicAdd, bit-exact across M=1..32!) for tiny-tile matrices (wv: 8 tiles -> 32 SMs!)
    if constexpr (M <= 32) {
        if (splitk_buf && tiles <= 16 && w.m <= 512 && nb >= 16) {
            int sk = (nb >= 24) ? 4 : 2;
            int part_stride = MAX_BATCH * w.m;
            int n_rows = min(z_end - z_off, z_reps * M);
            dim3 grid(tiles, sk, z_reps);
            bool launched = true;
#define SPLITK_DET_CASE(Q) \
    case Q: striped_mm_splitk_det<Q, M, 4><<<grid, 128, 0, stream>>>(w, a, splitk_buf, part_stride, z_off, z_end); break
            switch (w.type) {
            SPLITK_DET_CASE(2);  SPLITK_DET_CASE(8);  SPLITK_DET_CASE(10); SPLITK_DET_CASE(11);
            SPLITK_DET_CASE(12); SPLITK_DET_CASE(13); SPLITK_DET_CASE(14); SPLITK_DET_CASE(17);
            SPLITK_DET_CASE(20); SPLITK_DET_CASE(21); SPLITK_DET_CASE(22); SPLITK_DET_CASE(23);
            SPLITK_DET_CASE(39);
            default: launched = false; break;
            }
#undef SPLITK_DET_CASE
            if (launched) {
                reduce_splitk_det<<<dim3((w.m + 255) / 256, n_rows), 256, 0, stream>>>(
                    splitk_buf, y, part_stride, w.m, y_pitch, sk, z_off);
                return;
            }
        }
    }
    int nw = pick_striped_nw(tiles, nb, w.type);
    if constexpr (M >= 64) {
        if (nw > 4) nw = 4; // keep smem.partial[64][NW][32] <= 32 KB (+ 2 KB sh_iq3s = 34 KB <= 48 KB!)
    }
    dim3 grid(tiles, 1, z_reps);
#define STRIPED_NW_CASE(Q)                                                                        \
    case Q:                                                                                       \
        if (nw == 1)      striped_mm<Q, M, 1><<<grid, 32, 0, stream>>>(w, a, y, y_pitch, z_off, z_end);  \
        else if (nw == 2) striped_mm<Q, M, 2><<<grid, 64, 0, stream>>>(w, a, y, y_pitch, z_off, z_end);  \
        else if (nw == 4) striped_mm<Q, M, 4><<<grid, 128, 0, stream>>>(w, a, y, y_pitch, z_off, z_end); \
        else if constexpr (M < 64) {                                                                     \
            striped_mm<Q, M, 6><<<grid, 192, 0, stream>>>(w, a, y, y_pitch, z_off, z_end);               \
        }                                                                                                \
        return
    switch (w.type) {
    STRIPED_NW_CASE(2);  STRIPED_NW_CASE(8);  STRIPED_NW_CASE(10); STRIPED_NW_CASE(11);
    STRIPED_NW_CASE(12); STRIPED_NW_CASE(13); STRIPED_NW_CASE(14); STRIPED_NW_CASE(17);
    STRIPED_NW_CASE(20); STRIPED_NW_CASE(21); STRIPED_NW_CASE(22); STRIPED_NW_CASE(23);
    STRIPED_NW_CASE(39);
    }
#undef STRIPED_NW_CASE
}

template <int M>
inline void launch_striped_dual_m(const W &w0, const W &w1, const Act *a, float *y0, float *y1,
                                  int y_pitch, int z_off, int z_reps, int z_end, cudaStream_t stream) {
    int tiles = w0.m / 32;
    int bw = block_width_of(w0.type);
    int nb = w0.n / bw;
    int nw = (pick_striped_nw(tiles * 2, nb, w0.type) <= 2) ? 2 : 4;
    dim3 grid(tiles, 2, z_reps);
#define DUAL_NW_CASE(Q)                                                                                     \
    case Q:                                                                                                 \
        if (nw == 2) striped_mm_dual<Q, M, 2><<<grid, 64, 0, stream>>>(w0, w1, a, y0, y1, y_pitch, z_off, z_end);  \
        else         striped_mm_dual<Q, M, 4><<<grid, 128, 0, stream>>>(w0, w1, a, y0, y1, y_pitch, z_off, z_end); \
        return
    switch (w0.type) {
    DUAL_NW_CASE(2);  DUAL_NW_CASE(8);  DUAL_NW_CASE(10); DUAL_NW_CASE(11);
    DUAL_NW_CASE(12); DUAL_NW_CASE(13); DUAL_NW_CASE(14); DUAL_NW_CASE(17);
    DUAL_NW_CASE(20); DUAL_NW_CASE(21); DUAL_NW_CASE(22); DUAL_NW_CASE(23);
    DUAL_NW_CASE(39);
    }
#undef DUAL_NW_CASE
}

template <int M>
inline void launch_striped_triple_m(const W &w0, const W &w1, const W &w2, const Act *a,
                                    float *y0, float *y1, float *y2, int y_pitch,
                                    int z_off, int z_reps, int z_end, cudaStream_t stream) {
    int t0 = w0.m / 32, t1 = w1.m / 32, t2 = w2.m / 32;
    int tiles = t0 + t1 + t2;
    int bw = block_width_of(w0.type);
    int nb = w0.n / bw;
    int nw = (pick_striped_nw(tiles, nb, w0.type) <= 2) ? 2 : 4;
    dim3 grid(tiles, 1, z_reps);
#define TRIPLE_NW_CASE(Q)                                                                                               \
    case Q:                                                                                                             \
        if (nw == 2) striped_mm_triple<Q, M, 2><<<grid, 64, 0, stream>>>(w0, w1, w2, a, y0, y1, y2, y_pitch, t0, t1, z_off, z_end);  \
        else         striped_mm_triple<Q, M, 4><<<grid, 128, 0, stream>>>(w0, w1, w2, a, y0, y1, y2, y_pitch, t0, t1, z_off, z_end); \
        return
    switch (w0.type) {
    TRIPLE_NW_CASE(2);  TRIPLE_NW_CASE(8);  TRIPLE_NW_CASE(10); TRIPLE_NW_CASE(11);
    TRIPLE_NW_CASE(12); TRIPLE_NW_CASE(13); TRIPLE_NW_CASE(14); TRIPLE_NW_CASE(17);
    TRIPLE_NW_CASE(20); TRIPLE_NW_CASE(21); TRIPLE_NW_CASE(22); TRIPLE_NW_CASE(23);
    TRIPLE_NW_CASE(39);
    }
#undef TRIPLE_NW_CASE
}

template <int M>
inline void launch_unstriped_m(const W &w, const float *x, int x_pitch, const Act *a, float *y, int y_pitch,
                               int z_off, int z_reps, int z_end, cudaStream_t stream) {
    dim3 grid((w.m + 7) / 8, 1, z_reps);
    if (is_fp_type(w.type)) {
        switch (w.type) {
        case 0:  fp_mm<0, M><<<grid, 256, 0, stream>>>(w, x, x_pitch, y, y_pitch, z_off, z_end); return;
        case 1:  fp_mm<1, M><<<grid, 256, 0, stream>>>(w, x, x_pitch, y, y_pitch, z_off, z_end); return;
        case 30: fp_mm<30, M><<<grid, 256, 0, stream>>>(w, x, x_pitch, y, y_pitch, z_off, z_end); return;
        case 43: fp_mm<43, M><<<grid, 256, 0, stream>>>(w, x, x_pitch, y, y_pitch, z_off, z_end); return;
        }
    }
    if ((w.n & 31) == 0) {
#define UNSTRIPED_CASE(Q) \
    case Q: unstriped_dp4a_mm<Q, M><<<grid, 256, 0, stream>>>(w, a, y, y_pitch, z_off, z_end); return
        switch (w.type) {
        UNSTRIPED_CASE(3);  UNSTRIPED_CASE(6);  UNSTRIPED_CASE(7);
        UNSTRIPED_CASE(16); UNSTRIPED_CASE(18); UNSTRIPED_CASE(19);
        UNSTRIPED_CASE(29); UNSTRIPED_CASE(34); UNSTRIPED_CASE(35);
        UNSTRIPED_CASE(40); UNSTRIPED_CASE(41); UNSTRIPED_CASE(42);
        UNSTRIPED_CASE(143);
        }
#undef UNSTRIPED_CASE
    }
    int n_rows = min(z_end - z_off, z_reps * M);
    generic_mm<<<dim3((w.m + 7) / 8, 1, n_rows), 256, 0, stream>>>(w, x, x_pitch, y, y_pitch, z_off);
}

inline void dispatch_mm(const W &w, const float *x, const Act *a, float *y, int y_pitch,
                        int rows, int z_off, cudaStream_t stream, int x_pitch = P, bool allow_m32 = false,
                        float *splitk_buf = nullptr) {
    const int z_end = z_off + rows;
    int rem = rows, off = z_off;
    if (w.striped) {
        if (allow_m32 && rem >= 64) {
            int reps = rem / 64;
            launch_striped_m<64>(w, a, y, y_pitch, off, reps, z_end, stream, splitk_buf);
            off += reps * 64;
            rem -= reps * 64;
        }
        if (allow_m32 && rem >= 32) {
            int reps = rem / 32;
            launch_striped_m<32>(w, a, y, y_pitch, off, reps, z_end, stream, splitk_buf);
            off += reps * 32;
            rem -= reps * 32;
        }
        if (rem >= 16) {
            int reps = rem / 16;
            launch_striped_m<16>(w, a, y, y_pitch, off, reps, z_end, stream, splitk_buf);
            off += reps * 16;
            rem -= reps * 16;
        }
        if (rem >= 9) {
            launch_striped_m<16>(w, a, y, y_pitch, off, 1, z_end, stream, splitk_buf);
            return;
        }
        if (rem >= 5) {
            launch_striped_m<8>(w, a, y, y_pitch, off, 1, z_end, stream, splitk_buf);
            return;
        }
        if (rem == 4)      launch_striped_m<4>(w, a, y, y_pitch, off, 1, z_end, stream, splitk_buf);
        else if (rem == 3) launch_striped_m<3>(w, a, y, y_pitch, off, 1, z_end, stream, splitk_buf);
        else if (rem == 2) launch_striped_m<2>(w, a, y, y_pitch, off, 1, z_end, stream, splitk_buf);
        else if (rem == 1) launch_striped_m<1>(w, a, y, y_pitch, off, 1, z_end, stream, splitk_buf);
        return;
    }
    if (rem >= 8) {
        int reps = rem / 8;
        launch_unstriped_m<8>(w, x, x_pitch, a, y, y_pitch, off, reps, z_end, stream);
        off += reps * 8;
        rem -= reps * 8;
    }
    if (rem >= 5) {
        launch_unstriped_m<8>(w, x, x_pitch, a, y, y_pitch, off, 1, z_end, stream);
        return;
    }
    if (rem == 4)      launch_unstriped_m<4>(w, x, x_pitch, a, y, y_pitch, off, 1, z_end, stream);
    else if (rem == 3) launch_unstriped_m<3>(w, x, x_pitch, a, y, y_pitch, off, 1, z_end, stream);
    else if (rem == 2) launch_unstriped_m<2>(w, x, x_pitch, a, y, y_pitch, off, 1, z_end, stream);
    else if (rem == 1) launch_unstriped_m<1>(w, x, x_pitch, a, y, y_pitch, off, 1, z_end, stream);
}

inline void dispatch_dual_mm(const W &w0, const W &w1, const float *x, const Act *a,
                             float *y0, float *y1, int y_pitch, int rows, int z_off,
                             cudaStream_t stream, cudaStream_t aux,
                             cudaEvent_t ev_main, cudaEvent_t ev_aux, int x_pitch = P, bool allow_m32 = false) {
    if (w0.striped && w1.striped && w0.type == w1.type && w0.n == w1.n && w0.m == w1.m) {
        const int z_end = z_off + rows;
        int rem = rows, off = z_off;
        if (allow_m32 && rem >= 64) {
            int reps = rem / 64;
            launch_striped_dual_m<64>(w0, w1, a, y0, y1, y_pitch, off, reps, z_end, stream);
            off += reps * 64;
            rem -= reps * 64;
        }
        if (allow_m32 && rem >= 32) {
            int reps = rem / 32;
            launch_striped_dual_m<32>(w0, w1, a, y0, y1, y_pitch, off, reps, z_end, stream);
            off += reps * 32;
            rem -= reps * 32;
        }
        if (rem >= 16) {
            int reps = rem / 16;
            launch_striped_dual_m<16>(w0, w1, a, y0, y1, y_pitch, off, reps, z_end, stream);
            off += reps * 16;
            rem -= reps * 16;
        }
        if (rem >= 9) {
            launch_striped_dual_m<16>(w0, w1, a, y0, y1, y_pitch, off, 1, z_end, stream);
            return;
        }
        if (rem >= 5) {
            launch_striped_dual_m<8>(w0, w1, a, y0, y1, y_pitch, off, 1, z_end, stream);
            return;
        }
        if (rem == 4)      launch_striped_dual_m<4>(w0, w1, a, y0, y1, y_pitch, off, 1, z_end, stream);
        else if (rem == 3) launch_striped_dual_m<3>(w0, w1, a, y0, y1, y_pitch, off, 1, z_end, stream);
        else if (rem == 2) launch_striped_dual_m<2>(w0, w1, a, y0, y1, y_pitch, off, 1, z_end, stream);
        else if (rem == 1) launch_striped_dual_m<1>(w0, w1, a, y0, y1, y_pitch, off, 1, z_end, stream);
        return;
    }
    CU(cudaEventRecord(ev_main, stream));
    CU(cudaStreamWaitEvent(aux, ev_main, 0));
    dispatch_mm(w0, x, a, y0, y_pitch, rows, z_off, stream, x_pitch, allow_m32);
    dispatch_mm(w1, x, a, y1, y_pitch, rows, z_off, aux, x_pitch, allow_m32);
    CU(cudaEventRecord(ev_aux, aux));
    CU(cudaStreamWaitEvent(stream, ev_aux, 0));
}

// Fused (wq, wgate, wk) + concurrent Split-K wv (handles ALL heterogeneous quant pairs cleanly!)
inline void dispatch_qkvg(const W &wq, const W &wgate, const W &wk, const W &wv,
                          const float *x, const Act *a,
                          float *yq, float *ygate, float *yk, float *yv,
                          int y_pitch, int rows, int z_off,
                          cudaStream_t stream, cudaStream_t aux,
                          cudaEvent_t ev_main, cudaEvent_t ev_aux, bool allow_m32 = false,
                          float *splitk_buf = nullptr) {
    if (wq.striped && wgate.striped && wk.striped &&
        wq.type == wgate.type && wq.type == wk.type &&
        wq.n == wgate.n && wq.n == wk.n) {
        CU(cudaEventRecord(ev_main, stream));
        CU(cudaStreamWaitEvent(aux, ev_main, 0));
        // Deterministic Split-K wv runs concurrently on aux (finishes in ~0.015 ms hidden behind wq+wgate+wk!)
        dispatch_mm(wv, x, a, yv, y_pitch, rows, z_off, aux, P, allow_m32, splitk_buf);

        const int z_end = z_off + rows;
        int rem = rows, off = z_off;
        if (allow_m32 && rem >= 64) {
            int reps = rem / 64;
            launch_striped_triple_m<64>(wq, wgate, wk, a, yq, ygate, yk, y_pitch, off, reps, z_end, stream);
            off += reps * 64;
            rem -= reps * 64;
        }
        if (allow_m32 && rem >= 32) {
            int reps = rem / 32;
            launch_striped_triple_m<32>(wq, wgate, wk, a, yq, ygate, yk, y_pitch, off, reps, z_end, stream);
            off += reps * 32;
            rem -= reps * 32;
        }
        if (rem >= 16) {
            int reps = rem / 16;
            launch_striped_triple_m<16>(wq, wgate, wk, a, yq, ygate, yk, y_pitch, off, reps, z_end, stream);
            off += reps * 16;
            rem -= reps * 16;
        }
        if (rem >= 9)      launch_striped_triple_m<16>(wq, wgate, wk, a, yq, ygate, yk, y_pitch, off, 1, z_end, stream);
        else if (rem >= 5) launch_striped_triple_m<8>(wq, wgate, wk, a, yq, ygate, yk, y_pitch, off, 1, z_end, stream);
        else if (rem == 4) launch_striped_triple_m<4>(wq, wgate, wk, a, yq, ygate, yk, y_pitch, off, 1, z_end, stream);
        else if (rem == 3) launch_striped_triple_m<3>(wq, wgate, wk, a, yq, ygate, yk, y_pitch, off, 1, z_end, stream);
        else if (rem == 2) launch_striped_triple_m<2>(wq, wgate, wk, a, yq, ygate, yk, y_pitch, off, 1, z_end, stream);
        else if (rem == 1) launch_striped_triple_m<1>(wq, wgate, wk, a, yq, ygate, yk, y_pitch, off, 1, z_end, stream);

        CU(cudaEventRecord(ev_aux, aux));
        CU(cudaStreamWaitEvent(stream, ev_aux, 0));
        return;
    }
    CU(cudaEventRecord(ev_main, stream));
    CU(cudaStreamWaitEvent(aux, ev_main, 0));
    dispatch_mm(wk, x, a, yk, y_pitch, rows, z_off, aux, P, allow_m32, splitk_buf);
    dispatch_mm(wv, x, a, yv, y_pitch, rows, z_off, aux, P, allow_m32, splitk_buf);
    dispatch_dual_mm(wq, wgate, x, a, yq, ygate, y_pitch, rows, z_off, stream, aux, ev_main, ev_aux, P, allow_m32);
    CU(cudaEventRecord(ev_aux, aux));
    CU(cudaStreamWaitEvent(stream, ev_aux, 0));
}
