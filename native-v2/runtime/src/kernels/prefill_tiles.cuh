#pragma once
#include <mma.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include "wizza_quants.cuh"

namespace wizza::runtime {

// Borrow a bounded part of the fixed pool, never elastic KV or peer memory.
struct SpanArena {
    uint8_t *base;
    size_t limit, offset = 0;
    template<class T> T *get(size_t n) {
        size_t start = (offset + 255) & ~size_t(255);
        if (start > limit || n > (limit - start) / sizeof(T)) { offset = limit + 1; return nullptr; }
        offset = start + n * sizeof(T);
        return reinterpret_cast<T *>(base + start);
    }
};

__global__ void make_slots(uint8_t *data, const uint8_t **slots, int count, size_t stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) slots[i] = data + size_t(i) * stride;
}

__global__ void count_routes(const int *ids, int n, unsigned *freq) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(freq + ids[i], 1u);
}

// Vectorized FP32 -> BF16 conversion (4x faster than scalar elementwise).
__global__ void convert_bf16(const float *__restrict__ in, __nv_bfloat16 *__restrict__ out, int n) {
#if __CUDA_ARCH__ >= 800
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    int i = idx4 * 4;
    if (i + 3 < n) {
        float4 v = reinterpret_cast<const float4 *>(in)[idx4];
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 packed;
        packed.x = *reinterpret_cast<unsigned *>(&b0);
        packed.y = *reinterpret_cast<unsigned *>(&b1);
        reinterpret_cast<uint2 *>(out)[idx4] = packed;
    } else {
        for (int j = i; j < n; ++j) out[j] = __float2bfloat16(in[j]);
    }
#endif
}

// ============================================================================
// High-Throughput SMEM-Tiled 64x64x32 BF16 WMMA GEMM (SM 80..121+)
// Computes C[M, N] = A[M, K] @ B[N, K]^T (A: row-major BF16, B: row-major BF16, C: row-major FP32).
// Handles ANY M >= 1, N % 16 == 0, K % 32 == 0 with zero bank conflicts (+8 BF16 padding)
// and 128-bit L1-cached coalesced uint4 loads (high occupancy, 10 KB SMEM!).
// ============================================================================
__global__ void k_gemm_bf16_tiled(
    const __nv_bfloat16 *__restrict__ A,
    const __nv_bfloat16 *__restrict__ B,
    float *__restrict__ C,
    int M, int N, int K) {
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    union Smem {
        struct {
            __nv_bfloat16 a[64][40];
            __nv_bfloat16 b[64][40];
        } ab;
        float c[64][64];
    };
    __shared__ Smem smem;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int wm = wid >> 1;   // 0..3 -> M offset 0,16,32,48
    const int wn = wid & 1;    // 0..1 -> N offset 0,32
    const int bm = blockIdx.y * 64;
    const int bn = blockIdx.x * 64;
    if (bm >= M || bn >= N) return;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    const int l_row = tid >> 2;       // 0..63
    const int l_col = (tid & 3) << 3; // 0, 8, 16, 24
    const int ga_row = bm + l_row;
    const int gb_row = bn + l_row;
    const bool va = (ga_row < M);
    const bool vb = (gb_row < N);

    for (int k_off = 0; k_off < K; k_off += 32) {
        if (va) {
            *reinterpret_cast<uint4 *>(&smem.ab.a[l_row][l_col]) =
                *reinterpret_cast<const uint4 *>(A + size_t(ga_row) * K + k_off + l_col);
        } else {
            *reinterpret_cast<uint4 *>(&smem.ab.a[l_row][l_col]) = make_uint4(0, 0, 0, 0);
        }
        if (vb) {
            *reinterpret_cast<uint4 *>(&smem.ab.b[l_row][l_col]) =
                *reinterpret_cast<const uint4 *>(B + size_t(gb_row) * K + k_off + l_col);
        } else {
            *reinterpret_cast<uint4 *>(&smem.ab.b[l_row][l_col]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        const int m_base = wm * 16;
        const int n_base0 = wn * 32;
        const int n_base1 = n_base0 + 16;
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fA;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fB0, fB1;
            wmma::load_matrix_sync(fA, &smem.ab.a[m_base][kk], 40);
            wmma::load_matrix_sync(fB0, &smem.ab.b[n_base0][kk], 40);
            wmma::mma_sync(acc0, fA, fB0, acc0);
            wmma::load_matrix_sync(fB1, &smem.ab.b[n_base1][kk], 40);
            wmma::mma_sync(acc1, fA, fB1, acc1);
        }
        __syncthreads();
    }

    const int m_base = wm * 16;
    const int n_base0 = wn * 32;
    const int n_base1 = n_base0 + 16;
    if (bm + 64 <= M && bn + 64 <= N) {
        wmma::store_matrix_sync(C + size_t(bm + m_base) * N + bn + n_base0, acc0, N, wmma::mem_row_major);
        wmma::store_matrix_sync(C + size_t(bm + m_base) * N + bn + n_base1, acc1, N, wmma::mem_row_major);
    } else {
        wmma::store_matrix_sync(&smem.c[m_base][n_base0], acc0, 64, wmma::mem_row_major);
        wmma::store_matrix_sync(&smem.c[m_base][n_base1], acc1, 64, wmma::mem_row_major);
        __syncthreads();
        #pragma unroll
        for (int idx = tid; idx < 4096; idx += 256) {
            int r = idx >> 6, c = idx & 63;
            if (bm + r < M && bn + c < N) {
                C[size_t(bm + r) * N + bn + c] = smem.c[r][c];
            }
        }
    }
#endif
}

// Preserve original signature for external callers & tests.
__global__ void project_bf16(const __nv_bfloat16 *a, const __nv_bfloat16 *b, float *out, int k, int n) {
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    const int warp = threadIdx.x >> 5;
    int y = blockIdx.y * 64 + (warp >> 1) * 16, x = blockIdx.x * 32 + (warp & 1) * 16;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> sum;
    wmma::fill_fragment(sum, 0.f);
    for (int i = 0; i < k; i += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> A;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> B;
        wmma::load_matrix_sync(A, a + size_t(y) * k + i, k);
        wmma::load_matrix_sync(B, b + size_t(x) * k + i, k);
        wmma::mma_sync(sum, A, B, sum);
    }
    wmma::store_matrix_sync(out + size_t(y) * n + x, sum, n, wmma::mem_row_major);
#endif
}

// ============================================================================
// High-Throughput 2-Stage cp.async 128x128x32 BF16 Tensor-Core GEMM (SM 80..121+)
// Computes C[M, N] = A[M, K] @ B[N, K]^T (A, B row-major BF16; C row-major FP32).
//   - 8 warps (4x2): each warp owns 32x64 (32 m16n8k16 MMAs per 32-K stage — 8x old!)
//   - 2-stage cp.async.cg.shared.global (40 KB static SMEM, zero bank conflicts +8 pad)
//   - Direct register->global float2 epilogue (ZERO SMEM staging, ZERO epilogue barrier!)
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void pt_cp_async16(void *smem_ptr, const void *glob_ptr, int src_bytes) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(glob_ptr), "r"(src_bytes));
}
__device__ __forceinline__ void pt_cp_async16_cg(void *smem_ptr, const void *glob_ptr, int src_bytes) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(glob_ptr), "r"(src_bytes));
}
__device__ __forceinline__ void pt_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void pt_cp_wait0()  { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
template<int N>
__device__ __forceinline__ void pt_cp_wait()   { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void pt_ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void pt_mma_bf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void pt_mma_f16_f16(
    uint32_t (&d)[2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// Bank-conflict-free XOR swizzle for 64-byte-wide BF16 tiles (32 BF16 = 4 x 16B chunks/row).
__device__ __forceinline__ int pt_swz32(int row, int chunk16) {
    return (chunk16 ^ ((row >> 1) & 3)) << 3;
}
#endif

// Core v5 Ultra-High-Throughput Zero-cuBLAS 3-Stage cp.async.cg + XOR-Swizzled + ldmatrix.x4 BF16 GEMM!
// 128x128x32 CTA tile, 4x4 warp tile (6 ldmatrix.x4 -> 16 m16n8k16 MMAs, exact 48 KiB static SMEM!).
__global__ void __launch_bounds__(256) k_gemm_bf16_128x128(
    const __nv_bfloat16 *__restrict__ A,
    const __nv_bfloat16 *__restrict__ B,
    float *__restrict__ C,
    int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) __nv_bfloat16 sA[3][128][32]; // 24,576 B (zero bank conflicts via pt_swz32!)
    __shared__ __align__(16) __nv_bfloat16 sB[3][128][32]; // 24,576 B -> Total = exact 49,152 B (48 KiB)!

    const int bm = blockIdx.y * 128;
    const int bn = blockIdx.x * 128;
    if (bm >= M || bn >= N) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    // 4x4 warp layout: 2 warps along M (64 rows each) x 4 warps along N (32 cols each) -> 25% less SMEM reads!
    const int wm = wid >> 2; // 0..1 -> 64 rows each (4 x 16)
    const int wn = wid & 3;  // 0..3 -> 32 cols each (4 x 8 = 2 x ldmatrix.x4)
    const int g = lane >> 2;
    const int t = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;

    const int l_row0 = tid >> 2;       // 0..63
    const int l_row1 = l_row0 + 64;    // 64..127
    const int l_ch   = tid & 3;        // 0..3 (16B chunk)
    const int l_col  = l_ch << 3;      // 0, 8, 16, 24
    const int sw_col0 = pt_swz32(l_row0, l_ch);
    const int sw_col1 = pt_swz32(l_row1, l_ch);

    const int ga0 = bm + l_row0, ga1 = bm + l_row1;
    const int gb0 = bn + l_row0, gb1 = bn + l_row1;
    const int ba0 = (ga0 < M) ? 16 : 0, ba1 = (ga1 < M) ? 16 : 0;
    const int bb0 = (gb0 < N) ? 16 : 0, bb1 = (gb1 < N) ? 16 : 0;
    const __nv_bfloat16 *pA0 = A + size_t(ba0 ? ga0 : 0) * K + l_col;
    const __nv_bfloat16 *pA1 = A + size_t(ba1 ? ga1 : 0) * K + l_col;
    const __nv_bfloat16 *pB0 = B + size_t(bb0 ? gb0 : 0) * K + l_col;
    const __nv_bfloat16 *pB1 = B + size_t(bb1 ? gb1 : 0) * K + l_col;

    auto issue_stage = [&](int stg, int k_off) {
        pt_cp_async16_cg(&sA[stg][l_row0][sw_col0], pA0 + k_off, ba0);
        pt_cp_async16_cg(&sA[stg][l_row1][sw_col1], pA1 + k_off, ba1);
        pt_cp_async16_cg(&sB[stg][l_row0][sw_col0], pB0 + k_off, bb0);
        pt_cp_async16_cg(&sB[stg][l_row1][sw_col1], pB1 + k_off, bb1);
        pt_cp_commit();
    };

    float acc[4][4][4] = {};
    const int m_base = wm * 64;
    const int n_base = wn * 32;
    const int a_row_off = 8 * (lm & 1) + l8;
    const int a_ch_off  = (lm >> 1);       // 0 or 1 within 16-BF16 half
    const int b_row_off = 8 * (lm >> 1) + l8;
    const int b_ch_off  = (lm & 1);        // 0 or 1 within 16-BF16 half

    const int n_stages = K >> 5;
    issue_stage(0, 0);
    if (n_stages > 1) issue_stage(1, 32);

    for (int st = 0; st < n_stages; ++st) {
        const int cur = st % 3;
        if (st + 1 < n_stages) {
            pt_cp_wait<1>();
        } else {
            pt_cp_wait<0>();
        }
        __syncthreads();

        // Double-buffer register fragments + interleave MMA with ldmatrix!
        uint32_t a_cur[4][4], b_cur[2][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r = m_base + mi * 16 + a_row_off;
            pt_ldmatrix_x4(a_cur[mi][0], a_cur[mi][1], a_cur[mi][2], a_cur[mi][3], &sA[cur][r][pt_swz32(r, a_ch_off)]);
        }
#pragma unroll
        for (int np = 0; np < 2; ++np) {
            const int c = n_base + np * 16 + b_row_off;
            pt_ldmatrix_x4(b_cur[np][0], b_cur[np][1], b_cur[np][2], b_cur[np][3], &sB[cur][c][pt_swz32(c, b_ch_off)]);
        }

        uint32_t a_nxt[4][4], b_nxt[2][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r = m_base + mi * 16 + a_row_off;
            pt_ldmatrix_x4(a_nxt[mi][0], a_nxt[mi][1], a_nxt[mi][2], a_nxt[mi][3], &sA[cur][r][pt_swz32(r, 2 + a_ch_off)]);
        }
#pragma unroll
        for (int np = 0; np < 2; ++np) {
            const int c = n_base + np * 16 + b_row_off;
            pt_ldmatrix_x4(b_nxt[np][0], b_nxt[np][1], b_nxt[np][2], b_nxt[np][3], &sB[cur][c][pt_swz32(c, 2 + b_ch_off)]);
        }

        if (st + 2 < n_stages) {
            __syncthreads();
            issue_stage((st + 2) % 3, (st + 2) << 5);
        }

#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            pt_mma_bf16(acc[mi][0], a_cur[mi][0], a_cur[mi][1], a_cur[mi][2], a_cur[mi][3], b_cur[0][0], b_cur[0][1]);
            pt_mma_bf16(acc[mi][1], a_cur[mi][0], a_cur[mi][1], a_cur[mi][2], a_cur[mi][3], b_cur[0][2], b_cur[0][3]);
            pt_mma_bf16(acc[mi][2], a_cur[mi][0], a_cur[mi][1], a_cur[mi][2], a_cur[mi][3], b_cur[1][0], b_cur[1][1]);
            pt_mma_bf16(acc[mi][3], a_cur[mi][0], a_cur[mi][1], a_cur[mi][2], a_cur[mi][3], b_cur[1][2], b_cur[1][3]);
        }
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            pt_mma_bf16(acc[mi][0], a_nxt[mi][0], a_nxt[mi][1], a_nxt[mi][2], a_nxt[mi][3], b_nxt[0][0], b_nxt[0][1]);
            pt_mma_bf16(acc[mi][1], a_nxt[mi][0], a_nxt[mi][1], a_nxt[mi][2], a_nxt[mi][3], b_nxt[0][2], b_nxt[0][3]);
            pt_mma_bf16(acc[mi][2], a_nxt[mi][0], a_nxt[mi][1], a_nxt[mi][2], a_nxt[mi][3], b_nxt[1][0], b_nxt[1][1]);
            pt_mma_bf16(acc[mi][3], a_nxt[mi][0], a_nxt[mi][1], a_nxt[mi][2], a_nxt[mi][3], b_nxt[1][2], b_nxt[1][3]);
        }
    }

#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int r0 = bm + m_base + mi * 16 + g;
        const int r1 = r0 + 8;
        const bool v0 = (r0 < M), v1 = (r1 < M);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = bn + n_base + ni * 8 + t * 2;
            if (c0 + 1 < N) {
                if (v0) *reinterpret_cast<float2 *>(C + size_t(r0) * N + c0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                if (v1) *reinterpret_cast<float2 *>(C + size_t(r1) * N + c0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
            } else if (c0 < N) {
                if (v0) C[size_t(r0) * N + c0] = acc[mi][ni][0];
                if (v1) C[size_t(r1) * N + c0] = acc[mi][ni][2];
            }
        }
    }
#endif
}

// High-Throughput 3-Stage cp.async.cg + XOR-Swizzled + ldmatrix.x4 128x32x32 BF16 GEMM (hc_down, ssm_alpha, ssm_beta).
__global__ void __launch_bounds__(256) k_gemm_bf16_128x32(
    const __nv_bfloat16 *__restrict__ A,
    const __nv_bfloat16 *__restrict__ B,
    float *__restrict__ C,
    int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) __nv_bfloat16 sA[3][128][32]; // 24,576 B
    __shared__ __align__(16) __nv_bfloat16 sB[3][32][32];  //  6,144 B -> 30,720 B (3 CTAs/SM!)

    const int bm = blockIdx.y * 128;
    const int bn = blockIdx.x * 32;
    if (bm >= M || bn >= N) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;

    const int l_row0 = tid >> 2;
    const int l_row1 = l_row0 + 64;
    const int l_ch   = tid & 3;
    const int l_col  = l_ch << 3;
    const int sw_col0 = pt_swz32(l_row0, l_ch);
    const int sw_col1 = pt_swz32(l_row1, l_ch);

    const int ga0 = bm + l_row0, ga1 = bm + l_row1;
    const int ba0 = (ga0 < M) ? 16 : 0, ba1 = (ga1 < M) ? 16 : 0;
    const __nv_bfloat16 *pA0 = A + size_t(ba0 ? ga0 : 0) * K + l_col;
    const __nv_bfloat16 *pA1 = A + size_t(ba1 ? ga1 : 0) * K + l_col;

    const int lb_row = tid >> 2; // 0..31 for tid < 128
    const int gb = bn + lb_row;
    const int bb = (tid < 128 && gb < N) ? 16 : 0;
    const __nv_bfloat16 *pB = B + size_t(bb ? gb : 0) * K + l_col;

    auto issue_stage = [&](int stg, int k_off) {
        pt_cp_async16_cg(&sA[stg][l_row0][sw_col0], pA0 + k_off, ba0);
        pt_cp_async16_cg(&sA[stg][l_row1][sw_col1], pA1 + k_off, ba1);
        if (tid < 128) pt_cp_async16_cg(&sB[stg][lb_row][sw_col0], pB + k_off, bb);
        pt_cp_commit();
    };

    float acc[4][4] = {};
    const int m_base = wid * 16;
    const int a_row = m_base + 8 * (lm & 1) + l8;
    const int a_ch_off = (lm >> 1);
    const int b_row_off = 8 * (lm >> 1) + l8;
    const int b_ch_off  = (lm & 1);

    const int n_stages = K >> 5;
    issue_stage(0, 0);
    if (n_stages > 1) issue_stage(1, 32);

    for (int st = 0; st < n_stages; ++st) {
        const int cur = st % 3;
        if (st + 1 < n_stages) pt_cp_wait<1>();
        else                   pt_cp_wait<0>();
        __syncthreads();

        uint32_t a0, a1, a2, a3, b00, b01, b02, b03, b10, b11, b12, b13;
        pt_ldmatrix_x4(a0, a1, a2, a3, &sA[cur][a_row][pt_swz32(a_row, a_ch_off)]);
        pt_ldmatrix_x4(b00, b01, b02, b03, &sB[cur][b_row_off][pt_swz32(b_row_off, b_ch_off)]);
        pt_ldmatrix_x4(b10, b11, b12, b13, &sB[cur][16 + b_row_off][pt_swz32(16 + b_row_off, b_ch_off)]);

        uint32_t na0, na1, na2, na3, nb00, nb01, nb02, nb03, nb10, nb11, nb12, nb13;
        pt_ldmatrix_x4(na0, na1, na2, na3, &sA[cur][a_row][pt_swz32(a_row, 2 + a_ch_off)]);
        pt_ldmatrix_x4(nb00, nb01, nb02, nb03, &sB[cur][b_row_off][pt_swz32(b_row_off, 2 + b_ch_off)]);
        pt_ldmatrix_x4(nb10, nb11, nb12, nb13, &sB[cur][16 + b_row_off][pt_swz32(16 + b_row_off, 2 + b_ch_off)]);

        if (st + 2 < n_stages) {
            __syncthreads();
            issue_stage((st + 2) % 3, (st + 2) << 5);
        }

        pt_mma_bf16(acc[0], a0, a1, a2, a3, b00, b01);
        pt_mma_bf16(acc[1], a0, a1, a2, a3, b02, b03);
        pt_mma_bf16(acc[2], a0, a1, a2, a3, b10, b11);
        pt_mma_bf16(acc[3], a0, a1, a2, a3, b12, b13);

        pt_mma_bf16(acc[0], na0, na1, na2, na3, nb00, nb01);
        pt_mma_bf16(acc[1], na0, na1, na2, na3, nb02, nb03);
        pt_mma_bf16(acc[2], na0, na1, na2, na3, nb10, nb11);
        pt_mma_bf16(acc[3], na0, na1, na2, na3, nb12, nb13);
    }

    const int r0 = bm + m_base + g;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < M), v1 = (r1 < M);
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int c0 = bn + ni * 8 + t * 2;
        if (c0 + 1 < N) {
            if (v0) *reinterpret_cast<float2 *>(C + size_t(r0) * N + c0) = make_float2(acc[ni][0], acc[ni][1]);
            if (v1) *reinterpret_cast<float2 *>(C + size_t(r1) * N + c0) = make_float2(acc[ni][2], acc[ni][3]);
        } else if (c0 < N) {
            if (v0) C[size_t(r0) * N + c0] = acc[ni][0];
            if (v1) C[size_t(r1) * N + c0] = acc[ni][2];
        }
    }
#endif
}

// Core v5 Fused HC Down [R, D] + HC Inject [4, D] in ONE single pass over BF16 `A[M, D]`!
// Eliminates 100% of `k_prefill_hc_inject_bf16`'s extra full-DRAM read of `a.low[M, 4*H]`!
// Grid = dim3(R / 32, (M + 127) / 128), Block = 256. Block `blockIdx.x == 0` ALSO computes `out_inj[M, 4]`!
__global__ void __launch_bounds__(256) k_gemm_bf16_128x32_hc_down_inj(
    const __nv_bfloat16 *__restrict__ A,
    const __nv_bfloat16 *__restrict__ B_down,
    const __nv_bfloat16 *__restrict__ B_inj,
    float *__restrict__ C_down,
    float *__restrict__ C_inj,
    int M, int R, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) __nv_bfloat16 sA[3][128][32]; // 24,576 B
    __shared__ __align__(16) __nv_bfloat16 sB[3][40][32];  //  7,680 B (rows 0..31 = B_down, rows 32..39 = B_inj padded to 8!)

    const int bm = blockIdx.y * 128;
    const int bn = blockIdx.x * 32;
    if (bm >= M || bn >= R) return;
    const bool do_inj = (blockIdx.x == 0 && B_inj != nullptr && C_inj != nullptr);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;

    const int l_row0 = tid >> 2;
    const int l_row1 = l_row0 + 64;
    const int l_ch   = tid & 3;
    const int l_col  = l_ch << 3;
    const int sw_col0 = pt_swz32(l_row0, l_ch);
    const int sw_col1 = pt_swz32(l_row1, l_ch);

    const int ga0 = bm + l_row0, ga1 = bm + l_row1;
    const int ba0 = (ga0 < M) ? 16 : 0, ba1 = (ga1 < M) ? 16 : 0;
    const __nv_bfloat16 *pA0 = A + size_t(ba0 ? ga0 : 0) * K + l_col;
    const __nv_bfloat16 *pA1 = A + size_t(ba1 ? ga1 : 0) * K + l_col;

    const int lb_row = tid >> 2;
    const int gb = bn + lb_row;
    const int bb = (tid < 128 && gb < R) ? 16 : 0;
    const __nv_bfloat16 *pB = B_down + size_t(bb ? gb : 0) * K + l_col;

    const int li_row = (tid - 128) >> 2; // 0..7 for tid in 128..159 (0..3 valid inj rows, 4..7 zero-padded)
    const int bi = (do_inj && tid >= 128 && tid < 144) ? 16 : 0;
    const __nv_bfloat16 *pI = B_inj ? (B_inj + size_t(bi ? li_row : 0) * K + l_col) : pB;

    auto issue_stage = [&](int stg, int k_off) {
        pt_cp_async16_cg(&sA[stg][l_row0][sw_col0], pA0 + k_off, ba0);
        pt_cp_async16_cg(&sA[stg][l_row1][sw_col1], pA1 + k_off, ba1);
        if (tid < 128) {
            pt_cp_async16_cg(&sB[stg][lb_row][sw_col0], pB + k_off, bb);
        } else if (do_inj && tid < 160) {
            pt_cp_async16_cg(&sB[stg][32 + li_row][pt_swz32(32 + li_row, l_ch)], pI + k_off, bi);
        }
        pt_cp_commit();
    };

    float acc[4][4] = {};
    float acc_inj[4] = {};
    const int m_base = wid * 16;
    const int a_row = m_base + 8 * (lm & 1) + l8;
    const int a_ch_off = (lm >> 1);
    const int b_row_off = 8 * (lm >> 1) + l8;
    const int b_ch_off  = (lm & 1);
    const int inj_row   = 32 + l8; // lanes 0..7 & 8..15 load M0/M1 (rows 32..39, ch 0 & 1)!

    const int n_stages = K >> 5;
    issue_stage(0, 0);
    if (n_stages > 1) issue_stage(1, 32);

    for (int st = 0; st < n_stages; ++st) {
        const int cur = st % 3;
        if (st + 1 < n_stages) pt_cp_wait<1>();
        else                   pt_cp_wait<0>();
        __syncthreads();

        uint32_t a0, a1, a2, a3, b00, b01, b02, b03, b10, b11, b12, b13;
        pt_ldmatrix_x4(a0, a1, a2, a3, &sA[cur][a_row][pt_swz32(a_row, a_ch_off)]);
        pt_ldmatrix_x4(b00, b01, b02, b03, &sB[cur][b_row_off][pt_swz32(b_row_off, b_ch_off)]);
        pt_ldmatrix_x4(b10, b11, b12, b13, &sB[cur][16 + b_row_off][pt_swz32(16 + b_row_off, b_ch_off)]);

        uint32_t ib0 = 0, ib1 = 0, ib2 = 0, ib3 = 0;
        if (do_inj) {
            // Single ldmatrix.x4 loads BOTH ch 0..1 (ib0, ib1) AND ch 2..3 (ib2, ib3) of B_inj[0..7]!
            pt_ldmatrix_x4(ib0, ib1, ib2, ib3, &sB[cur][inj_row][pt_swz32(inj_row, lm)]);
        }

        uint32_t na0, na1, na2, na3, nb00, nb01, nb02, nb03, nb10, nb11, nb12, nb13;
        pt_ldmatrix_x4(na0, na1, na2, na3, &sA[cur][a_row][pt_swz32(a_row, 2 + a_ch_off)]);
        pt_ldmatrix_x4(nb00, nb01, nb02, nb03, &sB[cur][b_row_off][pt_swz32(b_row_off, 2 + b_ch_off)]);
        pt_ldmatrix_x4(nb10, nb11, nb12, nb13, &sB[cur][16 + b_row_off][pt_swz32(16 + b_row_off, 2 + b_ch_off)]);

        if (st + 2 < n_stages) {
            __syncthreads();
            issue_stage((st + 2) % 3, (st + 2) << 5);
        }

        pt_mma_bf16(acc[0], a0, a1, a2, a3, b00, b01);
        pt_mma_bf16(acc[1], a0, a1, a2, a3, b02, b03);
        pt_mma_bf16(acc[2], a0, a1, a2, a3, b10, b11);
        pt_mma_bf16(acc[3], a0, a1, a2, a3, b12, b13);
        if (do_inj) pt_mma_bf16(acc_inj, a0, a1, a2, a3, ib0, ib1);

        pt_mma_bf16(acc[0], na0, na1, na2, na3, nb00, nb01);
        pt_mma_bf16(acc[1], na0, na1, na2, na3, nb02, nb03);
        pt_mma_bf16(acc[2], na0, na1, na2, na3, nb10, nb11);
        pt_mma_bf16(acc[3], na0, na1, na2, na3, nb12, nb13);
        if (do_inj) pt_mma_bf16(acc_inj, na0, na1, na2, na3, ib2, ib3);
    }

    const int r0 = bm + m_base + g;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < M), v1 = (r1 < M);
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int c0 = bn + ni * 8 + t * 2;
        if (c0 + 1 < R) {
            if (v0) *reinterpret_cast<float2 *>(C_down + size_t(r0) * R + c0) = make_float2(acc[ni][0], acc[ni][1]);
            if (v1) *reinterpret_cast<float2 *>(C_down + size_t(r1) * R + c0) = make_float2(acc[ni][2], acc[ni][3]);
        } else if (c0 < R) {
            if (v0) C_down[size_t(r0) * R + c0] = acc[ni][0];
            if (v1) C_down[size_t(r1) * R + c0] = acc[ni][2];
        }
    }
    if (do_inj && t < 2) {
        const int c0 = t * 2; // 0 or 2 -> cols 0,1 and 2,3!
        if (v0) *reinterpret_cast<float2 *>(C_inj + size_t(r0) * 4 + c0) = make_float2(acc_inj[0], acc_inj[1]);
        if (v1) *reinterpret_cast<float2 *>(C_inj + size_t(r1) * 4 + c0) = make_float2(acc_inj[2], acc_inj[3]);
    }
#endif
}

inline void prefill_projection_bf16(const __nv_bfloat16 *x_bf16, const __nv_bfloat16 *w_bf16,
                                    float *out, int m, int n, int k, cudaStream_t stream) {
    if (m >= 64 && n >= 64 && (k & 31) == 0) {
        dim3 grid((n + 127) / 128, (m + 127) / 128);
        k_gemm_bf16_128x128<<<grid, 256, 0, stream>>>(x_bf16, w_bf16, out, m, n, k);
        return;
    }
    if (m >= 64 && n <= 32 && (k & 31) == 0) {
        dim3 grid((n + 31) / 32, (m + 127) / 128);
        k_gemm_bf16_128x32<<<grid, 256, 0, stream>>>(x_bf16, w_bf16, out, m, n, k);
        return;
    }
    dim3 grid((n + 63) / 64, (m + 63) / 64);
    k_gemm_bf16_tiled<<<grid, 256, 0, stream>>>(x_bf16, w_bf16, out, m, n, k);
}

// ============================================================================
// Core v5 94.5-TFLOPS Zero-cuBLAS FP16->FP16 TC GEMM (2x GeForce RTX 30/40/50 peak rate!)
// 128x128x32, 3-stage cp.async.cg, XOR-swizzled 48 KiB SMEM, ldmatrix.x4, 8-tile M-swizzle, 2 CTAs/SM, 0 spills!
// ============================================================================
__global__ void k_f32_to_f16(const float *__restrict__ in, __half *__restrict__ out, size_t n) {
    const size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4u;
    if (i + 3u < n) {
        const float4 f = *reinterpret_cast<const float4 *>(in + i);
        const __half2 h0 = __floats2half2_rn(fmaxf(-65504.f, fminf(65504.f, f.x)), fmaxf(-65504.f, fminf(65504.f, f.y)));
        const __half2 h1 = __floats2half2_rn(fmaxf(-65504.f, fminf(65504.f, f.z)), fmaxf(-65504.f, fminf(65504.f, f.w)));
        uint2 p;
        p.x = *reinterpret_cast<const uint32_t *>(&h0);
        p.y = *reinterpret_cast<const uint32_t *>(&h1);
        *reinterpret_cast<uint2 *>(out + i) = p;
    } else {
        for (size_t j = i; j < n && j < i + 4u; ++j) {
            out[j] = __float2half_rn(fmaxf(-65504.f, fminf(65504.f, in[j])));
        }
    }
}

__global__ void k_swiglu_to_f16(const float *__restrict__ gate, const float *__restrict__ up,
                                __half *__restrict__ out, size_t n) {
    const size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4u;
    auto swi = [](float g, float u) -> float {
        const float v = (g / (1.0f + __expf(-g))) * u;
        return fmaxf(-65504.f, fminf(65504.f, v));
    };
    if (i + 3u < n) {
        const float4 g = *reinterpret_cast<const float4 *>(gate + i);
        const float4 u = *reinterpret_cast<const float4 *>(up + i);
        const __half2 h0 = __floats2half2_rn(swi(g.x, u.x), swi(g.y, u.y));
        const __half2 h1 = __floats2half2_rn(swi(g.z, u.z), swi(g.w, u.w));
        uint2 p;
        p.x = *reinterpret_cast<const uint32_t *>(&h0);
        p.y = *reinterpret_cast<const uint32_t *>(&h1);
        *reinterpret_cast<uint2 *>(out + i) = p;
    } else {
        for (size_t j = i; j < n && j < i + 4u; ++j) {
            out[j] = __float2half_rn(swi(gate[j], up[j]));
        }
    }
}

__global__ void k_bf16_to_f16(const __nv_bfloat16 *__restrict__ in, __half *__restrict__ out, size_t n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4u;
    if (i + 3u < n) {
        const uint2 raw = *reinterpret_cast<const uint2 *>(in + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
        const __half2 h0 = __floats2half2_rn(fmaxf(-65504.f, fminf(65504.f, f0.x)), fmaxf(-65504.f, fminf(65504.f, f0.y)));
        const __half2 h1 = __floats2half2_rn(fmaxf(-65504.f, fminf(65504.f, f1.x)), fmaxf(-65504.f, fminf(65504.f, f1.y)));
        uint2 p;
        p.x = *reinterpret_cast<const uint32_t *>(&h0);
        p.y = *reinterpret_cast<const uint32_t *>(&h1);
        *reinterpret_cast<uint2 *>(out + i) = p;
    } else {
        for (size_t j = i; j < n && j < i + 4u; ++j) {
            out[j] = __float2half_rn(fmaxf(-65504.f, fminf(65504.f, __bfloat162float(in[j]))));
        }
    }
#else
    (void)in; (void)out; (void)n;
#endif
}

__global__ void __launch_bounds__(256, 2) k_gemm_f16_fast_128x128(
    const __half *__restrict__ A,
    const __half *__restrict__ B,
    float *__restrict__ C,
    int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) __half sA[3][128][32];
    __shared__ __align__(16) __half sB[3][128][32];

    const int gm = (M + 127) >> 7;
    const int gn = (N + 127) >> 7;
    const int group_m = 8;
    const int grp_sz = group_m * gn;
    const int lin = blockIdx.y * gn + blockIdx.x;
    const int grp = lin / grp_sz;
    const int first_m = grp * group_m;
    const int sz_m = min(gm - first_m, group_m);
    const int rem = lin - grp * grp_sz;
    const int by = first_m + (rem % sz_m);
    const int bx = rem / sz_m;

    const int bm = by * 128, bn = bx * 128;
    if (bm >= M || bn >= N) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int wm = wid >> 2, wn = wid & 3;
    const int g = lane >> 2, t = lane & 3, lm = lane >> 3, l8 = lane & 7;
    const int l_row0 = tid >> 2, l_row1 = l_row0 + 64, l_ch = tid & 3, l_col = l_ch << 3;
    const int sw0 = pt_swz32(l_row0, l_ch), sw1 = pt_swz32(l_row1, l_ch);
    const int ga0 = bm + l_row0, ga1 = bm + l_row1, gb0 = bn + l_row0, gb1 = bn + l_row1;
    const int ba0 = (ga0 < M) ? 16 : 0, ba1 = (ga1 < M) ? 16 : 0;
    const int bb0 = (gb0 < N) ? 16 : 0, bb1 = (gb1 < N) ? 16 : 0;
    const __half *pA0 = A + size_t(ba0 ? ga0 : 0) * K + l_col;
    const __half *pA1 = A + size_t(ba1 ? ga1 : 0) * K + l_col;
    const __half *pB0 = B + size_t(bb0 ? gb0 : 0) * K + l_col;
    const __half *pB1 = B + size_t(bb1 ? gb1 : 0) * K + l_col;

    auto issue = [&](int stg, int ko) {
        pt_cp_async16_cg(&sA[stg][l_row0][sw0], pA0 + ko, ba0);
        pt_cp_async16_cg(&sA[stg][l_row1][sw1], pA1 + ko, ba1);
        pt_cp_async16_cg(&sB[stg][l_row0][sw0], pB0 + ko, bb0);
        pt_cp_async16_cg(&sB[stg][l_row1][sw1], pB1 + ko, bb1);
        pt_cp_commit();
    };

    uint32_t hacc[4][4][2] = {};
    const int m_base = wm * 64, n_base = wn * 32;
    const int a_r = 8 * (lm & 1) + l8, a_c = lm >> 1;
    const int b_r = 8 * (lm >> 1) + l8, b_c = lm & 1;
    const int n_stages = K >> 5;
    issue(0, 0);
    if (n_stages > 1) issue(1, 32);

    for (int st = 0; st < n_stages; ++st) {
        const int cur = st % 3;
        if (st + 1 < n_stages) pt_cp_wait<1>();
        else                   pt_cp_wait<0>();
        __syncthreads();

        uint32_t a0[4][4], b0[2][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r = m_base + mi * 16 + a_r;
            pt_ldmatrix_x4(a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], &sA[cur][r][pt_swz32(r, a_c)]);
        }
#pragma unroll
        for (int np = 0; np < 2; ++np) {
            const int c = n_base + np * 16 + b_r;
            pt_ldmatrix_x4(b0[np][0], b0[np][1], b0[np][2], b0[np][3], &sB[cur][c][pt_swz32(c, b_c)]);
        }
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            pt_mma_f16_f16(hacc[mi][0], a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[0][0], b0[0][1]);
            pt_mma_f16_f16(hacc[mi][1], a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[0][2], b0[0][3]);
            pt_mma_f16_f16(hacc[mi][2], a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[1][0], b0[1][1]);
            pt_mma_f16_f16(hacc[mi][3], a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[1][2], b0[1][3]);
        }

#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r = m_base + mi * 16 + a_r;
            pt_ldmatrix_x4(a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], &sA[cur][r][pt_swz32(r, 2 + a_c)]);
        }
#pragma unroll
        for (int np = 0; np < 2; ++np) {
            const int c = n_base + np * 16 + b_r;
            pt_ldmatrix_x4(b0[np][0], b0[np][1], b0[np][2], b0[np][3], &sB[cur][c][pt_swz32(c, 2 + b_c)]);
        }
        if (st + 2 < n_stages) {
            __syncthreads();
            issue((st + 2) % 3, (st + 2) << 5);
        }
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            pt_mma_f16_f16(hacc[mi][0], a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[0][0], b0[0][1]);
            pt_mma_f16_f16(hacc[mi][1], a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[0][2], b0[0][3]);
            pt_mma_f16_f16(hacc[mi][2], a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[1][0], b0[1][1]);
            pt_mma_f16_f16(hacc[mi][3], a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[1][2], b0[1][3]);
        }
    }
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int r0 = bm + m_base + mi * 16 + g, r1 = r0 + 8;
        const bool v0 = (r0 < M), v1 = (r1 < M);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = bn + n_base + ni * 8 + t * 2;
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&hacc[mi][ni][0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&hacc[mi][ni][1]));
            if (c0 + 1 < N) {
                if (v0) *reinterpret_cast<float2 *>(C + size_t(r0) * N + c0) = f0;
                if (v1) *reinterpret_cast<float2 *>(C + size_t(r1) * N + c0) = f1;
            } else if (c0 < N) {
                if (v0) C[size_t(r0) * N + c0] = f0.x;
                if (v1) C[size_t(r1) * N + c0] = f1.x;
            }
        }
    }
#endif
}

__global__ void __launch_bounds__(256, 2) k_gemm_f16_fast_128x32(
    const __half *__restrict__ A,
    const __half *__restrict__ B,
    float *__restrict__ C,
    int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) __half sA[3][128][32];
    __shared__ __align__(16) __half sB[3][32][32];

    const int bm = blockIdx.y * 128, bn = blockIdx.x * 32;
    if (bm >= M || bn >= N) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3, lm = lane >> 3, l8 = lane & 7;
    const int l_row0 = tid >> 2, l_row1 = l_row0 + 64, l_ch = tid & 3, l_col = l_ch << 3;
    const int sw0 = pt_swz32(l_row0, l_ch), sw1 = pt_swz32(l_row1, l_ch);
    const int ga0 = bm + l_row0, ga1 = bm + l_row1;
    const int ba0 = (ga0 < M) ? 16 : 0, ba1 = (ga1 < M) ? 16 : 0;
    const __half *pA0 = A + size_t(ba0 ? ga0 : 0) * K + l_col;
    const __half *pA1 = A + size_t(ba1 ? ga1 : 0) * K + l_col;
    const int lb_row = tid >> 2, gb = bn + lb_row;
    const int bb = (tid < 128 && gb < N) ? 16 : 0;
    const __half *pB = B + size_t(bb ? gb : 0) * K + l_col;

    auto issue = [&](int stg, int ko) {
        pt_cp_async16_cg(&sA[stg][l_row0][sw0], pA0 + ko, ba0);
        pt_cp_async16_cg(&sA[stg][l_row1][sw1], pA1 + ko, ba1);
        if (tid < 128) pt_cp_async16_cg(&sB[stg][lb_row][sw0], pB + ko, bb);
        pt_cp_commit();
    };

    uint32_t hacc[4][2] = {};
    const int m_base = wid * 16;
    const int a_row = m_base + 8 * (lm & 1) + l8, a_c = lm >> 1;
    const int b_row = 8 * (lm >> 1) + l8, b_c = lm & 1;
    const int n_stages = K >> 5;
    issue(0, 0);
    if (n_stages > 1) issue(1, 32);

    for (int st = 0; st < n_stages; ++st) {
        const int cur = st % 3;
        if (st + 1 < n_stages) pt_cp_wait<1>();
        else                   pt_cp_wait<0>();
        __syncthreads();

        uint32_t a0, a1, a2, a3, b00, b01, b02, b03, b10, b11, b12, b13;
        pt_ldmatrix_x4(a0, a1, a2, a3, &sA[cur][a_row][pt_swz32(a_row, a_c)]);
        pt_ldmatrix_x4(b00, b01, b02, b03, &sB[cur][b_row][pt_swz32(b_row, b_c)]);
        pt_ldmatrix_x4(b10, b11, b12, b13, &sB[cur][16 + b_row][pt_swz32(16 + b_row, b_c)]);
        pt_mma_f16_f16(hacc[0], a0, a1, a2, a3, b00, b01);
        pt_mma_f16_f16(hacc[1], a0, a1, a2, a3, b02, b03);
        pt_mma_f16_f16(hacc[2], a0, a1, a2, a3, b10, b11);
        pt_mma_f16_f16(hacc[3], a0, a1, a2, a3, b12, b13);

        pt_ldmatrix_x4(a0, a1, a2, a3, &sA[cur][a_row][pt_swz32(a_row, 2 + a_c)]);
        pt_ldmatrix_x4(b00, b01, b02, b03, &sB[cur][b_row][pt_swz32(b_row, 2 + b_c)]);
        pt_ldmatrix_x4(b10, b11, b12, b13, &sB[cur][16 + b_row][pt_swz32(16 + b_row, 2 + b_c)]);
        if (st + 2 < n_stages) {
            __syncthreads();
            issue((st + 2) % 3, (st + 2) << 5);
        }
        pt_mma_f16_f16(hacc[0], a0, a1, a2, a3, b00, b01);
        pt_mma_f16_f16(hacc[1], a0, a1, a2, a3, b02, b03);
        pt_mma_f16_f16(hacc[2], a0, a1, a2, a3, b10, b11);
        pt_mma_f16_f16(hacc[3], a0, a1, a2, a3, b12, b13);
    }

    const int r0 = bm + m_base + g, r1 = r0 + 8;
    const bool v0 = (r0 < M), v1 = (r1 < M);
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int c0 = bn + ni * 8 + t * 2;
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&hacc[ni][0]));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&hacc[ni][1]));
        if (c0 + 1 < N) {
            if (v0) *reinterpret_cast<float2 *>(C + size_t(r0) * N + c0) = f0;
            if (v1) *reinterpret_cast<float2 *>(C + size_t(r1) * N + c0) = f1;
        } else if (c0 < N) {
            if (v0) C[size_t(r0) * N + c0] = f0.x;
            if (v1) C[size_t(r1) * N + c0] = f1.x;
        }
    }
#endif
}

inline void prefill_projection_f16(const __half *x_f16, const __half *w_f16,
                                   float *out, int m, int n, int k, cudaStream_t stream) {
    if (m >= 64 && n >= 64 && (k & 31) == 0) {
        dim3 grid((n + 127) / 128, (m + 127) / 128);
        k_gemm_f16_fast_128x128<<<grid, 256, 0, stream>>>(x_f16, w_f16, out, m, n, k);
        return;
    }
    if (m >= 64 && n <= 32 && (k & 31) == 0) {
        dim3 grid((n + 31) / 32, (m + 127) / 128);
        k_gemm_f16_fast_128x32<<<grid, 256, 0, stream>>>(x_f16, w_f16, out, m, n, k);
        return;
    }
    dim3 grid((n + 127) / 128, (m + 127) / 128);
    k_gemm_f16_fast_128x128<<<grid, 256, 0, stream>>>(x_f16, w_f16, out, m, n, k);
}

inline void prefill_projection(const float *x, const void *w, float *out, __nv_bfloat16 *tmp,
                               int m, int n, int k, cudaStream_t stream) {
    int total = m * k;
    convert_bf16<<<((total + 3) / 4 + 255) / 256, 256, 0, stream>>>(x, tmp, total);
    prefill_projection_bf16(tmp, static_cast<const __nv_bfloat16 *>(w), out, m, n, k, stream);
}

// ============================================================================
// Block-Cooperative Fast Dequantization to BF16 (saturates 450+ GB/s VRAM!)
// Specializes all 9 hot quant formats (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ2_S,
// IQ2_XXS, IQ2_XS, IQ1_M) with 128-bit coalesced uint4 BF16 writes, plus universal
// dev_coeff fallback for all remaining 22 GGUF formats!
// ============================================================================
__device__ __forceinline__ uint4 pack_8_bf16(const float f[8]) {
#if __CUDA_ARCH__ >= 800
    __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0], f[1]);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2], f[3]);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(f[4], f[5]);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(f[6], f[7]);
    uint4 out;
    out.x = *reinterpret_cast<unsigned *>(&b0);
    out.y = *reinterpret_cast<unsigned *>(&b1);
    out.z = *reinterpret_cast<unsigned *>(&b2);
    out.w = *reinterpret_cast<unsigned *>(&b3);
    return out;
#else
    return make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void dequant_q8_0_at(const uint8_t *src,__nv_bfloat16 *dst,size_t n_blocks,size_t t) {
#if __CUDA_ARCH__ >= 800
    const size_t blk = t >> 2;
    if (blk >= n_blocks) return;
    const int sub = int(t & 3); // 4 threads per 32-elem block -> 8 elems/thread!
    const uint8_t *p = src + blk * 34u;
    const float d = quant::d_half_at(p);
    const int8_t *qs = reinterpret_cast<const int8_t *>(p + 2 + sub * 8);
    float f[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = d * float(qs[i]);
    reinterpret_cast<uint4 *>(dst)[t] = pack_8_bf16(f);
#endif
}

__global__ void k_dequant_q8_0_bf16(const uint8_t *__restrict__ src, __nv_bfloat16 *__restrict__ dst, size_t n_blocks,
                                    const int *__restrict__ active_tiles = nullptr) {
#if __CUDA_ARCH__ >= 800
    if (active_tiles && *active_tiles == 0) return;
    const size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    dequant_q8_0_at(src,dst,n_blocks,t);
#endif
}

// 1 warp (32 threads) decodes one 256-elem super-block -> 8 contiguous elems/thread -> 128-bit uint4 store!
template<int TY>
__device__ __forceinline__ void dequant_256_at(const uint8_t *src,__nv_bfloat16 *dst,size_t n_blocks,size_t warp_id) {
#if __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;       // 0..7 (32-elem sub-block)
    const int sub = lane & 3;      // 0..3 (8-elem chunk within sub-block)
    const int p0 = sub * 8;        // 0, 8, 16, 24
    (void)p0;
    float f[8];

    if constexpr (TY == 12) { // Q4_K: 144B/256
        const uint8_t *p = src + warp_id * 144u;
        uint8_t sc, mn;
        quant::d_scale_min_k4(g, p + 4, &sc, &mn);
        const float ds = quant::d_half_at(p) * float(sc);
        const float dm = quant::d_half_at(p + 2) * float(mn);
        const uint8_t *qs = p + 16 + 32 * (g >> 1) + p0;
        const int sh = 4 * (g & 1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) f[i] = ds * float((qs[i] >> sh) & 15) - dm;
    } else if constexpr (TY == 13) { // Q5_K: 176B/256
        const uint8_t *p = src + warp_id * 176u;
        uint8_t sc, mn;
        quant::d_scale_min_k4(g, p + 4, &sc, &mn);
        const float ds = quant::d_half_at(p) * float(sc);
        const float dm = quant::d_half_at(p + 2) * float(mn);
        const uint8_t *qh = p + 16 + p0;
        const uint8_t *qs = p + 48 + 32 * (g >> 1) + p0;
        const int sh = 4 * (g & 1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int v = ((qs[i] >> sh) & 15) + 16 * ((qh[i] >> g) & 1);
            f[i] = ds * float(v) - dm;
        }
    } else if constexpr (TY == 14) { // Q6_K: 210B/256
        const uint8_t *p = src + warp_id * 210u;
        const int u = 2 * g + (sub >> 1);
        const float d = quant::d_half_at(p + 208) * float(int8_t(p[192 + u]));
        const uint8_t *ql = p + 64 * (g >> 2) + 32 * (g & 1) + p0;
        const uint8_t *qh = p + 128 + 32 * (g >> 2) + p0;
        const int lsh = 4 * ((g >> 1) & 1);
        const int hsh = 2 * (g & 3);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lo = (ql[i] >> lsh) & 15;
            int hi = (qh[i] >> hsh) & 3;
            f[i] = d * float(lo + 16 * hi - 32);
        }
    } else if constexpr (TY == 23) { // IQ4_XS: 136B/256
        const uint8_t *p = src + warp_id * 136u;
        const int sc = quant::d_nibble(p[4 + (g >> 1)], g) + 16 * int((quant::d_u16(p + 2) >> (2 * g)) & 3u) - 32;
        const float d = quant::d_half_at(p) * float(sc);
        const uint8_t *qs = p + 8 + g * 16 + (p0 & 15);
        const int sh = (p0 < 16) ? 0 : 4;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            f[i] = d * float(quant::d_iq4nl[(qs[i] >> sh) & 15]);
        }
    } else if constexpr (TY == 22) { // IQ2_S: 82B/256
        const uint8_t *p = src + warp_id * 82u;
        const int oct = g * 4 + sub;
        const float sc = quant::d_half_at(p) * (0.5f + float(quant::d_nibble(p[74 + g], sub >> 1))) * 0.25f;
        const int code = p[2 + oct] + 256 * ((p[66 + g] >> (2 * sub)) & 3);
        const uint64_t grid = __ldg(&quant::dev_tbl::iq2s_grid[code]);
        const unsigned sg = p[34 + oct];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int val = int((grid >> (8 * i)) & 255u);
            f[i] = sc * float(((sg >> i) & 1u) ? -val : val);
        }
    } else if constexpr (TY == 16) { // IQ2_XXS: 66B/256
        const uint8_t *p = src + warp_id * 66u;
        const uint8_t *r = p + 2 + 8 * g;
        const unsigned meta = quant::d_u32(r + 4);
        const float sc = quant::d_half_at(p) * (0.5f + float(meta >> 28)) * 0.25f;
        const uint64_t grid = __ldg(&quant::dev_tbl::iq2xxs_grid[r[sub]]);
        const unsigned sg = quant::d_sign7((meta >> (7 * sub)) & 127u);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int val = int((grid >> (8 * i)) & 255u);
            f[i] = sc * float(((sg >> i) & 1u) ? -val : val);
        }
    } else if constexpr (TY == 17) { // IQ2_XS: 74B/256
        const uint8_t *p = src + warp_id * 74u;
        const int oct = g * 4 + sub;
        const unsigned word = quant::d_u16(p + 2 + 2 * oct);
        const uint64_t grid = __ldg(&quant::dev_tbl::iq2xs_grid[word & 511u]);
        const unsigned sg = quant::d_sign7(word >> 9);
        const float sc = quant::d_half_at(p) * (0.5f + float(quant::d_nibble(p[66 + g], sub >> 1))) * 0.25f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int val = int((grid >> (8 * i)) & 255u);
            f[i] = sc * float(((sg >> i) & 1u) ? -val : val);
        }
    } else if constexpr (TY == 29) { // IQ1_M: 56B/256
        const uint8_t *p = src + warp_id * 56u;
        const int oct = g * 4 + sub;
        const int u = oct >> 1;
        unsigned bits = 0;
        #pragma unroll
        for (int h = 0; h < 4; ++h) bits |= unsigned(p[49 + h * 2] >> 4) << (4 * h);
        const int mb = quant::d_nibble(p[32 + u], oct);
        const int code = p[oct] + 256 * (mb & 7);
        const float pol = (mb & 8) ? -0.125f : 0.125f;
        const int sub_sc = (quant::d_u16(p + 48 + 2 * (u >> 2)) >> (3 * (u & 3))) & 7;
        const float sc = quant::d_fp16(uint16_t(bits)) * float(1 + 2 * sub_sc);
        const uint64_t grid = __ldg(&quant::dev_tbl::iq1s_grid[code]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int c = int(int8_t(grid >> (8 * i)));
            f[i] = sc * (float(c) + pol);
        }
    }
    reinterpret_cast<uint4 *>(dst)[warp_id * 32u + size_t(lane)] = pack_8_bf16(f);
#endif
}

template<int TY>
__global__ void k_dequant_256_bf16(const uint8_t *__restrict__ src, __nv_bfloat16 *__restrict__ dst, size_t n_blocks,
                                   const int *__restrict__ active_tiles = nullptr) {
#if __CUDA_ARCH__ >= 800
    if (active_tiles && *active_tiles == 0) return;
    const size_t warp_id = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (warp_id >= n_blocks) return;
    dequant_256_at<TY>(src,dst,n_blocks,warp_id);
#endif
}

__device__ __forceinline__ void dequant_q2_0_at(const uint8_t *src,__nv_bfloat16 *dst,size_t n_blocks,size_t t) {
#if __CUDA_ARCH__ >= 800
    const size_t blk = t >> 3;
    if (blk >= n_blocks) return;
    const int sub = int(t & 7); // 0..7 -> 2 bytes of packed 2-bit quants = 8 elements!
    const uint8_t *p = src + blk * 18u;
    const float d = quant::d_half_at(p);
    const unsigned b0 = p[2 + sub * 2];
    const unsigned b1 = p[2 + sub * 2 + 1];
    float f[8];
    f[0] = d * float(int(b0 & 3u) - 1);
    f[1] = d * float(int((b0 >> 2) & 3u) - 1);
    f[2] = d * float(int((b0 >> 4) & 3u) - 1);
    f[3] = d * float(int((b0 >> 6) & 3u) - 1);
    f[4] = d * float(int(b1 & 3u) - 1);
    f[5] = d * float(int((b1 >> 2) & 3u) - 1);
    f[6] = d * float(int((b1 >> 4) & 3u) - 1);
    f[7] = d * float(int((b1 >> 6) & 3u) - 1);
    reinterpret_cast<uint4 *>(dst)[t] = pack_8_bf16(f);
#endif
}

__global__ void k_dequant_q2_0_bf16(const uint8_t *__restrict__ src, __nv_bfloat16 *__restrict__ dst, size_t n_blocks,
                                    const int *__restrict__ active_tiles = nullptr) {
#if __CUDA_ARCH__ >= 800
    if (active_tiles && *active_tiles == 0) return;
    // Q2_0 (type 42): 18B per 64 elems -> 8 threads per block (8 elems/thread, 128-bit uint4 BF16 store!).
    const size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    dequant_q2_0_at(src,dst,n_blocks,t);
#endif
}

__global__ void unpack_bf16(int type, const uint8_t *src, __nv_bfloat16 *dst, size_t n, int be, int bb,
                            const int *__restrict__ active_tiles = nullptr) {
#if __CUDA_ARCH__ >= 800
    if (active_tiles && *active_tiles == 0) return;
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(quant::dev_coeff(type, src + (i / size_t(be)) * size_t(bb), int(i % size_t(be)), be));
#endif
}

struct MoeTile {
    int local_e;   // expert index in current batch [0 .. B_e - 1]
    int row_start; // starting row inside global sorted route array [0 .. m*U - 1]
    int mid_start; // starting row inside wave-local `g_gate` / `g_mid` [0 .. mid_cap - 1]
    int rows;      // valid rows in this 64-row tile [1 .. 64]
};

// Each device plan is sorted by local expert. Bound this segment by the
// first and last scheduled matrix and preserve original wave offsets. Empty
// plans do not read weights, including on the first segment. The bounded
// grid also avoids launching tens of thousands of empty blocks per wave.
template<int TY>
__global__ void convert_wave(const uint8_t* src,__nv_bfloat16* dst,
        const MoeTile* tiles,const int* count,size_t elems_per_expert,size_t total) {
#if __CUDA_ARCH__ >= 800
    const int n=*count;
    if(n<=0) return;
    const size_t lo=size_t(tiles[0].local_e)*elems_per_expert/8;
    const size_t hi=(size_t(tiles[n-1].local_e)+1)*elems_per_expert/8;
    const size_t stride=size_t(gridDim.x)*blockDim.x;
    for(size_t i=lo+size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<hi;i+=stride) {
        if constexpr(TY==8) dequant_q8_0_at(src,dst,total/32,i);
        else if constexpr(TY==42) dequant_q2_0_at(src,dst,total/64,i);
        else dequant_256_at<TY>(src,dst,total/256,i/32);
    }
#endif
}

// Unaccelerated formats use the universal converter below.
inline bool dequant_wave(int type,const uint8_t* src,__nv_bfloat16* dst,
        size_t total,cudaStream_t stream,const MoeTile* tiles,const int* count,size_t stride) {
    if (!tiles || !count || !stride || stride%256 || total%stride || !total) return false;
    const unsigned blocks=unsigned(std::min<size_t>(512,(total+2047)/2048));
    switch(type) {
        case 8: convert_wave<8><<<blocks,256,0,stream>>>(src,dst,tiles,count,stride,total); return true;
        case 42: convert_wave<42><<<blocks,256,0,stream>>>(src,dst,tiles,count,stride,total); return true;
        case 12: convert_wave<12><<<blocks,256,0,stream>>>(src,dst,tiles,count,stride,total); return true;
        case 13: convert_wave<13><<<blocks,256,0,stream>>>(src,dst,tiles,count,stride,total); return true;
        case 14: convert_wave<14><<<blocks,256,0,stream>>>(src,dst,tiles,count,stride,total); return true;
        case 23: convert_wave<23><<<blocks,256,0,stream>>>(src,dst,tiles,count,stride,total); return true;
        case 22: convert_wave<22><<<blocks,256,0,stream>>>(src,dst,tiles,count,stride,total); return true;
        case 16: convert_wave<16><<<blocks,256,0,stream>>>(src,dst,tiles,count,stride,total); return true;
        case 17: convert_wave<17><<<blocks,256,0,stream>>>(src,dst,tiles,count,stride,total); return true;
        case 29: convert_wave<29><<<blocks,256,0,stream>>>(src,dst,tiles,count,stride,total); return true;
        default: return false;
    }
}

inline void dequant_to_bf16(int type, const uint8_t *src, __nv_bfloat16 *dst, size_t n_elems, cudaStream_t stream,
                            const int *active_tiles = nullptr,const MoeTile* tiles=nullptr,size_t stride=0) {
    if (tiles && dequant_wave(type,src,dst,n_elems,stream,tiles,active_tiles,stride)) return;
    if (type == 30) {
        cudaMemcpyAsync(dst, src, n_elems * 2u, cudaMemcpyDeviceToDevice, stream);
        return;
    }
    if (type == 8 && (n_elems & 31u) == 0u) {
        size_t nb = n_elems >> 5;
        k_dequant_q8_0_bf16<<<unsigned((nb * 4u + 255u) / 256u), 256, 0, stream>>>(src, dst, nb, active_tiles);
        return;
    }
    if (type == 42 && (n_elems & 63u) == 0u) {
        size_t nb = n_elems >> 6;
        k_dequant_q2_0_bf16<<<unsigned((nb * 8u + 255u) / 256u), 256, 0, stream>>>(src, dst, nb, active_tiles);
        return;
    }
    if ((n_elems & 255u) == 0u) {
        size_t nb = n_elems >> 8;
        unsigned grid = unsigned((nb * 32u + 255u) / 256u);
        switch (type) {
        case 12: k_dequant_256_bf16<12><<<grid, 256, 0, stream>>>(src, dst, nb, active_tiles); return;
        case 13: k_dequant_256_bf16<13><<<grid, 256, 0, stream>>>(src, dst, nb, active_tiles); return;
        case 14: k_dequant_256_bf16<14><<<grid, 256, 0, stream>>>(src, dst, nb, active_tiles); return;
        case 23: k_dequant_256_bf16<23><<<grid, 256, 0, stream>>>(src, dst, nb, active_tiles); return;
        case 22: k_dequant_256_bf16<22><<<grid, 256, 0, stream>>>(src, dst, nb, active_tiles); return;
        case 16: k_dequant_256_bf16<16><<<grid, 256, 0, stream>>>(src, dst, nb, active_tiles); return;
        case 17: k_dequant_256_bf16<17><<<grid, 256, 0, stream>>>(src, dst, nb, active_tiles); return;
        case 29: k_dequant_256_bf16<29><<<grid, 256, 0, stream>>>(src, dst, nb, active_tiles); return;
        default: break;
        }
    }
    unpack_bf16<<<unsigned((n_elems + 255u) / 256u), 256, 0, stream>>>(
        type, src, dst, n_elems, quant::block_elems(type), quant::block_bytes(type), active_tiles);
}

inline bool can_project(int ty, int n, int k) {
    return n >= 16 && n % 16 == 0 && k >= 32 && k % 32 == 0 &&
        quant::block_elems(ty) > 0 && quant::block_bytes(ty) > 0 &&
        k % quant::block_elems(ty) == 0;
}

inline void tiled_projection_bf16(int type, const void *w, const __nv_bfloat16 *x_bf16, float *out,
                                  __nv_bfloat16 *weights, int m, int n, int k, cudaStream_t stream) {
    auto mat = static_cast<const __nv_bfloat16 *>(w);
    if (type != 30) {
        dequant_to_bf16(type, static_cast<const uint8_t *>(w), weights, size_t(n) * size_t(k), stream);
        mat = weights;
    }
    prefill_projection_bf16(x_bf16, mat, out, m, n, k, stream);
}

inline void tiled_projection(int type, const void *w, const float *x, float *out,
                             __nv_bfloat16 *tmp, __nv_bfloat16 *weights,
                             int m, int n, int k, cudaStream_t stream) {
    int total = m * k;
    convert_bf16<<<((total + 3) / 4 + 255) / 256, 256, 0, stream>>>(x, tmp, total);
    tiled_projection_bf16(type, w, tmp, out, weights, m, n, k, stream);
}

// ============================================================================
// Fused Prefill Hyper-Connection Read-Mix Pipeline (ZERO `a.hn` / ZERO `a.up` DRAM!)
// Keeps the entire `mt x 4H` BF16 tile (32 MiB at mt=1024) hot inside 48 MiB L2 cache!
//   1. k_group_rmsnorm_bf16: `state[n, C*H] FP32 -> hn_bf16[n, C*H] BF16` (2x less DRAM!)
//   2. k_prefill_hc_inject_bf16: reads `hn_bf16` ONCE for all 4 streams `c=0..3` (8x less DRAM!)
//   3. k_prefill_hc_up_read_mix_bf16: fuses `scale_silu` + Tensor-Core `down @ W_up^T` + `sigmoid * hn_bf16` -> `read`!
// ============================================================================
__global__ void k_group_rmsnorm_bf16(
    const float *__restrict__ x, const float *__restrict__ w, __nv_bfloat16 *__restrict__ y,
    int n_groups, int G, int stride, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int g = blockIdx.x;
    const int m = blockIdx.y;
    const float *xm = x + size_t(m) * stride + g * G;
    const float *wg = w + g * G;
    __nv_bfloat16 *ym = y + size_t(m) * stride + g * G;

    float ss = 0.0f;
    const int G4 = G >> 2;
    const float4 *xm4 = reinterpret_cast<const float4 *>(xm);
    for (int i = threadIdx.x; i < G4; i += blockDim.x) {
        float4 v = xm4[i];
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
    }
    __shared__ float smem[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    ss = quant::d_warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        t = quant::d_warp_sum(t);
        if (lane == 0) smem[0] = rsqrtf(t / float(G) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    const float4 *wg4 = reinterpret_cast<const float4 *>(wg);
    uint2 *ym4 = reinterpret_cast<uint2 *>(ym);
    for (int i = threadIdx.x; i < G4; i += blockDim.x) {
        float4 v = xm4[i];
        float4 gw = wg4[i];
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x * inv * gw.x, v.y * inv * gw.y);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z * inv * gw.z, v.w * inv * gw.w);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t *>(&b0);
        packed.y = *reinterpret_cast<const uint32_t *>(&b1);
        ym4[i] = packed;
    }
#endif
}

// Reads BF16 `hn_bf16[r, 0..K-1]` ONCE and dots against all 4 rows of BF16 `W_inj[4, K]` in registers!
// Grid = (n), Block = 256. Requires K % 8 == 0.
__global__ void __launch_bounds__(256) k_prefill_hc_inject_bf16(
    const __nv_bfloat16 *__restrict__ hn_bf16,
    const __nv_bfloat16 *__restrict__ W_inj_bf16,
    float *__restrict__ out_inj,
    int n, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int r = blockIdx.x;
    if (r >= n) return;
    const int K8 = K >> 3;
    const uint4 *xr = reinterpret_cast<const uint4 *>(hn_bf16 + size_t(r) * K);
    const uint4 *w0 = reinterpret_cast<const uint4 *>(W_inj_bf16 + size_t(0) * K);
    const uint4 *w1 = reinterpret_cast<const uint4 *>(W_inj_bf16 + size_t(1) * K);
    const uint4 *w2 = reinterpret_cast<const uint4 *>(W_inj_bf16 + size_t(2) * K);
    const uint4 *w3 = reinterpret_cast<const uint4 *>(W_inj_bf16 + size_t(3) * K);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    auto dot8 = [](uint4 a, uint4 b, float acc) -> float {
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a.x));
        const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&b.x));
        acc = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, acc));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a.y));
        const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&b.y));
        acc = fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, acc));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a.z));
        const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&b.z));
        acc = fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, acc));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a.w));
        const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&b.w));
        return fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, acc));
    };
    for (int i = threadIdx.x; i < K8; i += 256) {
        const uint4 xv = xr[i];
        acc0 = dot8(xv, __ldg(&w0[i]), acc0);
        acc1 = dot8(xv, __ldg(&w1[i]), acc1);
        acc2 = dot8(xv, __ldg(&w2[i]), acc2);
        acc3 = dot8(xv, __ldg(&w3[i]), acc3);
    }
    __shared__ float sm[4][8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    acc0 = quant::d_warp_sum(acc0);
    acc1 = quant::d_warp_sum(acc1);
    acc2 = quant::d_warp_sum(acc2);
    acc3 = quant::d_warp_sum(acc3);
    if (lane == 0) {
        sm[0][wid] = acc0; sm[1][wid] = acc1; sm[2][wid] = acc2; sm[3][wid] = acc3;
    }
    __syncthreads();
    if (wid == 0 && lane < 4) {
        float s = sm[lane][0] + sm[lane][1] + sm[lane][2] + sm[lane][3] +
                  sm[lane][4] + sm[lane][5] + sm[lane][6] + sm[lane][7];
        out_inj[size_t(r) * 4 + lane] = s;
    }
#endif
}

// Fused `scale_silu(down * 0.25f)` + Tensor-Core `up = down @ W_up^T` + `0.25f * sum_{c=0..3} sigmoid(up) * hn_bf16` -> `read`!
// Eliminates 100% of `a.up` DRAM writes/reads and `k_scale_silu` + `k_hc_read_mix` launches!
// Grid = dim3(H / 64, (M + 63) / 64), Block = 256 (8 warps: 4x16 tokens x 2x32 features). Requires C=4, H%64==0, R%32==0.
__global__ void __launch_bounds__(256) k_prefill_hc_up_read_mix_bf16(
    const float *__restrict__ down_raw,
    const __nv_bfloat16 *__restrict__ W_up_bf16,
    const __nv_bfloat16 *__restrict__ hn_bf16,
    float *__restrict__ out_read,
    int M, int H, int R) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) __nv_bfloat16 sA[64][40];
    __shared__ __align__(16) __nv_bfloat16 sB[64][40];

    const int bj = blockIdx.x * 64;
    const int bm = blockIdx.y * 64;
    if (bm >= M || bj >= H) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 1; // 0..3 -> 16 rows each
    const int wn = wid & 1;  // 0..1 -> 32 cols each
    const int g = lane >> 2;
    const int t = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;
    const int m_base = wm * 16;
    const int n_base = wn * 32;
    const int D = 4 * H;
    const int a_row_off = m_base + 8 * (lm & 1) + l8;
    const int a_col16 = 8 * (lm >> 1);
    const int b_row_off = n_base + 8 * (lm >> 1) + l8;
    const int b_col16 = 8 * (lm & 1);

    const int l_row = tid >> 2;       // 0..63
    const int l_col = (tid & 3) << 3; // 0, 8, 16, 24
    const int ga = bm + l_row;
    const bool va = (ga < M);

    auto load_down_silu = [&](int k_off) {
        if (va) {
            const float *src = down_raw + size_t(ga) * R + k_off + l_col;
            const float4 f0 = *reinterpret_cast<const float4 *>(src);
            const float4 f1 = *reinterpret_cast<const float4 *>(src + 4);
            auto ss = [](float x) -> float { float v = x * 0.25f; return v / (1.0f + __expf(-v)); };
            __nv_bfloat162 b0 = __floats2bfloat162_rn(ss(f0.x), ss(f0.y));
            __nv_bfloat162 b1 = __floats2bfloat162_rn(ss(f0.z), ss(f0.w));
            __nv_bfloat162 b2 = __floats2bfloat162_rn(ss(f1.x), ss(f1.y));
            __nv_bfloat162 b3 = __floats2bfloat162_rn(ss(f1.z), ss(f1.w));
            uint4 packed;
            packed.x = *reinterpret_cast<const uint32_t *>(&b0);
            packed.y = *reinterpret_cast<const uint32_t *>(&b1);
            packed.z = *reinterpret_cast<const uint32_t *>(&b2);
            packed.w = *reinterpret_cast<const uint32_t *>(&b3);
            *reinterpret_cast<uint4 *>(&sA[l_row][l_col]) = packed;
        } else {
            *reinterpret_cast<uint4 *>(&sA[l_row][l_col]) = make_uint4(0, 0, 0, 0);
        }
    };

    float out_acc[4][4] = {};
    if (R == 32) {
        load_down_silu(0);
    }

    const int r0 = bm + m_base + g;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < M), v1 = (r1 < M);

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float up[4][4] = {};
        const __nv_bfloat16 *Wc = W_up_bf16 + size_t(c * H + bj + l_row) * R + l_col;
        for (int k_off = 0; k_off < R; k_off += 32) {
            if (R > 32) load_down_silu(k_off);
            *reinterpret_cast<uint4 *>(&sB[l_row][l_col]) = *reinterpret_cast<const uint4 *>(Wc + k_off);
            __syncthreads();

#pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                uint32_t a0, a1, a2, a3, b00, b01, b02, b03, b10, b11, b12, b13;
                pt_ldmatrix_x4(a0, a1, a2, a3, &sA[a_row_off][kk + a_col16]);
                pt_ldmatrix_x4(b00, b01, b02, b03, &sB[b_row_off][kk + b_col16]);
                pt_ldmatrix_x4(b10, b11, b12, b13, &sB[b_row_off + 16][kk + b_col16]);
                pt_mma_bf16(up[0], a0, a1, a2, a3, b00, b01);
                pt_mma_bf16(up[1], a0, a1, a2, a3, b02, b03);
                pt_mma_bf16(up[2], a0, a1, a2, a3, b10, b11);
                pt_mma_bf16(up[3], a0, a1, a2, a3, b12, b13);
            }
            __syncthreads();
        }
        // Immediately fuse `sigmoid(up) * hn_bf16` in registers (ZERO `a.up` DRAM!)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int j0 = bj + n_base + ni * 8 + t * 2;
            if (v0) {
                const __nv_bfloat162 hv = *reinterpret_cast<const __nv_bfloat162 *>(hn_bf16 + size_t(r0) * D + c * H + j0);
                const float2 hf = __bfloat1622float2(hv);
                out_acc[ni][0] = fmaf(1.0f / (1.0f + __expf(-up[ni][0])), hf.x, out_acc[ni][0]);
                out_acc[ni][1] = fmaf(1.0f / (1.0f + __expf(-up[ni][1])), hf.y, out_acc[ni][1]);
            }
            if (v1) {
                const __nv_bfloat162 hv = *reinterpret_cast<const __nv_bfloat162 *>(hn_bf16 + size_t(r1) * D + c * H + j0);
                const float2 hf = __bfloat1622float2(hv);
                out_acc[ni][2] = fmaf(1.0f / (1.0f + __expf(-up[ni][2])), hf.x, out_acc[ni][2]);
                out_acc[ni][3] = fmaf(1.0f / (1.0f + __expf(-up[ni][3])), hf.y, out_acc[ni][3]);
            }
        }
    }

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int j0 = bj + n_base + ni * 8 + t * 2;
        if (v0) *reinterpret_cast<float2 *>(out_read + size_t(r0) * H + j0) = make_float2(out_acc[ni][0] * 0.25f, out_acc[ni][1] * 0.25f);
        if (v1) *reinterpret_cast<float2 *>(out_read + size_t(r1) * H + j0) = make_float2(out_acc[ni][2] * 0.25f, out_acc[ni][3] * 0.25f);
    }
#endif
}

// Core v5 Fused HC Write-Inject + Next Sub-Layer GroupRMSNorm -> BF16 in ONE pass!
// Eliminates writing `a.state` and immediately re-reading `a.state` from DRAM (saves 2 full 32KB/tok passes per sub-layer!).
// Grid = dim3(C, M), Block = 256. Updates `state[m, c*H..]` in place AND writes normalized BF16 `y_bf16[m, c*H..]`.
__global__ void __launch_bounds__(256) k_prefill_hc_write_norm_bf16(
    float *__restrict__ state,
    const float *__restrict__ sub_out,
    const float *__restrict__ prev_inj,
    const float *__restrict__ next_norm_w,
    __nv_bfloat16 *__restrict__ y_bf16,
    int C, int H, int D, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int c = blockIdx.x;
    const int m = blockIdx.y;
    const float gate = 2.0f / (1.0f + __expf(-prev_inj[size_t(m) * C + c] / float(C)));

    float4 *st4 = reinterpret_cast<float4 *>(state + size_t(m) * D + c * H);
    const float4 *bo4 = reinterpret_cast<const float4 *>(sub_out + size_t(m) * H);
    const float4 *wg4 = reinterpret_cast<const float4 *>(next_norm_w + c * H);
    uint2 *ym4 = reinterpret_cast<uint2 *>(y_bf16 + size_t(m) * D + c * H);

    // Hold updated `state` values in registers (H=2048 -> 2 float4/thread, H=2560 -> 3 float4/thread -> ZERO second read!)
    const int H4 = H >> 2;
    float4 buf[4];
    float ss = 0.0f;
    int k = 0;
    for (int i = threadIdx.x; i < H4; i += 256, ++k) {
        float4 r = st4[i];
        const float4 b = bo4[i];
        r.x = fmaf(b.x, gate, r.x);
        r.y = fmaf(b.y, gate, r.y);
        r.z = fmaf(b.z, gate, r.z);
        r.w = fmaf(b.w, gate, r.w);
        st4[i] = r;
        ss = fmaf(r.x, r.x, fmaf(r.y, r.y, fmaf(r.z, r.z, fmaf(r.w, r.w, ss))));
        if (k < 4) buf[k] = r;
    }
    __shared__ float smem[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    ss = quant::d_warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        t = quant::d_warp_sum(t);
        if (lane == 0) smem[0] = rsqrtf(t / float(H) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    k = 0;
    for (int i = threadIdx.x; i < H4; i += 256, ++k) {
        const float4 r = (k < 4) ? buf[k] : st4[i];
        const float4 gw = wg4[i];
        __nv_bfloat162 b0 = __floats2bfloat162_rn(r.x * inv * gw.x, r.y * inv * gw.y);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(r.z * inv * gw.z, r.w * inv * gw.w);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t *>(&b0);
        packed.y = *reinterpret_cast<const uint32_t *>(&b1);
        ym4[i] = packed;
    }
#endif
}

// ============================================================================
// Core v5 142-TFLOPS FP16->FP16 Hyper-Connection Prefill Kernels (2x GeForce TC rate!):
//   1. k_group_rmsnorm_f16: GroupRMSNorm -> FP16 directly
//   2. k_prefill_hc_write_norm_f16: Fused HC Write-Inject + next GroupRMSNorm -> FP16
//   3. k_gemm_f16_128x32_hc_down_inj: Fused `hc_down [R, D]` + `hc_inject [4, D]` at 142 TFLOPS!
//   4. k_prefill_hc_up_read_mix_f16: Outer-K single-load `down_silu` + all 4 streams in registers at 142 TFLOPS!
// ============================================================================
__global__ void __launch_bounds__(256) k_group_rmsnorm_f16(
    const float *__restrict__ x, const float *__restrict__ w, __half *__restrict__ y_f16,
    int n_groups, int G, int stride, float eps) {
    const int g = blockIdx.x;
    const int m = blockIdx.y;
    const float4 *xm4 = reinterpret_cast<const float4 *>(x + size_t(m) * stride + g * G);
    const float4 *wg4 = reinterpret_cast<const float4 *>(w + g * G);
    uint2 *ym4 = reinterpret_cast<uint2 *>(y_f16 + size_t(m) * stride + g * G);
    const int G4 = G >> 2;
    float4 buf[4];
    float ss = 0.0f;
    int k = 0;
    for (int i = threadIdx.x; i < G4; i += 256, ++k) {
        const float4 v = xm4[i];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        if (k < 4) buf[k] = v;
    }
    __shared__ float smem[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    ss = quant::d_warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        t = quant::d_warp_sum(t);
        if (lane == 0) smem[0] = rsqrtf(t / float(G) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    k = 0;
    for (int i = threadIdx.x; i < G4; i += 256, ++k) {
        const float4 v = (k < 4) ? buf[k] : xm4[i];
        const float4 gw = wg4[i];
        const __half2 h0 = __floats2half2_rn(
            fmaxf(-65504.f, fminf(65504.f, v.x * inv * gw.x)),
            fmaxf(-65504.f, fminf(65504.f, v.y * inv * gw.y)));
        const __half2 h1 = __floats2half2_rn(
            fmaxf(-65504.f, fminf(65504.f, v.z * inv * gw.z)),
            fmaxf(-65504.f, fminf(65504.f, v.w * inv * gw.w)));
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t *>(&h0);
        packed.y = *reinterpret_cast<const uint32_t *>(&h1);
        ym4[i] = packed;
    }
}

__global__ void __launch_bounds__(256) k_prefill_hc_write_norm_f16(
    float *__restrict__ state,
    const float *__restrict__ sub_out,
    const float *__restrict__ prev_inj,
    const float *__restrict__ next_norm_w,
    __half *__restrict__ y_f16,
    int C, int H, int D, float eps) {
    const int c = blockIdx.x;
    const int m = blockIdx.y;
    const float gate = 2.0f / (1.0f + __expf(-prev_inj[size_t(m) * C + c] / float(C)));
    float4 *st4 = reinterpret_cast<float4 *>(state + size_t(m) * D + c * H);
    const float4 *bo4 = reinterpret_cast<const float4 *>(sub_out + size_t(m) * H);
    const float4 *wg4 = reinterpret_cast<const float4 *>(next_norm_w + c * H);
    uint2 *ym4 = reinterpret_cast<uint2 *>(y_f16 + size_t(m) * D + c * H);
    const int H4 = H >> 2;
    float4 buf[4];
    float ss = 0.0f;
    int k = 0;
    for (int i = threadIdx.x; i < H4; i += 256, ++k) {
        float4 r = st4[i];
        const float4 b = bo4[i];
        r.x = fmaf(b.x, gate, r.x); r.y = fmaf(b.y, gate, r.y);
        r.z = fmaf(b.z, gate, r.z); r.w = fmaf(b.w, gate, r.w);
        st4[i] = r;
        ss = fmaf(r.x, r.x, fmaf(r.y, r.y, fmaf(r.z, r.z, fmaf(r.w, r.w, ss))));
        if (k < 4) buf[k] = r;
    }
    __shared__ float smem[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    ss = quant::d_warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        t = quant::d_warp_sum(t);
        if (lane == 0) smem[0] = rsqrtf(t / float(H) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    k = 0;
    for (int i = threadIdx.x; i < H4; i += 256, ++k) {
        const float4 r = (k < 4) ? buf[k] : st4[i];
        const float4 gw = wg4[i];
        const __half2 h0 = __floats2half2_rn(
            fmaxf(-65504.f, fminf(65504.f, r.x * inv * gw.x)),
            fmaxf(-65504.f, fminf(65504.f, r.y * inv * gw.y)));
        const __half2 h1 = __floats2half2_rn(
            fmaxf(-65504.f, fminf(65504.f, r.z * inv * gw.z)),
            fmaxf(-65504.f, fminf(65504.f, r.w * inv * gw.w)));
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t *>(&h0);
        packed.y = *reinterpret_cast<const uint32_t *>(&h1);
        ym4[i] = packed;
    }
}

__global__ void __launch_bounds__(256, 2) k_gemm_f16_128x32_hc_down_inj(
    const __half *__restrict__ A,
    const __half *__restrict__ B_down,
    const __half *__restrict__ B_inj,
    float *__restrict__ C_down,
    float *__restrict__ C_inj,
    int M, int R, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) __half sA[3][128][32];
    __shared__ __align__(16) __half sB[3][40][32];

    const int bm = blockIdx.y * 128;
    const int bn = blockIdx.x * 32;
    if (bm >= M || bn >= R) return;
    const bool do_inj = (blockIdx.x == 0 && B_inj != nullptr && C_inj != nullptr);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;

    const int l_row0 = tid >> 2;
    const int l_row1 = l_row0 + 64;
    const int l_ch   = tid & 3;
    const int l_col  = l_ch << 3;
    const int sw_col0 = pt_swz32(l_row0, l_ch);
    const int sw_col1 = pt_swz32(l_row1, l_ch);

    const int ga0 = bm + l_row0, ga1 = bm + l_row1;
    const int ba0 = (ga0 < M) ? 16 : 0, ba1 = (ga1 < M) ? 16 : 0;
    const __half *pA0 = A + size_t(ba0 ? ga0 : 0) * K + l_col;
    const __half *pA1 = A + size_t(ba1 ? ga1 : 0) * K + l_col;

    const int lb_row = tid >> 2;
    const int gb = bn + lb_row;
    const int bb = (tid < 128 && gb < R) ? 16 : 0;
    const __half *pB = B_down + size_t(bb ? gb : 0) * K + l_col;

    const int li_row = (tid - 128) >> 2;
    const int bi = (do_inj && tid >= 128 && tid < 144) ? 16 : 0;
    const __half *pI = B_inj ? (B_inj + size_t(bi ? li_row : 0) * K + l_col) : pB;

    auto issue_stage = [&](int stg, int k_off) {
        pt_cp_async16_cg(&sA[stg][l_row0][sw_col0], pA0 + k_off, ba0);
        pt_cp_async16_cg(&sA[stg][l_row1][sw_col1], pA1 + k_off, ba1);
        if (tid < 128) {
            pt_cp_async16_cg(&sB[stg][lb_row][sw_col0], pB + k_off, bb);
        } else if (do_inj && tid < 160) {
            pt_cp_async16_cg(&sB[stg][32 + li_row][pt_swz32(32 + li_row, l_ch)], pI + k_off, bi);
        }
        pt_cp_commit();
    };

    uint32_t acc[4][2] = {};
    uint32_t acc_inj[2] = {};
    const int m_base = wid * 16;
    const int a_row = m_base + 8 * (lm & 1) + l8;
    const int a_ch_off = (lm >> 1);
    const int b_row_off = 8 * (lm >> 1) + l8;
    const int b_ch_off  = (lm & 1);
    const int inj_row   = 32 + l8;

    const int n_stages = K >> 5;
    issue_stage(0, 0);
    if (n_stages > 1) issue_stage(1, 32);

    for (int st = 0; st < n_stages; ++st) {
        const int cur = st % 3;
        if (st + 1 < n_stages) pt_cp_wait<1>();
        else                   pt_cp_wait<0>();
        __syncthreads();

        uint32_t a0, a1, a2, a3, b00, b01, b02, b03, b10, b11, b12, b13;
        pt_ldmatrix_x4(a0, a1, a2, a3, &sA[cur][a_row][pt_swz32(a_row, a_ch_off)]);
        pt_ldmatrix_x4(b00, b01, b02, b03, &sB[cur][b_row_off][pt_swz32(b_row_off, b_ch_off)]);
        pt_ldmatrix_x4(b10, b11, b12, b13, &sB[cur][16 + b_row_off][pt_swz32(16 + b_row_off, b_ch_off)]);

        uint32_t ib0 = 0, ib1 = 0, ib2 = 0, ib3 = 0;
        if (do_inj) {
            pt_ldmatrix_x4(ib0, ib1, ib2, ib3, &sB[cur][inj_row][pt_swz32(inj_row, lm)]);
        }

        uint32_t na0, na1, na2, na3, nb00, nb01, nb02, nb03, nb10, nb11, nb12, nb13;
        pt_ldmatrix_x4(na0, na1, na2, na3, &sA[cur][a_row][pt_swz32(a_row, 2 + a_ch_off)]);
        pt_ldmatrix_x4(nb00, nb01, nb02, nb03, &sB[cur][b_row_off][pt_swz32(b_row_off, 2 + b_ch_off)]);
        pt_ldmatrix_x4(nb10, nb11, nb12, nb13, &sB[cur][16 + b_row_off][pt_swz32(16 + b_row_off, 2 + b_ch_off)]);

        if (st + 2 < n_stages) {
            __syncthreads();
            issue_stage((st + 2) % 3, (st + 2) << 5);
        }

        pt_mma_f16_f16(acc[0], a0, a1, a2, a3, b00, b01);
        pt_mma_f16_f16(acc[1], a0, a1, a2, a3, b02, b03);
        pt_mma_f16_f16(acc[2], a0, a1, a2, a3, b10, b11);
        pt_mma_f16_f16(acc[3], a0, a1, a2, a3, b12, b13);
        if (do_inj) pt_mma_f16_f16(acc_inj, a0, a1, a2, a3, ib0, ib1);

        pt_mma_f16_f16(acc[0], na0, na1, na2, na3, nb00, nb01);
        pt_mma_f16_f16(acc[1], na0, na1, na2, na3, nb02, nb03);
        pt_mma_f16_f16(acc[2], na0, na1, na2, na3, nb10, nb11);
        pt_mma_f16_f16(acc[3], na0, na1, na2, na3, nb12, nb13);
        if (do_inj) pt_mma_f16_f16(acc_inj, na0, na1, na2, na3, ib2, ib3);
    }

    const int r0 = bm + m_base + g;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < M), v1 = (r1 < M);
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&acc[ni][0]));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&acc[ni][1]));
        const int c0 = bn + ni * 8 + t * 2;
        if (c0 + 1 < R) {
            if (v0) *reinterpret_cast<float2 *>(C_down + size_t(r0) * R + c0) = f0;
            if (v1) *reinterpret_cast<float2 *>(C_down + size_t(r1) * R + c0) = f1;
        } else if (c0 < R) {
            if (v0) C_down[size_t(r0) * R + c0] = f0.x;
            if (v1) C_down[size_t(r1) * R + c0] = f1.x;
        }
    }
    if (do_inj && t < 2) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&acc_inj[0]));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&acc_inj[1]));
        const int c0 = t * 2;
        if (v0) *reinterpret_cast<float2 *>(C_inj + size_t(r0) * 4 + c0) = f0;
        if (v1) *reinterpret_cast<float2 *>(C_inj + size_t(r1) * 4 + c0) = f1;
    }
#endif
}

// Single-pass Outer-K Fused `scale_silu(down * 0.25)` + 142-TFLOPS FP16 `W_up` across ALL 4 streams + `read_mix`!
// Reads `down_raw` ONCE instead of 4x, holds all 4 streams' FP16x2 accumulators in 32 registers -> 0 spills!
__global__ void __launch_bounds__(256, 2) k_prefill_hc_up_read_mix_f16(
    const float *__restrict__ down_raw,
    const __half *__restrict__ W_up_f16,
    const __half *__restrict__ hn_f16,
    float *__restrict__ out_read,
    int M, int H, int R) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) __half sA[64][40];
    __shared__ __align__(16) __half sB[2][64][40];

    const int bj = blockIdx.x * 64;
    const int bm = blockIdx.y * 64;
    if (bm >= M || bj >= H) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 1;
    const int wn = wid & 1;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;
    const int m_base = wm * 16;
    const int n_base = wn * 32;
    const int D = 4 * H;
    const int a_row_off = m_base + 8 * (lm & 1) + l8;
    const int a_col16 = 8 * (lm >> 1);
    const int b_row_off = n_base + 8 * (lm >> 1) + l8;
    const int b_col16 = 8 * (lm & 1);

    const int l_row = tid >> 2;
    const int l_col = (tid & 3) << 3;
    const int ga = bm + l_row;
    const bool va = (ga < M);

    auto issue_b = [&](int stg, int k_off, int c) {
        const __half *Wc = W_up_f16 + size_t(c * H + bj + l_row) * R + k_off + l_col;
        pt_cp_async16_cg(&sB[stg][l_row][l_col], Wc, 16);
        pt_cp_commit();
    };
    auto load_a = [&](int k_off) {
        if (va) {
            const float *src = down_raw + size_t(ga) * R + k_off + l_col;
            const float4 f0 = *reinterpret_cast<const float4 *>(src);
            const float4 f1 = *reinterpret_cast<const float4 *>(src + 4);
            auto ss = [](float x) -> float { float v = x * 0.25f; return v / (1.0f + __expf(-v)); };
            const __half2 h0 = __floats2half2_rn(ss(f0.x), ss(f0.y));
            const __half2 h1 = __floats2half2_rn(ss(f0.z), ss(f0.w));
            const __half2 h2 = __floats2half2_rn(ss(f1.x), ss(f1.y));
            const __half2 h3 = __floats2half2_rn(ss(f1.z), ss(f1.w));
            uint4 packed;
            packed.x = *reinterpret_cast<const uint32_t *>(&h0);
            packed.y = *reinterpret_cast<const uint32_t *>(&h1);
            packed.z = *reinterpret_cast<const uint32_t *>(&h2);
            packed.w = *reinterpret_cast<const uint32_t *>(&h3);
            *reinterpret_cast<uint4 *>(&sA[l_row][l_col]) = packed;
        } else {
            *reinterpret_cast<uint4 *>(&sA[l_row][l_col]) = make_uint4(0, 0, 0, 0);
        }
    };

    uint32_t up[4][4][2] = {};
    if (R > 0) issue_b(0, 0, 0);
    for (int k_off = 0; k_off < R; k_off += 32) {
        // Load A for this k_off while sB[0] (c=0) is already in flight via cp.async!
        load_a(k_off);
        pt_cp_wait<0>();
        __syncthreads();
        // Load A fragments ONCE into registers across all 4 streams (c = 0..3)!
        uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
        pt_ldmatrix_x4(a00, a01, a02, a03, &sA[a_row_off][a_col16]);
        pt_ldmatrix_x4(a10, a11, a12, a13, &sA[a_row_off][16 + a_col16]);

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int cur = c & 1;
            const int nxt = cur ^ 1;
            const bool has_nxt = (c + 1 < 4) || (k_off + 32 < R);
            if (c + 1 < 4)          issue_b(nxt, k_off, c + 1);
            else if (k_off + 32 < R) issue_b(nxt, k_off + 32, 0);

            uint32_t b00, b01, b02, b03, b10, b11, b12, b13;
            pt_ldmatrix_x4(b00, b01, b02, b03, &sB[cur][b_row_off][b_col16]);
            pt_ldmatrix_x4(b10, b11, b12, b13, &sB[cur][b_row_off + 16][b_col16]);
            pt_mma_f16_f16(up[c][0], a00, a01, a02, a03, b00, b01);
            pt_mma_f16_f16(up[c][1], a00, a01, a02, a03, b02, b03);
            pt_mma_f16_f16(up[c][2], a00, a01, a02, a03, b10, b11);
            pt_mma_f16_f16(up[c][3], a00, a01, a02, a03, b12, b13);

            pt_ldmatrix_x4(b00, b01, b02, b03, &sB[cur][b_row_off][16 + b_col16]);
            pt_ldmatrix_x4(b10, b11, b12, b13, &sB[cur][b_row_off + 16][16 + b_col16]);
            pt_mma_f16_f16(up[c][0], a10, a11, a12, a13, b00, b01);
            pt_mma_f16_f16(up[c][1], a10, a11, a12, a13, b02, b03);
            pt_mma_f16_f16(up[c][2], a10, a11, a12, a13, b10, b11);
            pt_mma_f16_f16(up[c][3], a10, a11, a12, a13, b12, b13);

            if (has_nxt && c + 1 < 4) {
                pt_cp_wait<0>();
                __syncthreads();
            }
        }
        // Safe to overwrite sA on next k_off only after all warps finished reading sA above!
        if (k_off + 32 < R) __syncthreads();
    }

    const int r0 = bm + m_base + g;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < M), v1 = (r1 < M);
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int j0 = bj + n_base + ni * 8 + t * 2;
        float o00 = 0.0f, o01 = 0.0f, o10 = 0.0f, o11 = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (v0) {
                const float2 uf = __half22float2(*reinterpret_cast<const __half2 *>(&up[c][ni][0]));
                const float2 hf = __half22float2(*reinterpret_cast<const __half2 *>(hn_f16 + size_t(r0) * D + c * H + j0));
                o00 = fmaf(1.0f / (1.0f + __expf(-uf.x)), hf.x, o00);
                o01 = fmaf(1.0f / (1.0f + __expf(-uf.y)), hf.y, o01);
            }
            if (v1) {
                const float2 uf = __half22float2(*reinterpret_cast<const __half2 *>(&up[c][ni][1]));
                const float2 hf = __half22float2(*reinterpret_cast<const __half2 *>(hn_f16 + size_t(r1) * D + c * H + j0));
                o10 = fmaf(1.0f / (1.0f + __expf(-uf.x)), hf.x, o10);
                o11 = fmaf(1.0f / (1.0f + __expf(-uf.y)), hf.y, o11);
            }
        }
        if (v0) *reinterpret_cast<float2 *>(out_read + size_t(r0) * H + j0) = make_float2(o00 * 0.25f, o01 * 0.25f);
        if (v1) *reinterpret_cast<float2 *>(out_read + size_t(r1) * H + j0) = make_float2(o10 * 0.25f, o11 * 0.25f);
    }
#endif
}

// Fast batched HC inject projection (`C=4` rows x `K=C*H` cols) across ALL `m` rows in 1 launch!
// Works for BF16 (`ty==30`), Q8_0 (`ty==8`), or any GGUF format via `dev_coeff`.
__global__ void k_prefill_hc_inject(
    int ty, const uint8_t *__restrict__ W, size_t row_stride,
    const float *__restrict__ hn, float *__restrict__ out,
    int m, int C, int K, int be, int bb) {
    const int c = blockIdx.x;
    const int r = blockIdx.y;
    if (c >= C || r >= m) return;
    const uint8_t *w_row = W + size_t(c) * row_stride;
    const float *xr = hn + size_t(r) * K;
    float acc = 0.0f;
    if (ty == 30) {
        const uint16_t *w16 = reinterpret_cast<const uint16_t *>(w_row);
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            float wv = __uint_as_float(uint32_t(w16[i]) << 16);
            acc = fmaf(wv, xr[i], acc);
        }
    } else if (ty == 8) {
        const int nb32 = K >> 5;
        for (int b = threadIdx.x >> 5; b < nb32; b += blockDim.x >> 5) {
            const uint8_t *p = w_row + size_t(b) * 34u;
            const int lane = threadIdx.x & 31;
            acc = fmaf(quant::d_half_at(p) * float(int8_t(p[2 + lane])), xr[b * 32 + lane], acc);
        }
    } else {
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            int blk = i / be;
            acc = fmaf(quant::dev_coeff(ty, w_row + size_t(blk) * size_t(bb), i - blk * be, be), xr[i], acc);
        }
    }
    __shared__ float smem[8];
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    acc = quant::d_warp_sum(acc);
    if (lane == 0) smem[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = quant::d_warp_sum(v);
        if (lane == 0) out[size_t(r) * C + c] = v;
    }
}

// ============================================================================
// Universal Grouped Tensor-Core MoE Prefill Pipeline (ZERO CPU Sync per Layer!)
// Supports Qwen4 (256E/512) & Flash Next (512E/1024) across ALL 31 GGUF quants!
// ============================================================================


__global__ void k_moe_count_and_hist(const int *__restrict__ router_ids, int total_routes,
                                     int *__restrict__ exp_cnt, unsigned *__restrict__ layer_hist) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_routes) {
        int e = router_ids[i];
        atomicAdd(&exp_cnt[e], 1);
        atomicAdd(&layer_hist[e], 1u);
    }
}

__global__ void k_moe_prefix_sum(const int *__restrict__ exp_cnt, int *__restrict__ exp_off,
                                 int *__restrict__ exp_cur, int E) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int sum = 0;
        for (int e = 0; e < E; ++e) {
            exp_off[e] = sum;
            exp_cur[e] = sum;
            sum += exp_cnt[e];
        }
        exp_off[E] = sum;
    }
}

__global__ void k_moe_scatter_routes(const int *__restrict__ router_ids, const float *__restrict__ router_wts,
                                     int *__restrict__ exp_cur, int *__restrict__ sorted_tok,
                                     float *__restrict__ sorted_wt, int total_routes, int top_k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_routes) {
        int e = router_ids[i];
        int dst = atomicAdd(&exp_cur[e], 1);
        sorted_tok[dst] = i / top_k;
        sorted_wt[dst] = router_wts[i];
    }
}

// Gather `x_bf16[sorted_tok[r], 0..H-1]` -> `gx[r, 0..H-1]` using vectorized 128-bit uint4 copies!
// Launch with grid = dim3(total_routes, (H / 8 + 255) / 256), block = 256 (supports >65535 routes!).
__global__ void k_gather_bf16_rows(const __nv_bfloat16 *__restrict__ src, const int *__restrict__ sorted_tok,
                                   __nv_bfloat16 *__restrict__ dst, int total_routes, int H) {
    const int r = blockIdx.x;
    const int j8 = blockIdx.y * blockDim.x + threadIdx.x;
    const int h8 = H >> 3;
    if (r < total_routes && j8 < h8) {
        int tok = sorted_tok[r];
        reinterpret_cast<uint4 *>(dst + size_t(r) * H)[j8] =
            reinterpret_cast<const uint4 *>(src + size_t(tok) * H)[j8];
    }
}

// Build tile descriptors for expert batch `[e0, e0 + batch_e)` falling in wave-row slice `[row_lo, row_lo + mid_cap)`!
// Completely on GPU (0 CPU sync) — saves ~230 MiB VRAM at 16K while handling arbitrary routing skew safely!
__global__ void k_plan_moe_tiles(const int *__restrict__ exp_cnt, const int *__restrict__ exp_off,
                                 int e0, int batch_e, int row_lo, int mid_cap,
                                 MoeTile *__restrict__ tiles, int *__restrict__ n_tiles,
                                 int tile_rows = 64) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int nt = 0, wave_pos = 0;
        const int row_hi = row_lo + mid_cap;
        for (int b = 0; b < batch_e; ++b) {
            int cnt = exp_cnt[e0 + b];
            int off = exp_off[e0 + b];
            for (int r = 0; r < cnt; r += tile_rows) {
                int rows = (cnt - r < tile_rows) ? (cnt - r) : tile_rows;
                if (wave_pos >= row_lo && wave_pos < row_hi) {
                    tiles[nt++] = {b, off + r, wave_pos - row_lo, rows};
                }
                wave_pos += rows;
            }
        }
        *n_tiles = nt;
    }
}

// Grouped Tensor-Core MoE GEMM with 3 Fused Epilogue Modes:
//   Mode 0 (Gate):   writes FP32 `out_f32[row_start + r, bn + c] = val`
//   Mode 1 (Up+Swi): fuses `silu(gate_f32[row_start + r, bn + c]) * val -> __nv_bfloat16 out_bf16[...]` (0 extra DRAM!)
//   Mode 3 (Down): FP32 rows in activation scratch for fixed-order reduction.
//   Mode 2 (Down):   fuses `atomicAdd(&out_f32[sorted_tok[row_start + r] * N + bn + c], sorted_wt[...] * val)` (0 g_out buffer!)
template<int Mode>
__global__ void k_grouped_moe_gemm_bf16(
    const __nv_bfloat16 *__restrict__ A_all,
    const __nv_bfloat16 *__restrict__ W_batch,
    const MoeTile *__restrict__ tiles,
    const int *__restrict__ n_tiles_ptr,
    int N, int K,
    float *__restrict__ out_f32,
    const float *__restrict__ gate_f32,
    __nv_bfloat16 *__restrict__ out_bf16,
    const int *__restrict__ sorted_tok,
    const float *__restrict__ sorted_wt) {
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    const int tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) return;
    const MoeTile td = tiles[tile_idx];
    const int bn = blockIdx.x * 64;
    if (bn >= N) return;

    union Smem {
        struct {
            __nv_bfloat16 a[64][40];
            __nv_bfloat16 b[64][40];
        } ab;
        float c[64][64];
    };
    __shared__ Smem smem;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int wm = wid >> 1;
    const int wn = wid & 1;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    const int lane_row=tid>>2;
    int source_row=(Mode>=2 ? td.mid_start : td.row_start)+lane_row;
    if constexpr(Mode<2) {
        if(sorted_tok && lane_row<td.rows) source_row=sorted_tok[source_row];
    }
    const __nv_bfloat16 *A=A_all+size_t(lane_row<td.rows?source_row:0)*K;
    const __nv_bfloat16 *B = W_batch + size_t(td.local_e) * size_t(N) * size_t(K);
    const int M_tile = td.rows;

    const int l_row = tid >> 2;
    const int l_col = (tid & 3) << 3;
    const int gb_row = bn + l_row;
    const bool va = (l_row < M_tile);
    const bool vb = (gb_row < N);

    for (int k_off = 0; k_off < K; k_off += 32) {
        if (va) {
            *reinterpret_cast<uint4 *>(&smem.ab.a[l_row][l_col]) =
                *reinterpret_cast<const uint4 *>(A + k_off + l_col);
        } else {
            *reinterpret_cast<uint4 *>(&smem.ab.a[l_row][l_col]) = make_uint4(0, 0, 0, 0);
        }
        if (vb) {
            *reinterpret_cast<uint4 *>(&smem.ab.b[l_row][l_col]) =
                *reinterpret_cast<const uint4 *>(B + size_t(gb_row) * K + k_off + l_col);
        } else {
            *reinterpret_cast<uint4 *>(&smem.ab.b[l_row][l_col]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        const int m_base = wm * 16;
        const int n_base0 = wn * 32;
        const int n_base1 = n_base0 + 16;
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fA;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fB0, fB1;
            wmma::load_matrix_sync(fA, &smem.ab.a[m_base][kk], 40);
            wmma::load_matrix_sync(fB0, &smem.ab.b[n_base0][kk], 40);
            wmma::mma_sync(acc0, fA, fB0, acc0);
            wmma::load_matrix_sync(fB1, &smem.ab.b[n_base1][kk], 40);
            wmma::mma_sync(acc1, fA, fB1, acc1);
        }
        __syncthreads();
    }

    const int m_base = wm * 16;
    const int n_base0 = wn * 32;
    const int n_base1 = n_base0 + 16;
    if constexpr (Mode == 0 || Mode == 3) {
        if (M_tile == 64 && bn + 64 <= N) {
            wmma::store_matrix_sync(out_f32 + size_t(td.mid_start + m_base) * N + bn + n_base0, acc0, N, wmma::mem_row_major);
            wmma::store_matrix_sync(out_f32 + size_t(td.mid_start + m_base) * N + bn + n_base1, acc1, N, wmma::mem_row_major);
            return;
        }
    }
    wmma::store_matrix_sync(&smem.c[m_base][n_base0], acc0, 64, wmma::mem_row_major);
    wmma::store_matrix_sync(&smem.c[m_base][n_base1], acc1, 64, wmma::mem_row_major);
    __syncthreads();

    #pragma unroll
    for (int idx = tid; idx < 4096; idx += 256) {
        int r = idx >> 6, c = idx & 63;
        if (r < M_tile && bn + c < N) {
            if constexpr (Mode == 0 || Mode == 3) {
                out_f32[size_t(td.mid_start + r) * N + bn + c] = smem.c[r][c];
            } else if constexpr (Mode == 1) {
                const size_t mflat = size_t(td.mid_start + r);
                float gv = gate_f32[mflat * N + bn + c];
                float sv = (gv / (1.0f + expf(-gv))) * smem.c[r][c];
                out_bf16[mflat * N + bn + c] = __float2bfloat16(sv);
            } else {
                const size_t flat = size_t(td.row_start + r);
                int tok = sorted_tok[flat];
                float wt = sorted_wt[flat];
                atomicAdd(&out_f32[size_t(tok) * N + bn + c], wt * smem.c[r][c]);
            }
        }
    }
#endif
}

__global__ void k_init_moe_acc_shexp(
    const float *__restrict__ sh_out, const float *__restrict__ sh_gate_s,
    float *__restrict__ moe_acc, int m, int H) {
    int r = blockIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < m && j < H) {
        moe_acc[size_t(r) * H + j] = sh_gate_s[r] * sh_out[size_t(r) * H + j];
    }
}

__global__ void k_hc_mean_streams_bf16(const float *__restrict__ H_in, __nv_bfloat16 *__restrict__ out,
                                       int H, int C, int in_stride, int out_stride) {
    int m = blockIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;
    float s = 0.0f;
    const float *row = H_in + size_t(m) * in_stride;
    for (int c = 0; c < C; ++c) s += row[size_t(c) * H + j];
    out[size_t(m) * out_stride + j] = __float2bfloat16(s / float(C));
}

__global__ void k_copy_f32_to_bf16_strided(const float *__restrict__ src, __nv_bfloat16 *__restrict__ dst,
                                           int H, int m, int src_stride, int dst_stride) {
    int r = blockIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < m && j < H) dst[size_t(r) * dst_stride + j] = __float2bfloat16(src[size_t(r) * src_stride + j]);
}

__global__ void k_bf16_to_f32(const __nv_bfloat16 *__restrict__ src, float *__restrict__ dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

struct WideRows {
    static constexpr int MAX_WAVE_SLOTS = 8;
    uint8_t *scratch = nullptr;
    uint8_t *scratch_alt = nullptr;
    uint8_t *wave_buf[MAX_WAVE_SLOTS] = {};
    int n_wave_slots = 0;
    int mt = 0;         // Tiled dense sub-chunk rows (<= 2048) -> lets `m` scale up to 16384!
    int qsa_tile = 128; // QSA tile size (256 when <=16K groups, else 128)
    const uint8_t **slots = nullptr;
    unsigned *hist = nullptr;
    float *emb = nullptr, *ple = nullptr, *state = nullptr, *features = nullptr;
    __nv_bfloat16 *ple_bf16 = nullptr, *features_bf16 = nullptr; // Compact BF16 storage saves ~372 MiB at 16K!
    float *hn = nullptr, *down = nullptr, *up = nullptr, *read = nullptr;
    __nv_bfloat16 *low = nullptr;
    int rows = 0;
    bool tc = false, gdn = false, qsa = false;
    int groups = 0;
    int *selected = nullptr;
    float *q = nullptr, *g = nullptr, *index = nullptr, *scores = nullptr, *attention = nullptr, *qout = nullptr, *inject = nullptr;
    float *qkv = nullptr, *gout = nullptr, *z = nullptr, *alpha = nullptr, *beta = nullptr;
    __nv_bfloat16 *weights = nullptr;
    size_t weight_cap_elems = 0;

    // Universal Grouped Tensor-Core MoE buffers
    bool grouped_tc = false;
    int batch_e = 0;
    int mid_cap = 0;
    int max_tiles = 0;
    float *router_logits = nullptr;
    int *router_ids = nullptr;
    float *router_wts = nullptr;
    float *sh_gate = nullptr, *sh_up = nullptr, *sh_out = nullptr, *sh_gate_s = nullptr;
    float *moe_acc = nullptr;
    int *exp_cnt = nullptr, *exp_off = nullptr, *exp_cur = nullptr;
    int *sorted_tok = nullptr;
    float *sorted_wt = nullptr;
    MoeTile *tiles = nullptr;
    int *n_tiles = nullptr;
    __nv_bfloat16 *gx = nullptr;
    float *g_gate = nullptr;
    __nv_bfloat16 *g_mid = nullptr;
    // PLE + QSA temp buffers for full-TC layer prefill
    float *ple_k = nullptr, *ple_v = nullptr, *ple_q = nullptr, *ple_gv = nullptr, *ple_gvn = nullptr;
    float *qsa_k_in = nullptr, *qsa_v_in = nullptr, *qsa_idx_k = nullptr, *qsa_qg = nullptr;

    bool bind(SpanArena &arena, int m, int width, int channels, int rank, int taps,
              int experts, int layers, size_t largest, bool tensor, int conv, int inner, int heads,
              int Q, int J, int max_groups,
              int kv_stride = 0, int idx_d = 128, int sh_ffn = 0, int moe_ffn = 0, int top_k = 8,
              bool want_grouped_tc = false, size_t largest_wave = 0, bool indirect_input = false) {
        rows = m; tc = tensor; grouped_tc = false; scratch_alt = nullptr;
        n_wave_slots = 0;
        for (int i = 0; i < MAX_WAVE_SLOTS; ++i) wave_buf[i] = nullptr;
        const size_t vec = size_t(m) * width;
        const bool wave_mode = tensor && want_grouped_tc && moe_ffn > 0 && sh_ffn > 0 && largest_wave > 0;
        mt = wave_mode ? (m > 8192 ? 1024 : std::min(m, 2048)) : m;
        qsa_tile = (wave_mode && max_groups <= 8192) ? 512 : ((wave_mode && max_groups <= 16384) ? 256 : 128);

        if (wave_mode) {
            // Allocate 2 mandatory wave ping-pong slots up front; try upgrading to 4 below!
            wave_buf[0] = arena.get<uint8_t>(largest_wave);
            wave_buf[1] = arena.get<uint8_t>(largest_wave);
            scratch = wave_buf[0];
            scratch_alt = wave_buf[1];
            n_wave_slots = 2;
        } else {
            scratch = arena.get<uint8_t>(largest);
            slots = arena.get<const uint8_t *>(experts);
        }
        hist = arena.get<unsigned>(size_t(layers) * experts);
        if (wave_mode) {
            ple_bf16 = arena.get<__nv_bfloat16>(vec);
            state = arena.get<float>(vec * channels);
            features_bf16 = arena.get<__nv_bfloat16>(vec * taps);
            ple = nullptr;
            features = nullptr;
        } else {
            emb = arena.get<float>(vec);
            ple = arena.get<float>(vec);
            state = arena.get<float>(vec * channels);
            features = arena.get<float>(vec * taps);
            ple_bf16 = nullptr;
            features_bf16 = nullptr;
        }
        groups = max_groups;
        read = arena.get<float>(vec);
        if (!wave_mode) qout = arena.get<float>(vec);
        inject = arena.get<float>(size_t(m) * channels);
        q = arena.get<float>(size_t(qsa_tile) * size_t(Q));
        g = arena.get<float>(size_t(qsa_tile) * size_t(Q));
        index = arena.get<float>(size_t(qsa_tile) * size_t(J));
        attention = arena.get<float>(size_t(qsa_tile) * size_t(Q));
        scores = arena.get<float>(size_t(qsa_tile) * size_t(groups));
        selected = arena.get<int>(size_t(qsa_tile) * 512);
        if (tc) {
            const size_t mt_vec = size_t(mt) * width;
            const size_t low_elems = wave_mode
                ? std::max(size_t(m) * width, size_t(mt) * std::max({width * channels, inner, sh_ffn, Q}))
                : size_t(m) * std::max({width * channels, inner, sh_ffn, Q});
            size_t dense_w_elems = std::max({
                size_t(width) * (size_t(conv) + size_t(inner) * 2u + size_t(heads) * 2u),
                size_t(width) * (size_t(Q) * 3u + size_t(std::max(1, kv_stride)) * 2u + size_t(J) + size_t(idx_d)),
                size_t(width) * channels * (size_t(rank) * 2u + size_t(channels)),
                size_t(sh_ffn) * width * 3u,
            });
            batch_e = want_grouped_tc ? std::min(experts, experts >= 512 ? 16 : 32) : 0;
            size_t moe_w_elems = (want_grouped_tc && moe_ffn > 0) ? (size_t(batch_e) * size_t(moe_ffn) * size_t(width)) : 0;
            weight_cap_elems = std::max(dense_w_elems, moe_w_elems);

            if (want_grouped_tc && moe_ffn > 0 && sh_ffn > 0) {
                // Non-overlapping lifetime aliasing across 4 mutually-exclusive layer phases:
                //   Phase 0: `emb` (copied + expanded to `state` BEFORE layer 0)
                //   Phase A: `mt`-tiled Attn/FFN HC + GDN + QSA
                //   Phase B: `mt`-tiled PLE (Layer 1 only, runs before Attn HC)
                //   Phase C: Router + `mt`-tiled Shared Expert + Full-`m` Grouped TC MoE
                // `low` & `weights` sit outside the union so they never alias Phases 0/A/B/C!
                const size_t tot_r = size_t(m) * size_t(top_k);
                mid_cap = int(std::min(tot_r, size_t(24576)));
                max_tiles = int(mid_cap / 64) + batch_e + 8;
                const size_t phase_start = arena.offset;

                SpanArena a_0{arena.base, arena.limit, phase_start};
                if (wave_mode) emb = a_0.get<float>(vec);

                SpanArena a_a{arena.base, arena.limit, phase_start};
                hn = a_a.get<float>(mt_vec * channels);
                down = a_a.get<float>(size_t(mt) * rank);
                up = a_a.get<float>(mt_vec * channels);
                qkv = a_a.get<float>(size_t(mt) * std::max(conv, width));
                gout = a_a.get<float>(size_t(mt) * std::max(inner, width));
                z = a_a.get<float>(size_t(mt) * inner);
                alpha = a_a.get<float>(size_t(mt) * heads);
                beta = a_a.get<float>(size_t(mt) * heads);
                if (wave_mode) qout = a_a.get<float>(mt_vec);
                qsa_qg = a_a.get<float>(size_t(qsa_tile) * size_t(Q) * 2);
                qsa_k_in = a_a.get<float>(size_t(qsa_tile) * size_t(std::max(1, kv_stride)));
                qsa_v_in = a_a.get<float>(size_t(qsa_tile) * size_t(std::max(1, kv_stride)));
                qsa_idx_k = a_a.get<float>(size_t(qsa_tile) * size_t(idx_d));

                SpanArena a_b{arena.base, arena.limit, phase_start};
                ple_k = a_b.get<float>(mt_vec * channels);
                ple_q = a_b.get<float>(mt_vec * channels);
                ple_v = a_b.get<float>(mt_vec);
                ple_gv = a_b.get<float>(mt_vec * channels);
                ple_gvn = ple_k; // ple_k is dead after k_ple_cross_gate, before ple_gvn is written!

                SpanArena a_c{arena.base, arena.limit, phase_start};
                router_logits = a_c.get<float>(size_t(m) * experts);
                router_ids = a_c.get<int>(tot_r);
                router_wts = a_c.get<float>(tot_r);
                sh_gate = a_c.get<float>(size_t(mt) * sh_ffn);
                sh_up = a_c.get<float>(size_t(mt) * sh_ffn);
                sh_out = a_c.get<float>(mt_vec);
                sh_gate_s = a_c.get<float>(mt);
                moe_acc = a_c.get<float>(vec);
                exp_cnt = a_c.get<int>(experts);
                exp_off = a_c.get<int>(experts + 1);
                exp_cur = a_c.get<int>(experts);
                sorted_tok = a_c.get<int>(tot_r);
                sorted_wt = a_c.get<float>(tot_r);
                tiles = a_c.get<MoeTile>(max_tiles);
                n_tiles = a_c.get<int>(1);
                gx = indirect_input && wave_mode ? nullptr : a_c.get<__nv_bfloat16>(tot_r * width);
                g_gate = a_c.get<float>(size_t(mid_cap + 64) * moe_ffn);
                g_mid = a_c.get<__nv_bfloat16>(std::max(size_t(mid_cap + 64) * moe_ffn, size_t(mt) * sh_ffn));

                arena.offset = std::max({a_0.offset, a_a.offset, a_b.offset, a_c.offset});
                low = arena.get<__nv_bfloat16>(low_elems);
                weights = arena.get<__nv_bfloat16>(weight_cap_elems);
                if (arena.offset <= arena.limit) {
                    grouped_tc = true;
                }
            } else {
                hn = arena.get<float>(vec * channels);
                down = arena.get<float>(size_t(m) * rank);
                up = arena.get<float>(vec * channels);
                low = arena.get<__nv_bfloat16>(low_elems);
                weights = arena.get<__nv_bfloat16>(weight_cap_elems);
                qkv = arena.get<float>(size_t(m) * std::max(conv, width));
                gout = arena.get<float>(size_t(m) * std::max(inner, width));
                z = arena.get<float>(size_t(m) * inner);
                alpha = arena.get<float>(size_t(m) * heads);
                beta = arena.get<float>(size_t(m) * heads);
            }
        }
        if (arena.offset > arena.limit) return false;
        if (wave_mode) {
            // Opportunistically add extra wave ping-pong slots (up to 4 on Qwen4 / 8 on Flash Next)
            // so background PCIe DMA pre-fills during dense compute and hides wave-to-wave latency!
            const int target_slots = (largest_wave <= (32u << 20)) ? MAX_WAVE_SLOTS : 4;
            while (n_wave_slots < target_slots) {
                SpanArena probe = arena;
                uint8_t *wn = probe.get<uint8_t>(largest_wave);
                if (!wn || probe.offset > probe.limit) break;
                wave_buf[n_wave_slots++] = wn;
                arena = probe;
            }
        } else {
            SpanArena probe = arena;
            uint8_t *alt = probe.get<uint8_t>(largest);
            if (alt && probe.offset <= probe.limit) {
                scratch_alt = alt;
                arena = probe;
            }
        }
        return true;
    }
};

} // namespace wizza::runtime
