// Wizza Native Nemo — Chunkwise WY Gated DeltaNet Prefill Kernel.
// NemoChonk Nano has 32 GDN-SSM layers with 24 heads, K=128, V=64, 3 virtual substeps/token.
// Each chunk of CH_TOK=16 tokens yields M_SUB=48 substeps.
//   Stage 1: decayed Gram matrices A (strict lower) and P (lower) per (chunk, head).
//   Stage 2: forward-substitution triangular solve (I + A) + chunk state & output update.
// Note: within each token t, substeps s = 3*t + {0, 1, 2} share the same decay alpha[t] applied
// at substep s = 3*t (substeps 3*t+1 and 3*t+2 have zero log-decay g=0 -> exp(0)=1!).
// Output matches gdp_batch<M> mathematically across arbitrary sequence length T.
#pragma once

constexpr int GDN_CH_TOK = 16;
constexpr int GDN_SUB = 3;
constexpr int GDN_M = GDN_CH_TOK * GDN_SUB; // 48 substeps per chunk
constexpr int GDN_H = 24;
constexpr int GDN_V = 64;
constexpr int GDN_K = 128;

// Stage 1: Compute per-chunk cumsum of log-decay and 48x48 decayed Gram matrices A and P.
// Grid: (n_chunks, 24), Block: 256 threads.
__global__ void gdn_nemo_gram_kernel(
    const float *x,      // [n_tok, P_stride] (q at +0, k at +3072, v at +12288)
    const float *alpha,  // [n_tok, A_stride]
    const float *beta,   // [n_tok, B_stride]
    const float *A_ssm,  // [24]
    const float *dt_b,   // [24]
    int n_tok, int x_stride, int a_stride, int b_stride,
    float *gcum_out,     // [n_chunks, 24, GDN_M]
    float *A_gram,       // [n_chunks, 24, GDN_M * GDN_M]
    float *P_gram) {     // [n_chunks, 24, GDN_M * GDN_M]
    int ch = blockIdx.x;
    int h = blockIdx.y;
    int t0 = ch * GDN_CH_TOK;
    int cur_tok = min(GDN_CH_TOK, n_tok - t0);
    if (cur_tok <= 0) return;
    int cur_m = cur_tok * GDN_SUB;
    int tid = threadIdx.x;

    // Shared memory: k_tile [48][128], q_tile [16][128], gcum[48], b_sig[48]
    // Total: (48 + 16) * 128 * 4 + 96 * 4 = 33,152 bytes (< 48 KB default SMEM).
    __shared__ float k_sh[GDN_M][GDN_K + 1];
    __shared__ float q_sh[GDN_CH_TOK][GDN_K + 1];
    __shared__ float g_sh[GDN_M];
    __shared__ float b_sh[GDN_M];

    float a_h = A_ssm[h], dt_h = dt_b[h];
    // Load k, q, gates, betas into shared memory.
    for (int i = tid; i < cur_m * GDN_K; i += blockDim.x) {
        int s = i / GDN_K, d = i % GDN_K;
        int tok = t0 + (s / GDN_SUB);
        int sub = s % GDN_SUB;
        k_sh[s][d] = x[size_t(tok) * x_stride + 3072 + (GDN_H * sub + h) * GDN_K + d];
    }
    for (int i = tid; i < cur_tok * GDN_K; i += blockDim.x) {
        int lt = i / GDN_K, d = i % GDN_K;
        q_sh[lt][d] = x[size_t(t0 + lt) * x_stride + h * GDN_K + d];
    }
    if (tid == 0) {
        float acc = 0.f;
        for (int lt = 0; lt < cur_tok; ++lt) {
            float bv = alpha[size_t(t0 + lt) * a_stride + h] + dt_h;
            float log_g = a_h * (bv > 20.f ? bv : log1pf(expf(bv)));
            acc += log_g;
            g_sh[lt * GDN_SUB + 0] = acc;
            g_sh[lt * GDN_SUB + 1] = acc;
            g_sh[lt * GDN_SUB + 2] = acc;
            for (int sub = 0; sub < GDN_SUB; ++sub) {
                b_sh[lt * GDN_SUB + sub] = sig(beta[size_t(t0 + lt) * b_stride + sub * GDN_H + h]);
            }
        }
    }
    __syncthreads();

    size_t g_base = (size_t(ch) * GDN_H + h) * GDN_M;
    if (tid < cur_m) gcum_out[g_base + tid] = g_sh[tid];

    float *Ap = A_gram + (size_t(ch) * GDN_H + h) * (GDN_M * GDN_M);
    float *Pp = P_gram + (size_t(ch) * GDN_H + h) * (GDN_M * GDN_M);

    // Strictly lower A[r, c] for r > c (all cur_m x cur_m substeps)
    for (int idx = tid; idx < cur_m * cur_m; idx += blockDim.x) {
        int r = idx / cur_m, c = idx % cur_m;
        if (c < r) {
            float dec = expf(g_sh[r] - g_sh[c]);
            float dot = 0.f;
#pragma unroll 4
            for (int d = 0; d < GDN_K; ++d) dot = fmaf(k_sh[r][d], k_sh[c][d], dot);
            Ap[r * GDN_M + c] = dot * dec * b_sh[r];
        } else {
            Ap[r * GDN_M + c] = 0.f;
        }
    }
    // Lower P[lt, c] for query token lt (at substep r = lt*3+2) vs earlier key substep c <= r.
    for (int idx = tid; idx < cur_tok * cur_m; idx += blockDim.x) {
        int lt = idx / cur_m, c = idx % cur_m;
        int r = lt * GDN_SUB + 2;
        if (c <= r) {
            float dec = expf(g_sh[r] - g_sh[c]);
            float dot = 0.f;
#pragma unroll 4
            for (int d = 0; d < GDN_K; ++d) dot = fmaf(q_sh[lt][d], k_sh[c][d], dot);
            Pp[lt * GDN_M + c] = dot * dec;
        } else {
            Pp[lt * GDN_M + c] = 0.f;
        }
    }
}

// Stage 2: Chunk-serial scan per (head, v_col_slice=16) keeping state slice in registers.
// Grid: (GDN_V / 16 = 4, 24), Block: 64 threads (4 warps x 16 cols? No, 16 threads x 4 warps = 64).
// Actually 1 thread per value column (64 cols -> 64 threads, Grid: (1, 24)) or 2 warps:
// Wait: 1 thread holds state S[128] for 1 value column i in [0..63]? 128 floats spills regs!
// Instead: 4 warps handle 4 rows of 32 K-elements? Better: 1 CTA per (v_slice=8, head=24) = 192 CTAs!
// Each CTA has 256 threads = 8 warps, 1 warp per value column i in [0..7] -> 4 floats/lane!
__global__ void gdn_nemo_fwd_kernel(
    float *state,        // [24, 64, 128] updated in-place
    const float *x,      // [n_tok, x_stride]
    const float *beta,   // [n_tok, b_stride]
    const float *gcum,   // [n_chunks, 24, GDN_M]
    const float *A_gram, // [n_chunks, 24, GDN_M * GDN_M]
    const float *P_gram, // [n_chunks, 24, GDN_M * GDN_M]
    int n_tok, int n_chunks, int x_stride, int b_stride,
    float *out, int out_stride) {
    int h = blockIdx.y;
    int col_local = threadIdx.x >> 5;   // 0..7
    int lane = threadIdx.x & 31;        // 0..31
    int i = blockIdx.x * 8 + col_local; // 0..63
    if (i >= GDN_V) return;

    float *st_ptr = state + (size_t(h) * GDN_V + i) * GDN_K;
    float s[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) s[r] = st_ptr[lane + 32 * r];

    // Shared delta values per value column [8][48] and decay buffers
    __shared__ float dlt[8][GDN_M];
    __shared__ float As[GDN_M][GDN_M];
    __shared__ float Ps[GDN_CH_TOK][GDN_M];
    __shared__ float ex0[GDN_M], ex1[GDN_M];

    for (int ch = 0; ch < n_chunks; ++ch) {
        int t0 = ch * GDN_CH_TOK;
        int cur_tok = min(GDN_CH_TOK, n_tok - t0);
        int cur_m = cur_tok * GDN_SUB;
        const float *gc = gcum + (size_t(ch) * GDN_H + h) * GDN_M;
        const float *Ap = A_gram + (size_t(ch) * GDN_H + h) * (GDN_M * GDN_M);
        const float *Pp = P_gram + (size_t(ch) * GDN_H + h) * (GDN_M * GDN_M);

        float sg = gc[cur_m - 1];
        for (int idx = threadIdx.x; idx < cur_m * GDN_M; idx += blockDim.x) {
            int r = idx / GDN_M, c = idx % GDN_M;
            As[r][c] = Ap[idx];
        }
        for (int idx = threadIdx.x; idx < cur_tok * GDN_M; idx += blockDim.x) {
            int r = idx / GDN_M, c = idx % GDN_M;
            Ps[r][c] = Pp[idx];
        }
        if (threadIdx.x < cur_m) {
            float gv = gc[threadIdx.x];
            ex0[threadIdx.x] = expf(gv);
            ex1[threadIdx.x] = expf(sg - gv);
        }
        __syncthreads();

        // Step A: compute RHS u[m] = beta_m * (v_m - exp(g_m) * (k_m . s_prev))
        // and forward-substitution solve dlt[m] = u[m] - sum_{c < m} A[m,c] * dlt[c]
        for (int m = 0; m < cur_m; ++m) {
            int lt = m / GDN_SUB, sub = m % GDN_SUB;
            const float *k = x + size_t(t0 + lt) * x_stride + 3072 + (GDN_H * sub + h) * GDN_K;
            float dot = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) dot += k[lane + 32 * r] * s[r];
            dot = sum(dot);
            if (!lane) {
                float vm = x[size_t(t0 + lt) * x_stride + 12288 + (GDN_H * sub + h) * GDN_V + i];
                float bm = sig(beta[size_t(t0 + lt) * b_stride + sub * GDN_H + h]);
                float rhs = (vm - ex0[m] * dot) * bm;
                float corr = 0.f;
                for (int c = 0; c < m; ++c) corr = fmaf(As[m][c], dlt[col_local][c], corr);
                dlt[col_local][m] = rhs - corr;
            }
        }
        __syncwarp();

        // Step B: output for each query token lt in [0..cur_tok-1]
        for (int lt = 0; lt < cur_tok; ++lt) {
            const float *qt = x + size_t(t0 + lt) * x_stride + h * GDN_K;
            float qdot = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) qdot += qt[lane + 32 * r] * s[r];
            qdot = sum(qdot);
            if (!lane) {
                int r_end = lt * GDN_SUB + 2;
                float yv = ex0[r_end] * qdot;
                for (int c = 0; c <= r_end; ++c) yv = fmaf(Ps[lt][c], dlt[col_local][c], yv);
                out[size_t(t0 + lt) * out_stride + h * GDN_V + i] = yv * 0.08838834764831845f;
            }
        }

        // Step C: advance chunk state s <- exp(sg) * s + sum_m exp(sg - g_m) * dlt[m] * k_m
        float exp_sg = ex0[cur_m - 1];
#pragma unroll
        for (int r = 0; r < 4; ++r) s[r] *= exp_sg;
        for (int m = 0; m < cur_m; ++m) {
            int lt = m / GDN_SUB, sub = m % GDN_SUB;
            float coef = ex1[m] * dlt[col_local][m];
            const float *k = x + size_t(t0 + lt) * x_stride + 3072 + (GDN_H * sub + h) * GDN_K;
#pragma unroll
            for (int r = 0; r < 4; ++r) s[r] = fmaf(coef, k[lane + 32 * r], s[r]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) st_ptr[lane + 32 * r] = s[r];
}

// Fast exact conv1d + L2 for arbitrary token count T (single launch, no branch recording).
__global__ void conv_l2_stream_kernel(
    float *x, float *hist, const float *w, int n_tok, int x_stride) {
    int i = blockIdx.x * 128 + threadIdx.x;
    float h0 = hist[3 * i], h1 = hist[3 * i + 1], h2 = hist[3 * i + 2];
    float w0 = w[4 * i], w1 = w[4 * i + 1], w2 = w[4 * i + 2], w3 = w[4 * i + 3];
    for (int t = 0; t < n_tok; ++t) {
        float xi = x[size_t(t) * x_stride + i];
        float y = silu(w0 * h0 + w1 * h1 + w2 * h2 + w3 * xi);
        h0 = h1; h1 = h2; h2 = xi;
        if (blockIdx.x < 96) y *= rsqrtf(blocksum(y * y) + 1e-6f);
        x[size_t(t) * x_stride + i] = y;
    }
    hist[3 * i] = h0; hist[3 * i + 1] = h1; hist[3 * i + 2] = h2;
}

// SMEM-staged register-resident direct GDN prefill scan (exact gdp_batch math).
// Stages 8 tokens of q/k/v/g/beta once into ~17 KB SMEM for all 8 warps while keeping
// state slice s[4] resident in registers across all n_tok tokens (zero Gram / zero serial lane==0 solve).
// Launch: dim3(GDN_V / 8, GDN_H), 256 threads.
__global__ void gdn_stream_direct_kernel(
    float *state, const float *x, const float *alpha, const float *beta,
    const float *A_ssm, const float *dt_b, int n_tok,
    int x_stride, int a_stride, int b_stride, float *out, int out_stride) {
    constexpr int GDN_DIRECT_T = 8;
    __shared__ float q_sh[GDN_DIRECT_T][GDN_K];
    __shared__ float k_sh[GDN_DIRECT_T][3][GDN_K];
    __shared__ float v_sh[GDN_DIRECT_T][3][8];
    __shared__ float g_sh[GDN_DIRECT_T];
    __shared__ float b_sh[GDN_DIRECT_T][3];

    int h = blockIdx.y;
    int tid = threadIdx.x;
    int col_local = tid >> 5;
    int lane = tid & 31;
    int i = blockIdx.x * 8 + col_local;
    if (i >= GDN_V) return;

    float a_h = A_ssm[h], dt_h = dt_b[h];
    float *st_ptr = state + (size_t(h) * GDN_V + i) * GDN_K;
    float s[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) s[r] = st_ptr[lane + 32 * r];

    for (int t0 = 0; t0 < n_tok; t0 += GDN_DIRECT_T) {
        int cur = min(GDN_DIRECT_T, n_tok - t0);
        for (int idx = tid; idx < cur * GDN_K; idx += 256) {
            int lt = idx >> 7, d = idx & 127;
            q_sh[lt][d] = x[size_t(t0 + lt) * x_stride + h * GDN_K + d];
        }
        for (int idx = tid; idx < cur * 3 * GDN_K; idx += 256) {
            int d = idx & 127, tmp = idx >> 7, sub = tmp % 3, lt = tmp / 3;
            k_sh[lt][sub][d] = x[size_t(t0 + lt) * x_stride + 3072 + (GDN_H * sub + h) * GDN_K + d];
        }
        if (tid < cur * 24) {
            int col = tid & 7, tmp = tid >> 3, sub = tmp % 3, lt = tmp / 3;
            v_sh[lt][sub][col] = x[size_t(t0 + lt) * x_stride + 12288 + (GDN_H * sub + h) * GDN_V + blockIdx.x * 8 + col];
        }
        if (tid < cur) {
            float bv = alpha[size_t(t0 + tid) * a_stride + h] + dt_h;
            g_sh[tid] = expf(a_h * (bv > 20.f ? bv : log1pf(expf(bv))));
#pragma unroll
            for (int sub = 0; sub < 3; ++sub)
                b_sh[tid][sub] = sig(beta[size_t(t0 + tid) * b_stride + sub * GDN_H + h]);
        }
        __syncthreads();

        for (int lt = 0; lt < cur; ++lt) {
            float gv = g_sh[lt];
#pragma unroll
            for (int r = 0; r < 4; ++r) s[r] *= gv;
#pragma unroll
            for (int sub = 0; sub < 3; ++sub) {
                const float *kp = k_sh[lt][sub];
                float dot = 0.f;
#pragma unroll
                for (int r = 0; r < 4; ++r) dot += kp[lane + 32 * r] * s[r];
                float dv = (v_sh[lt][sub][col_local] - sum(dot)) * b_sh[lt][sub];
#pragma unroll
                for (int r = 0; r < 4; ++r) s[r] += dv * kp[lane + 32 * r];
            }
            const float *qp = q_sh[lt];
            float v = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) v += qp[lane + 32 * r] * s[r];
            v = sum(v);
            if (!lane) out[size_t(t0 + lt) * out_stride + h * GDN_V + i] = v * 0.08838834764831845f;
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) st_ptr[lane + 32 * r] = s[r];
}
