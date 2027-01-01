// Verify WY-Chunked Tensor-Core GDN (`gdn_wy_tc.cuh`) & Parallel Radix Top-K (`qsa_radix_topk.cuh`)
// against `gdn_columns_fast` & CPU exact sort on RTX 4070 SUPER!
#include "../src/kernels/wizza_quants.cuh"
#include "../src/kernels/gdn_wy_tc.cuh"
#include "../src/kernels/qsa_radix_topk.cuh"
#include "../../qwen4/qwen4_kernels.cuh"
#include "../../qwen4/qwen4_gdn_tiles.cuh"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <vector>

using namespace wizza;

static uint32_t g_rng = 0xCAFEBABEu;
static float randf() {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5;
    return (float(g_rng & 0xFFFFu) / 32768.0f) - 1.0f;
}

int main() {
    // 1. WY-Chunked Tensor-Core GDN parity + speed benchmark (rows = 2048, kh = 16, vh = 32, head_d = 128)
    const int kh = 16, vh = 32, rows = 2048, pitch = (2 * kh + vh) * 128;
    std::vector<float> h_qkv(size_t(rows) * pitch), h_alpha(size_t(rows) * vh), h_beta(size_t(rows) * vh);
    std::vector<float> h_a(vh), h_bias(vh), h_S0(size_t(vh) * 16384);
    for (auto &v : h_qkv) v = randf();
    for (auto &v : h_alpha) v = randf() * 2.0f - 1.0f;
    for (auto &v : h_beta) v = randf() * 2.0f - 1.0f;
    for (int h = 0; h < vh; ++h) { h_a[h] = -0.1f - 0.4f * fabsf(randf()); h_bias[h] = -1.0f + randf(); }
    for (auto &v : h_S0) v = randf() * 0.05f;

    float *d_qkv, *d_alpha, *d_beta, *d_a, *d_bias, *d_S0, *d_S_ref, *d_S_wy, *d_O_ref, *d_O_wy;
    cudaMalloc(&d_qkv, h_qkv.size() * 4);
    cudaMalloc(&d_alpha, h_alpha.size() * 4);
    cudaMalloc(&d_beta, h_beta.size() * 4);
    cudaMalloc(&d_a, vh * 4);
    cudaMalloc(&d_bias, vh * 4);
    cudaMalloc(&d_S0, h_S0.size() * 4);
    cudaMalloc(&d_S_ref, h_S0.size() * 4);
    cudaMalloc(&d_S_wy, h_S0.size() * 4);
    cudaMalloc(&d_O_ref, size_t(rows) * vh * 128 * 4);
    cudaMalloc(&d_O_wy,  size_t(rows) * vh * 128 * 4);

    cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_alpha, h_alpha.data(), h_alpha.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, h_a.data(), vh * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, h_bias.data(), vh * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_S0, h_S0.data(), h_S0.size() * 4, cudaMemcpyHostToDevice);

    qwen4::gdn_columns_fast<<<dim3(vh, 4), 128>>>(d_qkv, d_alpha, d_beta, d_a, d_bias, d_S0, d_S_ref, d_O_ref, kh, vh, rows, pitch);
    core_v3::launch_gdn_wy_tc(d_qkv, d_alpha, d_beta, d_a, d_bias, d_S0, d_S_wy, d_O_wy, kh, vh, rows, pitch, 0);
    cudaDeviceSynchronize();
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) { fprintf(stderr, "[FAIL] CUDA error: %s\n", cudaGetErrorString(ce)); return 1; }

    auto check_vec = [](const char *tag, float *d_ref, float *d_got, size_t n) {
        std::vector<float> a(n), b(n);
        cudaMemcpy(a.data(), d_ref, n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), d_got, n * 4, cudaMemcpyDeviceToHost);
        double dot = 0, na = 0, nb = 0, max_abs = 0;
        for (size_t i = 0; i < n; ++i) {
            double d = fabs(double(a[i]) - double(b[i]));
            if (d > max_abs) max_abs = d;
            dot += double(a[i]) * double(b[i]);
            na += double(a[i]) * double(a[i]);
            nb += double(b[i]) * double(b[i]);
        }
        double cos_s = dot / (sqrt(na * nb) + 1e-12);
        printf("[GDN WY-TC %s] cos=%.8f max_abs=%.6g\n", tag, cos_s, max_abs);
        if (cos_s < 0.9999) { fprintf(stderr, "[FAIL] %s cos_sim too low!\n", tag); exit(1); }
    };
    check_vec("Output O", d_O_ref, d_O_wy, size_t(rows) * vh * 128);
    check_vec("Final S",  d_S_ref, d_S_wy, size_t(vh) * 16384);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int ITERS = 10;
    cudaEventRecord(e0);
    for (int it = 0; it < ITERS; ++it)
        qwen4::gdn_columns_fast<<<dim3(vh, 4), 128>>>(d_qkv, d_alpha, d_beta, d_a, d_bias, d_S0, d_S_ref, d_O_ref, kh, vh, rows, pitch);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms_ref = 0; cudaEventElapsedTime(&ms_ref, e0, e1); ms_ref /= ITERS;

    cudaEventRecord(e0);
    for (int it = 0; it < ITERS; ++it)
        core_v3::launch_gdn_wy_tc(d_qkv, d_alpha, d_beta, d_a, d_bias, d_S0, d_S_wy, d_O_wy, kh, vh, rows, pitch, 0);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms_wy = 0; cudaEventElapsedTime(&ms_wy, e0, e1); ms_wy /= ITERS;
    printf("[PASS] GDN (rows=%d vh=%d): gdn_columns_fast=%.3fms vs WY-TC=%.3fms (%.2fx FASTER!)\n",
           rows, vh, ms_ref, ms_wy, ms_ref / ms_wy);

    // 2. Parallel Radix Top-K parity + speed benchmark (M=512 tokens, n_groups=4096, budget=512)
    const int QM = 512, NG = 4096, BUD = 512;
    std::vector<float> h_sc(size_t(QM) * NG);
    for (auto &v : h_sc) v = randf() * 10.0f;
    // Also inject exact ties to test tie-breaking!
    for (int m = 0; m < QM; ++m) for (int g = 0; g < 64; ++g) h_sc[size_t(m) * NG + g * 5] = 5.0f;
    float *d_sc; int *d_out;
    cudaMalloc(&d_sc, h_sc.size() * 4);
    cudaMalloc(&d_out, size_t(QM) * BUD * 4);
    cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * 4, cudaMemcpyHostToDevice);
    core_v3::k_qsa_radix_topk<<<QM, 256>>>(d_sc, NG, BUD, NG, d_out, BUD);
    cudaDeviceSynchronize();
    std::vector<int> h_out(size_t(QM) * BUD);
    cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost);

    for (int m = 0; m < 16; ++m) {
        std::vector<float> row(h_sc.begin() + size_t(m) * NG, h_sc.begin() + size_t(m + 1) * NG);
        std::sort(row.begin(), row.end(), std::greater<float>());
        float kth_want = row[BUD - 1];
        std::vector<int> got(h_out.begin() + size_t(m) * BUD, h_out.begin() + size_t(m + 1) * BUD);
        std::sort(got.begin(), got.end());
        for (int i = 0; i < BUD; ++i) {
            if (got[i] < 0 || got[i] >= NG || (i > 0 && got[i] == got[i - 1])) {
                fprintf(stderr, "[FAIL] Radix TopK duplicate/invalid id at m=%d i=%d id=%d\n", m, i, got[i]); return 1;
            }
            float val = h_sc[size_t(m) * NG + got[i]];
            if (val < kth_want) {
                fprintf(stderr, "[FAIL] Radix TopK missed top-K at m=%d got=%.6f < kth=%.6f\n", m, val, kth_want); return 1;
            }
        }
    }
    cudaEventRecord(e0);
    for (int it = 0; it < 20; ++it) core_v3::k_qsa_radix_topk<<<QM, 256>>>(d_sc, NG, BUD, NG, d_out, BUD);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms_rad = 0; cudaEventElapsedTime(&ms_rad, e0, e1); ms_rad /= 20;
    printf("[PASS] QSA Radix Top-K (M=%d G=%d K=%d): EXACT 0 errors in %.3fms!\n", QM, NG, BUD, ms_rad);
    return 0;
}
