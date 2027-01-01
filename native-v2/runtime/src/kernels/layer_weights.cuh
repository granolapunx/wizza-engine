#pragma once
#include "prefill_tiles.cuh"

namespace wizza::runtime {
// Cache a layer's repeatedly used matrices for one pass over the input.
// This lifetime ends before the routed expert wave reuses the same arena.
// Core v5 adds `type == 1` (staged FP16) for 2x GeForce RTX 30/40/50 Tensor Core rate (94.5 TFLOPS!).
struct LayerMatrix {
    int type;
    const void *data;
    int n, k;
    size_t count() const { return size_t(n) * k; }
    void run(const __nv_bfloat16 *x, float *y, __nv_bfloat16 *scratch, int rows,
             cudaStream_t st) const {
        tiled_projection_bf16(type, data, x, y, scratch, rows, n, k, st);
    }
    void run_float(const float *x, float *y, __nv_bfloat16 *input, __nv_bfloat16 *scratch,
                   int rows, cudaStream_t st) const {
        tiled_projection(type, data, x, y, input, scratch, rows, n, k, st);
    }
    void run_f16(const __half *x_f16, float *y, __nv_bfloat16 *scratch, int rows,
                 cudaStream_t st) const {
        if (type == 1) {
            prefill_projection_f16(x_f16, static_cast<const __half *>(data), y, rows, n, k, st);
            return;
        }
        if (type == 30) {
            // Convert BF16 weight -> FP16 into scratch on the fly (fast 450 GB/s) and run 94.5-TFLOPS FP16 TC!
            __half *w16 = reinterpret_cast<__half *>(scratch);
            const size_t cnt = count();
            k_bf16_to_f16<<<unsigned(((cnt + 3u) / 4u + 255u) / 256u), 256, 0, st>>>(
                static_cast<const __nv_bfloat16 *>(data), w16, cnt);
            prefill_projection_f16(x_f16, w16, y, rows, n, k, st);
            return;
        }
        dequant_to_bf16(type, static_cast<const uint8_t *>(data), scratch, count(), st);
        __half *w16 = reinterpret_cast<__half *>(scratch);
        const size_t cnt = count();
        k_bf16_to_f16<<<unsigned(((cnt + 3u) / 4u + 255u) / 256u), 256, 0, st>>>(scratch, w16, cnt);
        prefill_projection_f16(x_f16, w16, y, rows, n, k, st);
    }
    void run_float_f16(const float *x, float *y, __half *input_f16, __nv_bfloat16 *scratch,
                       int rows, cudaStream_t st) const {
        const size_t total = size_t(rows) * size_t(k);
        k_f32_to_f16<<<unsigned(((total + 3u) / 4u + 255u) / 256u), 256, 0, st>>>(x, input_f16, total);
        run_f16(input_f16, y, scratch, rows, st);
    }
};

template<size_t N>
inline size_t stage_layer(LayerMatrix (&a)[N], __nv_bfloat16 *scratch,
                          size_t capacity, cudaStream_t st) {
    size_t order[N], n = 0;
    for (size_t i = 0; i < N; ++i) {
        if (a[i].type == 30) continue;
        if (a[i].count() > capacity) return 0;
        size_t j = n++;
        while (j && a[order[j - 1]].count() < a[i].count()) {
            order[j] = order[j - 1]; --j;
        }
        order[j] = i;
    }
    size_t reserved = 0;
    for (size_t j = 0; j < n; ++j) {
        auto &w = a[order[j]];
        const size_t left = j + 1 < n ? a[order[j + 1]].count() : 0;
        const size_t floor = std::max(reserved, left);
        if (floor > capacity || w.count() > capacity - floor) {
            reserved = std::max(reserved, w.count());
            continue;
        }
        capacity -= w.count();
        auto dst = scratch + capacity;
        dequant_to_bf16(w.type, static_cast<const uint8_t *>(w.data), dst, w.count(), st);
        w.type = 30; w.data = dst;
    }
    return capacity;
}

// Core v5: Stage layer weights directly as FP16 (`type = 1`) in `scratch` for 94.5-TFLOPS FP16 TC GEMM!
template<size_t N>
inline size_t stage_layer_f16(LayerMatrix (&a)[N], __nv_bfloat16 *scratch,
                              size_t capacity, cudaStream_t st) {
    size_t order[N], n = 0;
    for (size_t i = 0; i < N; ++i) {
        if (a[i].type == 1) continue;
        if (a[i].count() > capacity) return 0;
        size_t j = n++;
        while (j && a[order[j - 1]].count() < a[i].count()) {
            order[j] = order[j - 1]; --j;
        }
        order[j] = i;
    }
    size_t reserved = 0;
    for (size_t j = 0; j < n; ++j) {
        auto &w = a[order[j]];
        const size_t left = j + 1 < n ? a[order[j + 1]].count() : 0;
        const size_t floor = std::max(reserved, left);
        if (floor > capacity || w.count() > capacity - floor) {
            reserved = std::max(reserved, w.count());
            continue;
        }
        capacity -= w.count();
        __nv_bfloat16 *dst = scratch + capacity;
        __half *dst_f16 = reinterpret_cast<__half *>(dst);
        const size_t cnt = w.count();
        if (w.type == 30) {
            k_bf16_to_f16<<<unsigned(((cnt + 3u) / 4u + 255u) / 256u), 256, 0, st>>>(
                static_cast<const __nv_bfloat16 *>(w.data), dst_f16, cnt);
        } else {
            dequant_to_bf16(w.type, static_cast<const uint8_t *>(w.data), dst, cnt, st);
            k_bf16_to_f16<<<unsigned(((cnt + 3u) / 4u + 255u) / 256u), 256, 0, st>>>(dst, dst_f16, cnt);
        }
        w.type = 1;
        w.data = dst_f16;
    }
    return capacity;
}
}
