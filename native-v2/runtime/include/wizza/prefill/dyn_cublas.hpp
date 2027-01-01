// include/wizza/prefill/dyn_cublas.hpp - Dynamic cuBLAS loader with native CUDA tiled GEMM fallback.
// Keeps Windows PE imports strictly KERNEL32.dll-only (zero static cublas.lib / cublasLt.lib import).
// Searches PATH, DLL directory, CUDA_PATH, and standard CUDA toolkit paths (v13/v12/v11) on Windows and Linux.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <library_types.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

typedef struct cublasContext* cublasHandle_t;

typedef enum {
    CUBLAS_STATUS_SUCCESS = 0,
    CUBLAS_STATUS_NOT_INITIALIZED = 1,
    CUBLAS_STATUS_ALLOC_FAILED = 3,
    CUBLAS_STATUS_INVALID_VALUE = 7,
    CUBLAS_STATUS_ARCH_MISMATCH = 8,
    CUBLAS_STATUS_EXECUTION_FAILED = 13,
    CUBLAS_STATUS_INTERNAL_ERROR = 14,
    CUBLAS_STATUS_NOT_SUPPORTED = 15,
} cublasStatus_t;

typedef enum {
    CUBLAS_OP_N = 0,
    CUBLAS_OP_T = 1,
    CUBLAS_OP_C = 2,
} cublasOperation_t;

typedef enum {
    CUBLAS_DEFAULT_MATH = 0,
    CUBLAS_TENSOR_OP_MATH = 1,
    CUBLAS_PEDANTIC_MATH = 2,
    CUBLAS_TF32_TENSOR_OP_MATH = 3,
} cublasMath_t;

typedef enum {
    CUBLAS_GEMM_DFALT = -1,
    CUBLAS_GEMM_DEFAULT = -1,
    CUBLAS_GEMM_ALGO0 = 0,
    CUBLAS_GEMM_ALGO2 = 2,
    CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99,
} cublasGemmAlgo_t;

typedef enum {
    CUBLAS_COMPUTE_16F = 64,
    CUBLAS_COMPUTE_32F = 68,
    CUBLAS_COMPUTE_32F_FAST_16F = 74,
    CUBLAS_COMPUTE_32F_FAST_16BF = 75,
    CUBLAS_COMPUTE_32F_FAST_TF32 = 77,
} cublasComputeType_t;

#ifndef CUBLASAPI
#if defined(_WIN32)
#define CUBLASAPI __stdcall
#else
#define CUBLASAPI
#endif
#endif

namespace wizza::prefill::dyncublas {

struct FakeHandle {
    uint32_t magic = 0x575A424Cu;
    cudaStream_t stream = nullptr;
};

struct Api {
    using PfnCreate = cublasStatus_t(CUBLASAPI*)(cublasHandle_t*);
    using PfnDestroy = cublasStatus_t(CUBLASAPI*)(cublasHandle_t);
    using PfnSetStream = cublasStatus_t(CUBLASAPI*)(cublasHandle_t, cudaStream_t);
    using PfnSetMathMode = cublasStatus_t(CUBLASAPI*)(cublasHandle_t, cublasMath_t);
    using PfnSetWorkspace = cublasStatus_t(CUBLASAPI*)(cublasHandle_t, void*, size_t);
    using PfnSgemm = cublasStatus_t(CUBLASAPI*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                                int, int, int, const float*,
                                                const float*, int, const float*, int,
                                                const float*, float*, int);
    using PfnGemmEx = cublasStatus_t(CUBLASAPI*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                                 int, int, int, const void*,
                                                 const void*, cudaDataType, int,
                                                 const void*, cudaDataType, int,
                                                 const void*, void*, cudaDataType, int,
                                                 cublasComputeType_t, cublasGemmAlgo_t);

    void* module = nullptr;
    bool loaded = false;
    PfnCreate fn_create = nullptr;
    PfnDestroy fn_destroy = nullptr;
    PfnSetStream fn_set_stream = nullptr;
    PfnSetMathMode fn_set_math_mode = nullptr;
    PfnSetWorkspace fn_set_workspace = nullptr;
    PfnSgemm fn_sgemm = nullptr;
    PfnGemmEx fn_gemm_ex = nullptr;

    static void* try_load_one(const std::string& path) {
#if defined(_WIN32)
        const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        if (wlen <= 1) return nullptr;
        std::wstring wp(static_cast<size_t>(wlen), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wp.data(), wlen);
        // LOAD_WITH_ALTERED_SEARCH_PATH lets cublas64_*.dll resolve sibling cublasLt64_*.dll in CUDA\bin.
        const bool is_abs = wp.size() >= 3 && (wp[1] == L':' || (wp[0] == L'\\' && wp[1] == L'\\'));
        if (is_abs) {
            if (GetFileAttributesW(wp.c_str()) == INVALID_FILE_ATTRIBUTES) return nullptr;
            return reinterpret_cast<void*>(LoadLibraryExW(wp.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH));
        }
        return reinterpret_cast<void*>(LoadLibraryW(wp.c_str()));
#else
        return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
    }

    static void* get_sym(void* mod, const char* name) {
#if defined(_WIN32)
        return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(mod), name));
#else
        return dlsym(mod, name);
#endif
    }

    void init() {
        std::vector<std::string> dirs;
#if defined(_WIN32)
        HMODULE self = nullptr;
        if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCWSTR>(&Api::instance), &self) && self != nullptr) {
            wchar_t mbuf[MAX_PATH * 2] = {};
            const DWORD n = GetModuleFileNameW(self, mbuf, static_cast<DWORD>(sizeof(mbuf) / sizeof(mbuf[0])));
            if (n > 0) {
                std::wstring ws(mbuf, n);
                const size_t cut = ws.find_last_of(L"\\/");
                if (cut != std::wstring::npos) {
                    ws.resize(cut);
                    const int ulen = WideCharToMultiByte(CP_UTF8, 0, ws.c_str(), -1, nullptr, 0, nullptr, nullptr);
                    if (ulen > 1) {
                        std::string u(static_cast<size_t>(ulen - 1), '\0');
                        WideCharToMultiByte(CP_UTF8, 0, ws.c_str(), -1, u.data(), ulen, nullptr, nullptr);
                        dirs.push_back(u);
                        dirs.push_back(u + "\\..");
                    }
                }
            }
        }
        if (const char* cp = std::getenv("CUDA_PATH"); cp && *cp) {
            dirs.push_back(std::string(cp) + "\\bin");
            dirs.push_back(std::string(cp) + "\\bin\\x64");
        }
        const char* versions[] = {"v13.1", "v13.0", "v12.9", "v12.8", "v12.6", "v12.4", "v12.2", "v12.1", "v12.0"};
        for (const char* v : versions) {
            dirs.push_back(std::string("C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\") + v + "\\bin");
            dirs.push_back(std::string("C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\") + v + "\\bin\\x64");
        }
        const char* names[] = {"cublas64_13.dll", "cublas64_12.dll", "cublas64_11.dll"};
        for (const char* nm : names) {
            if (void* m = try_load_one(nm)) { module = m; break; }
            for (const std::string& d : dirs) {
                if (void* m = try_load_one(d + "\\" + nm)) { module = m; break; }
            }
            if (module) break;
        }
#else
        if (const char* cp = std::getenv("CUDA_PATH"); cp && *cp) {
            dirs.push_back(std::string(cp) + "/lib64");
        }
        dirs.push_back("/usr/local/cuda/lib64");
        dirs.push_back("/usr/lib/x86_64-linux-gnu");
        dirs.push_back("/usr/lib/aarch64-linux-gnu");
        const char* names[] = {"libcublas.so.13", "libcublas.so.12", "libcublas.so.11", "libcublas.so"};
        for (const char* nm : names) {
            if (void* m = try_load_one(nm)) { module = m; break; }
            for (const std::string& d : dirs) {
                if (void* m = try_load_one(d + "/" + nm)) { module = m; break; }
            }
            if (module) break;
        }
#endif
        if (!module) return;
        fn_create = reinterpret_cast<PfnCreate>(get_sym(module, "cublasCreate_v2"));
        fn_destroy = reinterpret_cast<PfnDestroy>(get_sym(module, "cublasDestroy_v2"));
        fn_set_stream = reinterpret_cast<PfnSetStream>(get_sym(module, "cublasSetStream_v2"));
        fn_set_math_mode = reinterpret_cast<PfnSetMathMode>(get_sym(module, "cublasSetMathMode"));
        fn_set_workspace = reinterpret_cast<PfnSetWorkspace>(get_sym(module, "cublasSetWorkspace_v2"));
        fn_sgemm = reinterpret_cast<PfnSgemm>(get_sym(module, "cublasSgemm_v2"));
        fn_gemm_ex = reinterpret_cast<PfnGemmEx>(get_sym(module, "cublasGemmEx"));
        loaded = (fn_create && fn_destroy && fn_set_stream && fn_sgemm && fn_gemm_ex);
        if (!loaded) {
            std::fprintf(stderr, "wizza prefill: cuBLAS library found but missing required v2 symbols; using native CUDA GEMM fallback\n");
        } else {
            std::fprintf(stderr, "wizza prefill: dynamic cuBLAS Tensor-Core library loaded\n");
        }
    }

    static Api& instance() {
        static Api api;
        static std::once_flag once;
        std::call_once(once, [&] { api.init(); });
        return api;
    }
};

// Native CUDA 32x32 tiled FP32-accumulate GEMM fallback (used only if cublas DLL/SO is absent).
__device__ __forceinline__ float load_elem_f32(const void* ptr, int64_t idx, cudaDataType dt) {
    if (dt == CUDA_R_32F) return reinterpret_cast<const float*>(ptr)[idx];
    if (dt == CUDA_R_16F) return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    if (dt == CUDA_R_16BF) return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    return 0.0f;
}

__global__ void tiled_gemm_colmajor_f32_kernel(
    int transa, int transb, int m, int n, int k,
    float alpha,
    const void* __restrict__ A, cudaDataType ta, int lda,
    const void* __restrict__ B, cudaDataType tb, int ldb,
    float beta,
    float* __restrict__ C, int ldc) {
    __shared__ float sA[32][33];
    __shared__ float sB[32][33];
    const int row = blockIdx.x * 32 + threadIdx.x;
    const int col = blockIdx.y * 32 + threadIdx.y;
    float acc = 0.0f;
    for (int kk = 0; kk < k; kk += 32) {
        const int ak = kk + threadIdx.y;
        const int bk = kk + threadIdx.x;
        if (row < m && ak < k) {
            const int64_t ai = transa ? (static_cast<int64_t>(row) * lda + ak)
                                      : (static_cast<int64_t>(ak) * lda + row);
            sA[threadIdx.x][threadIdx.y] = load_elem_f32(A, ai, ta);
        } else {
            sA[threadIdx.x][threadIdx.y] = 0.0f;
        }
        if (col < n && bk < k) {
            const int64_t bi = transb ? (static_cast<int64_t>(bk) * ldb + col)
                                      : (static_cast<int64_t>(col) * ldb + bk);
            sB[threadIdx.x][threadIdx.y] = load_elem_f32(B, bi, tb);
        } else {
            sB[threadIdx.x][threadIdx.y] = 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 32; ++p) {
            acc = fmaf(sA[threadIdx.x][p], sB[p][threadIdx.y], acc);
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        const int64_t ci = static_cast<int64_t>(col) * ldc + row;
        C[ci] = (beta == 0.0f) ? (alpha * acc) : (alpha * acc + beta * C[ci]);
    }
}

inline cublasStatus_t fallback_gemm(cudaStream_t stream, cublasOperation_t transa, cublasOperation_t transb,
                                    int m, int n, int k, float alpha,
                                    const void* A, cudaDataType Atype, int lda,
                                    const void* B, cudaDataType Btype, int ldb,
                                    float beta, void* C, cudaDataType Ctype, int ldc) {
    if (Ctype != CUDA_R_32F || m < 0 || n < 0 || k < 0) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    const dim3 blk(32, 32);
    const dim3 grd(static_cast<unsigned>((m + 31) / 32), static_cast<unsigned>((n + 31) / 32));
    tiled_gemm_colmajor_f32_kernel<<<grd, blk, 0, stream>>>(
        transa == CUBLAS_OP_N ? 0 : 1, transb == CUBLAS_OP_N ? 0 : 1,
        m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta, static_cast<float*>(C), ldc);
    return (cudaGetLastError() == cudaSuccess) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}

}  // namespace wizza::prefill::dyncublas

inline cublasStatus_t cublasCreate(cublasHandle_t* handle) {
    if (!handle) return CUBLAS_STATUS_INVALID_VALUE;
    auto& api = wizza::prefill::dyncublas::Api::instance();
    if (api.loaded) return api.fn_create(handle);
    auto* fh = new wizza::prefill::dyncublas::FakeHandle();
    *handle = reinterpret_cast<cublasHandle_t>(fh);
    return CUBLAS_STATUS_SUCCESS;
}

inline cublasStatus_t cublasDestroy(cublasHandle_t handle) {
    if (!handle) return CUBLAS_STATUS_SUCCESS;
    auto& api = wizza::prefill::dyncublas::Api::instance();
    if (api.loaded) return api.fn_destroy(handle);
    delete reinterpret_cast<wizza::prefill::dyncublas::FakeHandle*>(handle);
    return CUBLAS_STATUS_SUCCESS;
}

inline cublasStatus_t cublasSetStream(cublasHandle_t handle, cudaStream_t streamId) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto& api = wizza::prefill::dyncublas::Api::instance();
    if (api.loaded) return api.fn_set_stream(handle, streamId);
    reinterpret_cast<wizza::prefill::dyncublas::FakeHandle*>(handle)->stream = streamId;
    return CUBLAS_STATUS_SUCCESS;
}

inline cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t mode) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto& api = wizza::prefill::dyncublas::Api::instance();
    if (api.loaded && api.fn_set_math_mode) return api.fn_set_math_mode(handle, mode);
    return CUBLAS_STATUS_SUCCESS;
}

inline cublasStatus_t cublasSetWorkspace(cublasHandle_t handle, void* workspace, size_t workspaceSizeInBytes) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto& api = wizza::prefill::dyncublas::Api::instance();
    if (api.loaded && api.fn_set_workspace) return api.fn_set_workspace(handle, workspace, workspaceSizeInBytes);
    return CUBLAS_STATUS_SUCCESS;
}

inline cublasStatus_t cublasSgemm(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                                  int m, int n, int k, const float* alpha,
                                  const float* A, int lda, const float* B, int ldb,
                                  const float* beta, float* C, int ldc) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto& api = wizza::prefill::dyncublas::Api::instance();
    if (api.loaded) return api.fn_sgemm(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    auto* fh = reinterpret_cast<wizza::prefill::dyncublas::FakeHandle*>(handle);
    return wizza::prefill::dyncublas::fallback_gemm(
        fh->stream, transa, transb, m, n, k, alpha ? *alpha : 1.0f,
        A, CUDA_R_32F, lda, B, CUDA_R_32F, ldb, beta ? *beta : 0.0f, C, CUDA_R_32F, ldc);
}

inline cublasStatus_t cublasGemmEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                                   int m, int n, int k, const void* alpha,
                                   const void* A, cudaDataType Atype, int lda,
                                   const void* B, cudaDataType Btype, int ldb,
                                   const void* beta, void* C, cudaDataType Ctype, int ldc,
                                   cublasComputeType_t computeType, cublasGemmAlgo_t algo) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto& api = wizza::prefill::dyncublas::Api::instance();
    if (api.loaded) {
        return api.fn_gemm_ex(handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb,
                              beta, C, Ctype, ldc, computeType, algo);
    }
    auto* fh = reinterpret_cast<wizza::prefill::dyncublas::FakeHandle*>(handle);
    return wizza::prefill::dyncublas::fallback_gemm(
        fh->stream, transa, transb, m, n, k, alpha ? *static_cast<const float*>(alpha) : 1.0f,
        A, Atype, lda, B, Btype, ldb, beta ? *static_cast<const float*>(beta) : 0.0f, C, Ctype, ldc);
}
