// Standalone CUDA regression check. Link with wizza_kernels and cudart.
// Run on one idle GPU. Fails on any wrong result, guard write or bad launch.
#include <cuda_runtime.h>
#include "wizza/kernels/dflash2.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
using namespace wizza::kernels;

static void ck(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(2); }
}
template<typename T> struct Buf {
    T* p = nullptr;
    size_t n;
    explicit Buf(size_t size) : n(size) { ck(cudaMalloc((void**)&p, n*sizeof(T))); clear(); }
    ~Buf(){ cudaFree(p); }
    Buf(const Buf&) = delete;
    void clear() { ck(cudaMemset(p, 0, n*sizeof(T))); }
    void put(const std::vector<T>& v) {
        if (v.size() != n) throw std::logic_error("bad copy size");
        ck(cudaMemcpy(p, v.data(), n*sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> v(n);
        ck(cudaMemcpy(v.data(), p, n*sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};
static uint16_t bf(float value) {
    uint32_t b;
    std::memcpy(&b, &value, sizeof(b));
    return uint16_t((b + 0x7fffu + ((b >> 16) & 1)) >> 16);
}
static void verify(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); std::exit(1); }
}

static int gemm(int K, int cols, int count, cudaStream_t stream) {
    constexpr int m[3] = {16, 48, 32};
    const int rows = m[0] + (count >= 2 ? m[1] : 0) + (count == 3 ? m[2] : 0);
    // Small integer multiples of powers of two make all partial sums exact in FP32.
    uint32_t state = 42;
    auto sample = [&]() { state = state*1664525u + 1013904223u; return int((state >> 16) % 39) - 19; };
    std::vector<float> x(K*cols);
    std::vector<uint16_t> w(rows*K);
    std::vector<int8_t> wi(w.size()), xi(x.size());
    for (size_t i = 0; i < w.size(); ++i) { wi[i] = int8_t(sample()); w[i] = bf(wi[i] / 64.0f); }
    for (size_t i = 0; i < x.size(); ++i) { xi[i] = int8_t(sample()); x[i] = xi[i] / 32.0f; }
    Buf<uint16_t> dw(w.size()), dx(x.size());
    Buf<float> src(x.size()), y(cols*rows + 2*count);
    dw.put(w);
    src.put(x);
    // A nonblocking graph stream does not wait for pageable H2D copies on stream 0.
    ck(cudaStreamSynchronize(nullptr));
    Df2Mat mats[3] = {};
    int start = 0;
    for (int i = 0; i < count; ++i) {
        mats[i] = Df2Mat{dw.p+start*K, y.p+start*cols+2*i+1, m[i], false, true};
        start += m[i];
    }
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    df2_quant_rows(src.p, K, cols, dx.p, nullptr, stream);
    df2_gemm(mats, count, dx.p, nullptr, K, cols, stream);
    ck(cudaStreamEndCapture(stream, &graph));
    ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    ck(cudaGraphLaunch(exec, stream));
    ck(cudaStreamSynchronize(stream));
    ck(cudaGraphExecDestroy(exec)); ck(cudaGraphDestroy(graph));
    auto out = y.get();
    start = 0;
    for (int i = 0; i < count; ++i) {
        const int at = start*cols+2*i+1;
        verify(out[at-1] == 0 && out[at+m[i]*cols] == 0, "guard cells");
        for (int c = 0; c < cols; ++c) for (int r = 0; r < m[i]; ++r) {
            int dot = 0;
            for (int k = 0; k < K; ++k) dot += wi[(start+r)*K+k] * xi[c*K+k];
            if (out[at+c*m[i]+r] != dot / 2048.0f) {
                std::fprintf(stderr, "K=%d cols=%d mat=%d row=%d col=%d got %g expected %g\n",
                    K, cols, i, r, c, out[at+c*m[i]+r], dot / 2048.0f);
                std::exit(1);
            }
        }
        start += m[i];
    }
    if (count == 3) {
        bool bad = false;
        try { df2_gemm(mats, count, dx.p, src.p, K, cols, stream); }
        catch (const std::invalid_argument&) { bad = true; }
        verify(bad, "BF16 matrix with quantized activations accepted");
        mats[1].bf16 = false;
        bad = false;
        try { df2_gemm(mats, count, dx.p, nullptr, K, cols, stream); }
        catch (const std::invalid_argument&) { bad = true; }
        verify(bad, "mixed BF16 and Q8 matrices accepted");
    }
    return rows * cols;
}

static void producers() {
    constexpr int B = 8, K = 2048, G = 16, S = 2*K/G;
    Buf<float> x(B*K), h(B*K), gamma(K), base(2*K), dyn(B*S);
    Buf<uint16_t> out(B*K);
    std::vector<float> input(B*K);
    for (int i = 0; i < B*K; ++i) input[i] = (i%401 - 211) * 0.031278f;
    input[0]=1.00390625f; input[1]=1.01171875f;
    x.put(input);
    df2_quant_rows(x.p, K, B, out.p, nullptr, nullptr);
    auto rounded = out.get();
    for (int i = 0; i < B*K; ++i) verify(rounded[i] == bf(input[i]), "round-to-nearest-even");
    auto all = [&](float value, const char* what) {
        for (auto b : out.get()) verify(b == bf(value), what);
        out.clear();
    };
    x.put(std::vector<float>(B*K, 1.0f));
    gamma.put(std::vector<float>(K, 0.5f));
    std::vector<float> kernel(2*K, 0.0f);
    std::fill_n(kernel.begin(), K, 1.0f);
    base.put(kernel);
    df2_rms_quant(x.p, gamma.p, nullptr, B, K, 1e-6f, out.p, nullptr, nullptr);
    all(0.5f, "RMS");
    df2_conv_quant(x.p, dyn.p, S, base.p, B, K, G, out.p, nullptr, nullptr);
    all(1.0f, "conv");
    df2_conv_rms_quant(x.p, dyn.p, S, base.p, h.p, gamma.p, nullptr, B, K, G, 1e-6f,
                       out.p, nullptr, nullptr);
    all(0.5f, "conv RMS");
    df2_swiglu_quant(x.p, h.p, B, K, out.p, nullptr, nullptr);
    all(1.0f/(1.0f+std::exp(-1.0f)), "SwiGLU");
    Buf<int32_t> anchor(1);
    Buf<float> q(B*K), key(B*2*128), part(kDf2MaxChunks*B*16*130);
    df2_attention(q.p, key.p, x.p, key.p, x.p, anchor.p, B, 2048, part.p, out.p, nullptr,
                  nullptr, nullptr, nullptr, 16, 2);
    all(1.0f, "attention merge");
}

int main() {
    producers();
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    int total = 0;
    for (int cols : {1, 2, 7, 8, 9, 31, 32, 33, 65, 257}) total += gemm(512, cols, 3, stream);
    total += gemm(2048, 7, 1, stream);
    total += gemm(2048, 8, 3, stream);
    total += gemm(6144, 8, 2, stream);
    total += gemm(10240, 33, 1, stream);
    ck(cudaStreamDestroy(stream));
    std::printf("PASS BF16 6 activation producers, 14 CUDA graphs, %d exact outputs, guard and type checks\n", total);
}
