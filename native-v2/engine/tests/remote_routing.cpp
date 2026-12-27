// Exercise the real helper reduction and mapped copy on one CUDA device.
// No GGUF, second GPU, or peer link is needed to check row ownership.
#include "wizza/core/geometry.hpp"
#include "wizza/core/remote_experts.hpp"
#include "wizza/core/remote_expert_opt.hpp"
#include "wizza/kernels/window_limits.hpp"
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace wizza::core {
namespace {
void checked(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
}
struct RemoteRoutingTest {
    static void run() {
        constexpr int k = kCompiledGeometry.n_expert_used;
        constexpr int h = kCompiledGeometry.n_embd;
        constexpr int width = kernels::kWindowMaxT;
        constexpr int rows = width * k;
        constexpr size_t bytes = rows * h * sizeof(float);
        require(RemoteExpertOpt::metadata_bytes() == rows * (sizeof(int32_t) + sizeof(float)),
                "metadata stride differs from compiled top-k");
        RemoteExperts helper;
        RemoteExpertOpt opt;
        checked(cudaGetDevice(&helper.device_));
        checked(cudaStreamCreate(&helper.stream_));
        checked(cudaMalloc(&helper.d_out_, bytes));
        checked(cudaMallocHost(&helper.h_out_, bytes));
        helper.owned_.resize(rows);
        opt.attach(helper);
        std::string err;
        if (!opt.init(err)) throw std::runtime_error(err);
        void* metadata = nullptr;
        checked(cudaMallocManaged(&metadata, RemoteExpertOpt::metadata_bytes()));
        int32_t* hits = nullptr;
        checked(cudaMallocManaged(&hits, 2 * sizeof(int32_t)));
        float *src = nullptr, *dst = nullptr;
        checked(cudaMallocManaged(&src, bytes));
        checked(cudaMallocManaged(&dst, bytes + 2 * h * sizeof(float)));
        std::vector<float> weights(rows), parts(rows * h);
        int cases = 0;
        for (int count = 1; count <= width; ++count) {
            const int start = width - count;
            const int n = count * k;
            for (int pattern = 0; pattern < 3; ++pattern) {
                ++cases;
                helper.original_row_.clear();
                std::fill(helper.owned_.begin(), helper.owned_.end(), 0);
                std::fill(dst, dst + (rows + 2) * h, -123.f);
                // Reversed order makes the compact helper index differ from the target row.
                for (int i = n - 1; i >= 0; --i) {
                    weights[i] = float(i % k + 1) / 16.f;
                    std::fill_n(src + i * h, h, float(i + 1));
                    if (pattern == 0 || (pattern == 1 && i % 3 != 1)) {
                        helper.owned_[i] = 1;
                        int compact = int(helper.original_row_.size());
                        helper.original_row_.push_back(i);
                        for (int j = 0; j < h; ++j)
                            parts[compact * h + j] = float(1 + i + (j % 4));
                    }
                }
                checked(cudaMemcpy(helper.d_out_, parts.data(), bytes, cudaMemcpyHostToDevice));
                opt.begin(weights.data(), start, count);
                opt.prepare(helper, metadata);
                if (!opt.reduce(helper, metadata, err)) throw std::runtime_error(err);
                checked(cudaStreamSynchronize(helper.stream_));
                opt.accumulate(helper);
                hits[0] = 1;
                hits[1] = n / 2;
                opt.copy_rows(dst + h, src, start, count, hits + 1, hits, nullptr);
                checked(cudaDeviceSynchronize());
                for (int j = 0; j < h; ++j) {
                    require(dst[j] == -123.f && dst[(n + 1) * h + j] == -123.f,
                            "copy overwrote a guard row");
                    for (int t = 0; t < count; ++t) {
                        float sum = 0;
                        for (int a = 0; a < k; ++a) {
                            int i = t * k + a;
                            if (helper.owned_[i]) sum += float(1 + i + j % 4) * weights[i];
                            float expected = helper.owned_[i] || i == hits[1] ? 0.f : float(i + 1);
                            require(dst[(i + 1) * h + j] == expected, "wrong row mask or copy");
                        }
                        require(opt.h_sum_[(start + t) * h + j] == sum, "incorrect token reduction");
                    }
                }
                opt.end();
            }
        }
        checked(cudaFree(dst));
        checked(cudaFree(src));
        checked(cudaFree(hits));
        checked(cudaFree(metadata));
        std::printf("PASS remote routing k=%d window=%d cases=%d\n", k, width, cases);
    }
};
}
int main() {
    try {
        wizza::core::RemoteRoutingTest::run();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
