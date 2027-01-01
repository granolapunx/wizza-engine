#pragma once
#include <cuda_runtime.h>
#include <string>

namespace wizza::core {
// One short-lived owner per CUDA capture. The stream and executable stay
// with the caller. Scope exit also unwinds captures abandoned by exceptions.
class GraphCapture final {
public:
    GraphCapture(cudaStream_t stream, const char* phase) noexcept : stream_(stream), phase_(phase) {}
    ~GraphCapture() noexcept;
    GraphCapture(const GraphCapture&) = delete;
    GraphCapture& operator=(const GraphCapture&) = delete;

    [[nodiscard]] bool begin(std::string& error);
    [[nodiscard]] bool finish(std::string& error);
    [[nodiscard]] bool instantiate(cudaGraphExec_t& out, std::string& error) const;
    cudaGraph_t graph() const noexcept { return graph_; }
private:
    bool reject(const char* action, cudaError_t status, std::string& error) const;
    cudaStream_t stream_;
    const char* phase_;
    cudaGraph_t graph_ = nullptr;
    bool open_ = false;
};
}
