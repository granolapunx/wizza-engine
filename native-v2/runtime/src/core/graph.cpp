#include "wizza/core/graph.hpp"

namespace wizza::core {
GraphCapture::~GraphCapture() noexcept {
    if (open_) {
        cudaGraph_t partial = nullptr;
        (void)cudaStreamEndCapture(stream_, &partial);
        if (partial) cudaGraphDestroy(partial);
    }
    if (graph_) cudaGraphDestroy(graph_);
}

bool GraphCapture::reject(const char* action, cudaError_t status, std::string& error) const {
    error = std::string(phase_) + " " + action + ": " + cudaGetErrorString(status);
    return false;
}

bool GraphCapture::begin(std::string& error) {
    if (open_ || graph_ || !stream_) return reject("begin",cudaErrorInvalidValue,error);
    const auto rc = cudaStreamBeginCapture(stream_,cudaStreamCaptureModeThreadLocal);
    if (rc != cudaSuccess) return reject("begin",rc,error);
    open_ = true;
    return true;
}

bool GraphCapture::finish(std::string& error) {
    if (!open_) return reject("finish",cudaErrorInvalidValue,error);
    const auto rc = cudaStreamEndCapture(stream_,&graph_);
    open_ = false;
    if (rc != cudaSuccess) return reject("finish",rc,error);
    if (!graph_) return reject("missing graph",cudaErrorInvalidValue,error);
    return true;
}

bool GraphCapture::instantiate(cudaGraphExec_t& out, std::string& error) const {
    if (!graph_ || out) return reject("instantiate",cudaErrorInvalidValue,error);
    cudaGraphExec_t ready = nullptr;
    const auto rc = cudaGraphInstantiate(&ready,graph_,0);
    if (rc != cudaSuccess) return reject("instantiate",rc,error);
    out = ready;
    return true;
}
}
