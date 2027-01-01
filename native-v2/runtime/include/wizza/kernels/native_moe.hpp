#pragma once
#include <cstdint>

namespace wizza::kernels {
// All tensors are row major. The plan and counts live on the GPU.
// split reads either the mapped CPU row or the GPU row. overlay adds both.
// resident mirrors a zero-initialized staging buffer for every GPU hit.
enum class ExpertSource { dense, resident, overlay, split };
struct ExpertReduction {
    const float* parts;
    const float* weights;
    const float* shared;
    float* output;
    int64_t width, k;
    int tokens;
    const float* gate = nullptr;
    const float* hits = nullptr;
    const int32_t* dst = nullptr;
    const int32_t* count = nullptr;
    // Optional packed hit map from the same stream and the same plan.
    const unsigned* row_bits = nullptr;
};
// Materialize only CPU misses. Caller must consume with ExpertSource::split.
// The flag and source are mapped host allocations and must outlive the stream.
void stage_cpu_misses(float* dest, const float* src, int rows, int width,
                      const unsigned* row_bits, const uint32_t* flag, uint32_t ticket, void* stream);
void reduce_experts(ExpertSource, const ExpertReduction&, void* stream);
void native_moe_combine_set_enabled(bool on);
bool native_moe_combine_enabled();
bool native_moe_combine_hits_supported(const float*,const float*,const float*,int64_t,int64_t,int);
void native_moe_combine(const float*,const float*,const float*,float*,int64_t,int64_t,void*);
void native_moe_combine_multi(const float* p, const float* w, const float* sh, float* y, int64_t n, int64_t k, int t, void* s);
void native_moe_combine_multi_hits(const float* p, const float* w, const float* sh, float* y, int64_t n, int64_t k, int t, void* s);
void native_moe_combine_multi_hits_gated(const float* p, const float* w, const float* sh, const float* gate, float* y, int64_t n, int64_t k, int t, void* s);
void native_moe_combine_multi_hits_added(const float* p, const float* hits, const int32_t* dst, const int32_t* count,
        const float* w, const float* sh, float* y, int64_t n, int64_t k, int t, void* s);
void native_moe_combine_multi_hits_added_gated(const float* p, const float* hits, const int32_t* dst, const int32_t* count,
        const float* w, const float* sh, const float* gate, float* y, int64_t n, int64_t k, int t, void* s);
void native_moe_combine_mapped(const float* p, const float* hits, const int32_t* dst, const int32_t* count,
        const float* w, const float* sh, const float* gate, float* y, int64_t n, int64_t k, int t, void* s);
} // namespace wizza::kernels
