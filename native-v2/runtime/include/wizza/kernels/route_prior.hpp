#pragma once
#include <cstdint>
namespace wizza::kernels {
// Re-rank only after protected_ranks. Compute normalized weights from
// unbiased logits. Invalid windows leave the native router output intact.
// Launch arguments are [tokens, experts] -> [tokens, top] on queue.
void route_prior_top10(const float* scores,const int32_t* residency,float bonus,
                       int32_t* ids,float* weights,int tokens,void* queue,
                       int experts=512,int top=10,int protected_ranks=0);
}
