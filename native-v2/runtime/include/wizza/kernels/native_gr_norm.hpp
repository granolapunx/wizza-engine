#pragma once
namespace wizza::kernels {
// One scale per contiguous row. Gamma is shared by tokens. Retain the
// reduction ordering of llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d.
void native_gr_rms_norm_weighted_multi(const float* rows,const float* gamma,float* result,
                                      int columns,int groups,int tokens,float eps,void* queue);
void native_gr_rms_norm_weighted(const float* rows,const float* gamma,float* result,
                                int columns,int groups,float eps,void* queue);
}
