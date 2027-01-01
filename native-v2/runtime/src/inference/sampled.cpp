#define WZ_BUILD
#include "../../include/wizza/execution.h"
#include "../spec/rejection_sampler.hpp"

// These operations have no model state. The target/commit lifecycle stays
// with wz_verify and wz_commit, including rollback and EOS truncation.
WZ_API int wz_propose_v2(uint64_t seed,uint64_t anchor,int rows,int cols,double temp,
                          const int* ids,const float* scores,int* tokens,double* q) {
    if(rows<1 || rows>7 || cols<1 || cols>16 || !ids || !scores || !tokens || !q) return WZ_INVALID;
    for(int i=0;i<rows;i++) {
        int off=i*cols;
        if(!wz::spec::draft(ids+off,scores+off,cols,temp,wz::spec::Philox(seed,anchor,i,0).u(),
                            q+off,tokens[i])) return WZ_INVALID;
    }
    return rows;
}

WZ_API int wz_reject_v2(uint64_t seed,uint64_t anchor,int n,int k,const int* candidates,
                        const int* ids,const float* probabilities,int cols,
                        const int* qids,const double* q,int* next) {
    if(n<1 || n>7 || k<1 || k>64 || !ids || !probabilities || !next || !candidates ||
       cols<0 || cols>16 || (cols && (!qids || !q))) return WZ_INVALID;
    using wz::spec::Philox;
    for(int i=0;i<=n;i++) {
        bool bonus=i==n;
        if(!bonus && candidates[i]<0) return WZ_INVALID;
        int rc=wz::spec::decide(ids+i*k,probabilities+i*k,k,bonus?-1:candidates[i],
            cols&&!bonus?qids+i*cols:nullptr,cols&&!bonus?q+i*cols:nullptr,bonus?0:cols,
            Philox(seed,anchor,i,1).u(),Philox(seed,anchor,i,bonus?3:2).u(),*next);
        if(rc<0) return WZ_RESULT;
        if(!rc) return i;
    }
    return WZ_RESULT;
}
