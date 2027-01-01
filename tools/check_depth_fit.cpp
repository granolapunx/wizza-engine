#include "../native-v2/engine/include/wizza/spec/depth_fit.hpp"
#include <cassert>
#include <cstdio>
#include <limits>

int main() {
    using wizza::spec::DepthFit;
    DepthFit fit;
    int32_t q[7*4]{}, y[7]{1,2,3,1,1,1,1};
    float weights[]={.75f,.25f};
    for (int i=0;i<7;++i) {
        q[i*4]=1; q[i*4+1]=2;
        std::memcpy(q+i*4+2, weights, sizeof(weights));
    }
    for (int i=0;i<47;++i) fit.observe(q,4,2,y,3);
    assert(!fit.updates);
    fit.observe(q,4,2,y,3);
    assert(fit.updates==3 && fit.scale[0]<1 && fit.scale[1]>1 && fit.scale[2]>1);
    for (int i=0;i<4800;++i) fit.observe(q,4,2,y,3);
    assert(fit.scale[0]>=.82f && fit.scale[1]<=1.18f && fit.scale[2]<=1.18f);
    for (int i=3;i<7;++i) assert(fit.scale[i]==1 && fit.count[i]==0);
    DepthFit clean;
    clean.observe(nullptr,4,2,y,2);
    clean.observe(q,3,2,y,1);
    clean.observe(q,4,2,y,8);
    float bad=std::numeric_limits<float>::quiet_NaN();
    std::memcpy(q+2,&bad,4);
    clean.observe(q,4,2,y,1);
    q[1]=-1;
    float one=1;
    std::memcpy(q+2,&one,4);
    clean.observe(q,4,2,y,1);
    assert(clean.scale[0]==1 && !clean.count[0] && !clean.updates);
    std::puts("DepthFit direction, bounds, censoring, invalid inputs and reset passed");
}
