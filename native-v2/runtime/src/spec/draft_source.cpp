#include "wizza/spec/draft_source.hpp"
#include <algorithm>
#include <array>

namespace wizza::spec {
DraftRegistry& extra_draft_sources() {
    static DraftRegistry registry;
    return registry;
}
int PromptLookupSource::propose(const int32_t* tail,int length,int staged,int cap,int32_t* out,int* score) {
    if (!score) return 0;
    *score=0;
    if (length<0 || (length && !tail)) return 0;
    const int n=std::clamp(staged,0,length);
    const auto k=history_.propose_after(n ? tail+length-n : nullptr,n,cap,out);
    if (k) *score=history_.last_match();
    return k;
}

int propose_from_sources(DraftSource& primary,const int32_t* tail,int length,int staged,
                         int cap,int minimum,int32_t* output,int* score,int* origin) {
    if (!score || !origin) return 0;
    *score=0;
    *origin=-1;
    if (!output || cap<1 || length<0 || (length && !tail)) return 0;
    std::array<int32_t,32> local;
    std::vector<int32_t> overflow;
    if (cap>int(local.size())) overflow.resize(cap);
    auto* trial=overflow.empty() ? local.data() : overflow.data();
    int count=0;
    auto visit=[&](DraftSource& provider,int id) {
        int strength=0;
        const int written=provider.propose(tail,length,staged,cap,trial,&strength);
        if (written<1 || strength<minimum || strength<=*score) return;
        count=std::min(cap,written);
        std::copy_n(trial,count,output);
        *score=strength;
        *origin=id;
    };
    visit(primary,0);
    int id=0;
    for (auto& p : extra_draft_sources()) if (p) visit(*p,++id);
    return count;
}
}
