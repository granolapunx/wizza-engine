#pragma once
#include <algorithm>
#include <cstdint>

namespace wizza::spec {
// Keep the common prefix of continuations at the best suffix depth.
// Only the last 256 committed tokens of this request participate.
inline int local_hint(const int32_t* ids,int64_t length,int32_t anchor,int64_t vocab,int32_t* result) {
    if (!result) return 0;
    std::fill_n(result,3,-1);
    if (!ids || length<4 || anchor<0 || anchor>=vocab) return 0;
    const int n=int(std::min<int64_t>(256,length));
    const auto* history=ids+(length-n);
    int depth=2, agreed=0;
    for (int at=n-2;at>=2;--at) {
        if (history[at]!=anchor) continue;
        int match=1;
        while (match<=at && match<8 && history[at-match]==history[n-match]) ++match;
        if (match<3 || match<depth) continue;
        const int available=std::min(3,n-at-1);
        const int length_to_test=match>depth ? available : std::min(available,agreed);
        int common=0;
        while (common<length_to_test) {
            const int32_t id=history[at+1+common];
            if (id<0 || id>=vocab || (match==depth && id!=result[common])) break;
            result[common++]=id;
        }
        std::fill(result+common,result+3,-1);
        agreed=common;
        depth=match;
    }
    return agreed;
}
}
