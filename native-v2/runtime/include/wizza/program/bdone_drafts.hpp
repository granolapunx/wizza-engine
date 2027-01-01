#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <string>

namespace wizza::program {
inline std::string bdone_drafts_text(int64_t tested,int64_t accepted) {
    if (tested<1) return {};
    char line[64]=" drafts=";
    auto* end=line+sizeof line;
    auto* sep=std::to_chars(line+8,end,tested).ptr;
    *sep++=':';
    auto* last=std::to_chars(sep,end,std::clamp<int64_t>(accepted,0,tested)).ptr;
    return std::string(line,last);
}
}
