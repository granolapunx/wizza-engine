#pragma once
#include "wizza/core/expert_cache.hpp"
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>
namespace wizza::core {
inline int watchdog_seconds(const char* text,int fallback,bool* invalid=nullptr,
                            int maximum=604800) noexcept {
    if (invalid) *invalid=false;
    if (!text || !*text) return fallback;
    const char* last=text+std::strlen(text);
    const char* start=text+std::strspn(text," \n\r\t");
    if (start!=last && *start=='+') ++start;
    int value=0;
    const auto token=std::from_chars(start,last,value);
    if (token.ec==std::errc{} && token.ptr==last && value>=0 && value<=maximum) return value;
    if (invalid) *invalid=true;
    return fallback;
}

// Clamp layer coordinates before multiplying, including the open range
// used to trim all layers. Only append valid slot IDs to the undo log.
inline int64_t evict_slots_past(std::vector<int32_t>& slots,int64_t live,
        int64_t first,int64_t limit,int64_t stride,std::vector<std::pair<int32_t,int32_t>>& undo) {
    if (stride<=0 || limit<=first || live<0) return 0;
    const auto boundary=[&](int64_t layer)->size_t {
        if (layer<=0) return 0;
        if (uint64_t(layer)>slots.size()/uint64_t(stride)) return slots.size();
        return size_t(layer)*size_t(stride);
    };
    const size_t stop=boundary(limit), old=undo.size();
    for (size_t i=boundary(first);i<stop;++i) {
        auto& slot=slots[i];
        if (slot<live) continue;
        undo.emplace_back(int32_t(i),slot);
        slot=kNotResident;
    }
    return int64_t(undo.size()-old);
}
inline int64_t evict_slots_past(std::vector<int32_t>& slots,int64_t live,
                              std::vector<std::pair<int32_t,int32_t>>& undo) {
    return evict_slots_past(slots,live,0,int64_t(slots.size()),1,undo);
}
}
