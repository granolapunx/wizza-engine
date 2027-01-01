#pragma once
#include <cstdint>
#include <limits>
#include <algorithm>

namespace wizza::core {
// Validate a handoff before staging the position arrays. A sequence may
// occupy one run of adjacent rows. Slots below 64 share a register bitset.
inline const char* batch_rows_error(const int* slots,int rows,const int64_t* positions,int sequences,
                                    int capacity,int base,bool handoff,int extent) noexcept {
    if (!slots || !positions || rows<1 || rows>capacity || base<0 ||
        (handoff && (extent<rows || base>extent-rows)))
        return "verify: invalid batch storage or handoff range";
    uint64_t seen=0;
    for (int i=0;i<rows;++i) {
        const int s=slots[i];
        if (s<0 || s>=sequences) return "verify: invalid sequence index";
        if (i && slots[i-1]==s) {
            if (positions[i-1]==(std::numeric_limits<int64_t>::max)() || positions[i]!=positions[i-1]+1)
                return "verify: positions in one sequence must be consecutive";
            continue;
        }
        if (s<64) {
            const uint64_t flag=uint64_t(1)<<s;
            if (!(seen&flag)) { seen|=flag; continue; }
        } else if (std::find(slots,slots+i,s)==slots+i) continue;
        return "verify: a sequence cannot occupy disjoint row ranges";
    }
    return nullptr;
}

// Evict the widest unused capture first. Active and pending windows may
// reference different CUDA executables.
constexpr int pick_window_victim(const bool* live,int max_width,int running,int pending) noexcept {
    if (!live) return 0;
    while (max_width>0 && (!live[max_width] || running==max_width || pending==max_width)) --max_width;
    return std::max(0,max_width);
}
}
