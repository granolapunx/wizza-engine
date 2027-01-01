#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace wizza::core_v3 {
// Each QSA index group represents compress tokens. Keep the leading
// rows and a full score tile clear, even for a partial final group.
struct IndexLoan {
    size_t offset;
    int safe;
};

inline std::vector<IndexLoan> index_tail(size_t layers,int context,int compress,
                                          size_t row_bytes,size_t slot,size_t limit) {
    std::vector<IndexLoan> result;
    if(!limit || !layers || context<=0 || compress<=0 || !row_bytes ||
       !slot || slot%256 || row_bytes%256) return result;
    const size_t groups=size_t(context)/compress;
    if(groups<=256 || row_bytes>SIZE_MAX/groups || layers>SIZE_MAX/(groups*row_bytes))
        return result;
    const size_t block=groups*row_bytes;
    const size_t rows=slot/row_bytes+size_t(slot%row_bytes!=0);
    // Iterate by depth, not by layer, to maximize the first reclaim point.
    for(size_t first=groups;first>=rows;){
        first-=rows;
        if(first<=256 || (first-256)*compress<2048) break;
        int safe=int((first-256)*compress);
        for(size_t l=0;l<layers;l++){
            result.push_back({l*block+first*row_bytes,safe});
            if(result.size()==limit) return result;
        }
    }
    return result;
}

// Preserve the old size class of each logical slot. A new loan can expire
// before an old KV slot of the same capacity. Exchange their addresses in
// descending lifetime order, then clamp any out-of-order lifetimes across
// size classes. reserve_rows() can still reclaim one contiguous suffix.
inline void order_index_loans(size_t fixed,size_t capacity,
                              std::vector<uint8_t*>& slots,const std::vector<size_t>& caps,
                              std::vector<int>& safe) {
    struct Entry {int end; uint8_t* ptr;};
    std::vector<Entry> bank;
    for(size_t i=fixed;i<slots.size();++i)
        if(caps[i]==capacity) bank.push_back({safe[i],slots[i]});
    std::stable_sort(bank.begin(),bank.end(),
                     [](Entry a,Entry b){return a.end>b.end;});
    size_t next=0;
    for(size_t i=fixed;i<slots.size();++i) {
        if(caps[i]==capacity) {
            slots[i]=bank[next].ptr;
            safe[i]=bank[next++].end;
        }
        if(i>fixed) safe[i]=std::min(safe[i-1],safe[i]);
    }
}
} // namespace wizza::core_v3
