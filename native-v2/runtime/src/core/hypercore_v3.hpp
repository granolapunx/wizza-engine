#pragma once
#include <algorithm>
#include <array>
#include <cstdint>

namespace wizza::v3 {
// Form stable groups without clearing a 512-element lookup on every layer.
// An occupancy bit guards each read of the uninitialised tail table. Key 0
// represents a pruned route (-1), still included in the ordering contract.
template<int MaxRows>
struct Union {
    static_assert(MaxRows>0 && MaxRows<32767);
    static constexpr int capacity=512;
    int16_t next[MaxRows];
    bool build(const int32_t* ids,int n,int experts,int64_t* first) {
        if (!ids || !first || experts<1 || experts>capacity || n<1 || n>MaxRows) return false;
        uint64_t seen[capacity/64+1]{};
        int16_t tail[capacity+1];
        for (int i=0;i<n;++i) {
            const auto key=uint32_t(ids[i])+1u;
            if (key>unsigned(experts)) return false;
            auto& word=seen[key/64];
            const auto bit=uint64_t(1)<<(key%64);
            int head=i;
            if (word&bit) {
                const int prev=tail[key];
                head=int(first[prev]);
                next[prev]=int16_t(i);
            }
            first[i]=head;
            word|=bit;
            tail[key]=int16_t(i);
            next[i]=int16_t(n);
        }
        return true;
    }
};

// One tag per routing ID avoids collisions between e.g. experts 7 and 71.
// This predicts a CPU cache read only. The router still owns every decision.
class Transition {
    struct Candidate { int16_t id=-1; uint8_t score=0; };
    std::array<Candidate,512> table{};
    int key=-1, suggested=-1;
public:
    int64_t issued=0,hits=0;
    int propose(int from,const int32_t* resident,int experts,int* dst,int size,int cap) {
        suggested=key=-1;
        if (!resident || !dst || experts>512 || from<0 || from>=experts ||
            size<0 || size>2 || cap<1) return size;
        key=from;
        const auto prediction=table[key];
        const int id=prediction.id;
        if (id<0 || id>=experts || prediction.score<3 || resident[id]>=0) return size;
        const int room=std::min(2,cap);
        if (size>=room || std::find(dst,dst+size,id)!=dst+size) return size;
        ++issued;
        dst[size]=suggested=id;
        return size+1;
    }
    void observe(const int32_t* ids,int n,const int32_t* resident,int experts) {
        const int index=key;
        key=-1;
        if (index<0 || !ids || !resident || n<0 || experts<1 || experts>512) return;
        auto& entry=table[index];
        int first=-1;
        for (int i=0;i<n;++i) {
            const int e=ids[i];
            if (e<0 || e>=experts || resident[e]>=0) continue;
            if (e==entry.id) {
                hits+=suggested==e;
                if (entry.score<7) ++entry.score;
                return;
            }
            if (first<0) first=e;
        }
        if (entry.score>1) --entry.score;
        else entry={int16_t(first),uint8_t(first>=0)};
    }
};
}
