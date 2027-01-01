#pragma once
#include <array>

namespace wizza::spec {
// A proposed suffix may be cut short by the remaining token budget.
// Charge only the depths the verifier was actually asked to evaluate.
struct VerifiedTail {
    struct Bin {
        int trials=0, passed=0;
        bool useful(float p) const {
            return p>=.90f || trials<16 || passed*5>=trials;
        }
        void add(bool success) {
            if (trials>=64) { trials>>=1; passed>>=1; }
            trials++;
            passed+=success;
        }
    };
    std::array<Bin,8> bin{};
    int previous=0, offered=0, judged=0, committed=0;
    int limit=0;

    int propose(int width,int cap,const float* top) {
        previous=limit=0;
        if (!top || width<2 || cap<=width || cap>8) return width;
        double survival=1;
        int last=width;
        for (int depth=1;depth<cap && depth<width+2;++depth) {
            const float p=top[depth-1];
            if (!(p>=0 && p<=1)) break;
            survival*=p;
            if (depth<width) continue;
            if (p<.42f || survival<.105 || !bin[depth].useful(p)) break;
            last=depth+1;
        }
        if (last>width) {
            previous=width;
            limit=last;
            offered+=last-width;
        }
        return last;
    }
    void finish(int width,int accepted) {
        const int first=previous;
        previous=0;
        if (!first || width>limit || accepted<0 || accepted>=width) return;
        for (int depth=first;depth<width;++depth) {
            const bool pass=accepted>=depth;
            bin[depth].add(pass);
            ++judged;
            committed+=pass;
        }
    }
};
}
