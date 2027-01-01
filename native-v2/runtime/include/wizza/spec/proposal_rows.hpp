#pragma once
#include <array>
#include <cstdint>
#include <cstring>
#include <cmath>

namespace wizza::spec {
// Decode the compact top-k row once. Zero slots are legal for overlap
// measurement but invalid for a logarithmic loss.
struct ProposalRow {
    std::array<double,64> prob;
    int size;
    double mass;
    bool read(const int32_t* base,int k,double tolerance,bool positive) {
        size=0;
        mass=0;
        if (!base || k<1 || k>64) return false;
        while (size<k && base[size]>=0) {
            float p;
            std::memcpy(&p,base+k+size,sizeof p);
            if (!(p>=0 && p<=1) || (positive && p==0)) return false;
            prob[size++]=p;
            mass+=p;
        }
        return size>0 && std::abs(mass-1)<=tolerance;
    }
};
}
