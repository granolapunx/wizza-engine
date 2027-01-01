// C++17, no CUDA runtime. Compare optimized backward walk with all matching
// suffixes enumerated independently, including repeated, overlapping tokens.
#include "wizza/spec/df2_local_hint.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <random>
#include <vector>

using Ids = std::vector<int32_t>;
using Three = std::array<int32_t,3>;
static Three reference(const Ids& h, int32_t anchor) {
    Three none{-1,-1,-1};
    const int n = int(h.size());
    if (anchor < 0 || anchor >= 16) return none;
    for (int width = 8; width >= 3; --width) {
        if (width + 1 > n) continue;
        bool found = false;
        Three seq = none;
        int length = 3;
        for (int start = std::max(0, n-256); start+width < n; ++start) {
            if (h[start+width-1] != anchor ||
                !std::equal(h.begin()+start,h.begin()+start+width-1,h.end()-width+1)) continue;
            length = std::min(length, n-start-width);
            for (int j=0; j<length; ++j) {
                auto t = h[start+width+j];
                if (t<0 || t>=16 || (found && seq[j]!=t)) { length=j; break; }
                seq[j] = t;
            }
            found=true;
        }
        if (found) {
            std::fill(seq.begin()+length,seq.end(),-1);
            return seq;
        }
    }
    return none;
}

int main() {
    int count = 0;
    auto check = [&](const Ids& h, int32_t a) {
        ++count;
        Three y{99,99,99};
        int used = wizza::spec::local_hint(h.data(), int64_t(h.size()), a, 16, y.data());
        const Three truth = reference(h,a);
        if (y != truth || used != 3-int(std::count(truth.begin(),truth.end(),-1))) {
            std::fprintf(stderr,"local hint mismatch at case %d\n",count);
            return false;
        }
        return true;
    };
    if (!check({},1) || !check({1,2,3,4,5,6,1,2},3) ||
        !check({1,2,3,4,5,6,1,2,3,4,7,6,1,2},3) ||
        !check({1,2,3,4,5,6,1,2,3,8,7,6,1,2},3) ||
        !check({1,2,3,-1,1,2},3) || !check({1,2,3,16,1,2},3) ||
        !check(Ids(1024,1),1)) return 1;
    Ids far{1,2,3,4};
    far.resize(290, 0); far.push_back(1); far.push_back(2);
    if (!check(far,3)) return 1;
    std::mt19937 rng(7397);
    for (int it=0;it<20000;++it) {
        Ids h(rng()%300);
        const int mod=1+rng()%8;
        for (auto& t : h) t=rng()%mod;
        if (!check(h,rng()%mod)) return 1;
    }
    std::printf("PASS %d DFlash2 local hint checks\n",count);
}
