// C++17 host check for the device iterator. Match the original hint addresses
// exactly, including partial lines, holes, sub-warp tails and grid-stride loops.
#include "wizza/kernels/l2_walk.hpp"
#include <algorithm>
#include <cstdio>
#include <vector>

int main() {
    using namespace wizza::kernels;
    using Ptr = unsigned long long;
    int cases = 0;
    for (unsigned n : {0,1,2,9,32}) {
        for (unsigned size : {16,112,128,144,4080,4096,4112,16368,16384,16400,49152,1048592}) {
            L2PrefetchSet s{};
            std::vector<Ptr> expected;
            unsigned total = 0;
            for (unsigned i = 0; i < n; ++i) {
                const Ptr base = 0x100000000ull + 0x400000ull * i;
                const unsigned len = size + 16u * (i % 7);
                s.add(reinterpret_cast<const void*>(base), len);
                s.first_chunk[i] = total;
                total += (len + 16383) / 16384;
                for (unsigned j = 0; j < len; j += 128) expected.push_back(base + j);
            }
            for (unsigned groups : {1,4,32,64,256}) {
                std::vector<Ptr> actual;
                for (unsigned warp = 0; warp < groups; ++warp)
                    for (unsigned lane = 0; lane < 32; ++lane)
                        detail::walk_l2_lines(s, total, warp, groups, lane,
                                              [&](Ptr p) {actual.push_back(p);});
                std::sort(actual.begin(), actual.end());
                if (actual != expected) return 1;
                ++cases;
            }
        }
    }
    std::printf("PASS %d L2 range layouts and grids\n", cases);
}
