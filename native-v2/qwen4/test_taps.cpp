#include "qwen4_taps.hpp"
#include "qwen4_confidence.hpp"
#include <cassert>
using wizza::qwen4::DraftTaps;
int main() {
    wizza::qwen4::DraftConfidence chain;
    const float split[] = {5000.f, 5000.f};
    assert(chain.retain(split, 2, 5000.f, 0.20f));
    assert(chain.retain(split, 2, 5000.f, 0.20f));
    assert(!chain.retain(split, 2, 5000.f, 0.20f));
    assert(chain.retain(split, 2, 5000.f, 0.f));
    DraftTaps t;
    assert(t.configure(40,2048,{19,23,27,31,35},DraftTaps::Automatic));
    assert(t.kind == DraftTaps::BlockInput);
    for (int l=0; l<64; ++l)
        assert(t.slot[l] == ((l>=20 && l<=36 && l%4==0) ? (l-20)/4 : -1));
    assert(t.configure(48,2560,{5,15,25,35,45},DraftTaps::Automatic));
    assert(t.kind == DraftTaps::PostMean);
    for (int l=0; l<64; ++l)
        assert(t.slot[l] == ((l<=45 && l%10==5) ? l/10 : -1));
    assert(!t.configure(40,2048,{39},DraftTaps::Automatic));
    assert(!t.configure(48,2560,{5,5},DraftTaps::Automatic));
    assert(!t.configure(48,2560,{-1},DraftTaps::Automatic));
    assert(!t.configure(48,2560,{},DraftTaps::Automatic));
    assert(!t.configure(40,2560,{4},DraftTaps::Automatic));
    assert(t.configure(40,2048,{39,2},DraftTaps::PostMean));
    assert(t.slot[39] == 0 && t.slot[2] == 1);
}
