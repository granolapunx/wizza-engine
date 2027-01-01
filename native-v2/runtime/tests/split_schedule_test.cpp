#include "../src/runtime/split_schedule.hpp"
#include <cassert>
#include <cstdio>
int main() {
    wizza::core_v3::SplitSchedule s{};
    assert(s.setting(nullptr)==0 && s.setting("0")==0);
    assert(s.setting("auto")==-1 && s.setting("1")==1);
    assert(s.setting("-1")==0 && s.setting("1xx")==0);
    bool measure=true;
    assert(!s.pick(64,1,8,measure) && !measure);
    assert(!s.pick(1,5,8,measure) && !measure);
    assert(!s.pick(1,4,0,measure) && !measure);
    for(int i=0;i<16;++i) {
        const bool expected=i%4==1 || i%4==2;
        for(int layer:{0,1,2,3}) {
            bool take=s.pick(layer,3,8,measure);
            assert(take==expected && measure);
            uint64_t span=1000;
            if(take) span=layer==0?700:layer==1?980:layer==2?1250:(i<10?600:2000);
            s.record(layer,3,8,span);
        }
    }
    for(int layer:{0,1,2,3}) {
        assert(s.pick(layer,3,8,measure)==(layer==0) && !measure);
        assert(!s.pick(layer,4,8,measure) && measure);
        assert(!s.pick(layer,3,1,measure) && measure);
    }
    puts("OK split schedule, bucket isolation, crossover, noise guard");
}
