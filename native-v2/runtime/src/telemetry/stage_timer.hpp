#pragma once
#include <chrono>
#include "../../include/wizza/execution.h"

namespace wz {
using Clock = std::chrono::steady_clock;
// Host latency of plugin calls. No CUDA event, stream wait, logging or heap
// allocation in the token loop. This includes CPU work and existing waits.
struct Measure {
    wz_stage_measure &s;
    Clock::time_point start = Clock::now();
    void record(int rows) const {
        uint64_t dt = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
        ++s.calls;
        s.rows += rows;
        s.ns += dt;
        if(dt>s.max_ns) s.max_ns=dt;
    }
};
}
