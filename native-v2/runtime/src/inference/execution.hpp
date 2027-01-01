#pragma once
#include <thread>
#include <atomic>
#include "suffix_index.hpp"
#include "../telemetry/stage_timer.hpp"

// Each model owns exactly one execution lane. No process-wide active session,
// lock, global CUDA stream or shared pending length across users.
struct wz_execution {
    const uint32_t family;
    void* const model;
    const wz_dispatch ops;
    const std::thread::id owner = std::this_thread::get_id();
    wz_report report{};
    bool active=false, failed=false, head_seen=false;
    int pending=0;
    std::atomic<bool> cancelled{false};
    wz::SuffixIndex history;
    // Optional extension, kept outside the public dispatch table for ABI compatibility.
    int (*muse_walk)(void*,int,int,float,const float*,int*,int*,float*) = nullptr;

    bool qwen() const {return family==WZ_QWEN4 || family==WZ_FLASH_NEXT;}
    int reject(int reason) { ++report.violations; return reason; }
    int fail(int result) {failed=true; ++report.failures; return result;}
    template<class F>
    int execute(wz_stage stage,int rows,bool valid,F call) {
        if(owner!=std::this_thread::get_id()) return WZ_OWNER;
        if(!active || failed || (stage==WZ_COMMIT)!=(pending!=0)) return reject(WZ_STATE);
        if(!valid || rows<1 || (stage==WZ_COMMIT && rows>pending)) return reject(WZ_INVALID);
        wz::Measure timer{report.stages[stage]};
        int rc=call();
        timer.record(rows);
        if(rc<0) return fail(rc);
        if(stage==WZ_VERIFY) {
            if(qwen() && rc!=rows) return fail(WZ_RESULT);
            pending=rows;
        } else if(stage==WZ_COMMIT) {
            if(rc!=0) return fail(WZ_RESULT);
            report.committed+=rows;
            report.discarded+=pending-rows;
            pending=0;
        }
        return rc;
    }
};
