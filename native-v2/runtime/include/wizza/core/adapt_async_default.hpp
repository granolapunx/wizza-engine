#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace wizza::core {
struct AdaptAsyncAuto {
    int flag=-1, env=-1;
    bool cuda=false, serve=false, adaptive=false, arena=false;
    bool multi_gpu=false, pipeline_windows=false, batch=false, peer=false;
    bool remote_opt=false, adapt_overlap=false;
    int fetch=0;
};
inline int adapt_async_env() {
    const auto* setting=std::getenv("WIZZA_ADAPT_ASYNC");
    return setting && *setting ? int(std::strtol(setting,nullptr,10)) : -1;
}
inline bool adapt_async_self_decides(const AdaptAsyncAuto& plan,const char** why=nullptr) {
    const char* blocked =
        plan.flag>=0 ? "explicit cache schedule" :
        plan.env==0 ? "async adaptation disabled" :
        !plan.cuda ? "CUDA required" :
        !plan.serve ? "interactive session required" :
        !plan.adaptive ? "fixed expert placement" :
        !plan.arena ? "host arena unavailable" :
        plan.multi_gpu ? "split layers" :
        plan.pipeline_windows ? "pipelined verification" :
        plan.batch ? "batched session" :
        plan.peer ? "peer experts" :
        plan.remote_opt ? "remote worker" :
        plan.adapt_overlap ? "overlapped swaps" :
        plan.fetch>0 ? "direct expert fetch" : nullptr;
    if (why) *why=blocked;
    return blocked==nullptr;
}

// Compare *total* time per committed token. A short rejected window and
// a long accepted window have different denominators. A new arm() starts
// from clean state even if the preceding trial was interrupted.
class AdaptAsyncSelf {
public:
    enum class Phase { Off, Measure, Trial, Done };
    enum class Action { None, ToAsync, ToBlocking };
    struct Config {
        int warmup_windows=64, measure_windows=64, trial_windows=64, trial_skip=4;
        double wait_frac_min=0.05, gain_min=0.98;
    };
    AdaptAsyncSelf()=default;
    explicit AdaptAsyncSelf(const Config& settings) : config_(settings) {}
    void arm() {
        sample_={};
        baseline_=trial_=wait_=0;
        retained_=false;
        phase_=Phase::Measure;
        skip_=std::max(0,config_.warmup_windows);
    }
    Phase phase() const noexcept { return phase_; }
    bool trialing() const noexcept { return phase_==Phase::Trial; }
    bool kept() const noexcept { return retained_; }
    double wait_fraction() const noexcept { return wait_; }
    double measure_ms_per_token() const noexcept { return baseline_; }
    double trial_ms_per_token() const noexcept { return trial_; }
    Action window(double elapsed,double stalled,int emitted) {
        if (phase_!=Phase::Measure && !trialing()) return Action::None;
        if (emitted<=0 || !std::isfinite(elapsed) || elapsed<=0 || !std::isfinite(stalled)) return Action::None;
        if (skip_>0) { --skip_; return Action::None; }
        sample_.elapsed+=elapsed;
        sample_.waiting+=std::clamp(stalled,0.,elapsed);
        sample_.tokens+=emitted;
        if (++sample_.count < (trialing()?config_.trial_windows:config_.measure_windows)) return Action::None;
        const double time=sample_.elapsed/sample_.tokens;
        if (trialing()) {
            phase_=Phase::Done;
            trial_=time;
            retained_=trial_*config_.gain_min<=baseline_;
            return retained_ ? Action::None : Action::ToBlocking;
        }
        baseline_=time;
        wait_=sample_.waiting/sample_.elapsed;
        if (wait_<config_.wait_frac_min) {
            phase_=Phase::Done;
            return Action::None;
        }
        sample_={};
        skip_=std::max(0,config_.trial_skip);
        phase_=Phase::Trial;
        return Action::ToAsync;
    }
private:
    Config config_{};
    struct { double elapsed=0,waiting=0,tokens=0; int count=0; } sample_;
    Phase phase_=Phase::Off;
    int skip_=0;
    bool retained_=false;
    double baseline_=0,trial_=0,wait_=0;
};
}
