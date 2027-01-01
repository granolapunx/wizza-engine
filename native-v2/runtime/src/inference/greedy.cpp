#define WZ_BUILD
#include "execution.hpp"
#include <algorithm>


// Qwen and Flash Next share this host policy. The plugin supplies CUDA
// primitives. A greedy round commits the anchor plus the exact prefix only.
WZ_API int wz_greedy(wz_execution* s,int anchor,int width,int adaptive,
    const int* lookup,int count,const int* stop,int nstop,int remaining,
    int rounds,int* rows,double* seconds) {
    if(!s || !s->qwen() || !rows || !seconds || width<1 || width>7 ||
       count<0 || count>width || (count && !lookup) || nstop<0 ||
       (nstop && !stop) || remaining<2 || count>=remaining || rounds<1 || rounds>64)
        return WZ_INVALID;
    if(s->owner!=std::this_thread::get_id()) return WZ_OWNER;
    if(!s->active || s->pending || s->failed) return s->reject(WZ_STATE);
    auto terminal=[&](int token){
        for(int j=0;j<nstop;++j) if(stop[j]==token) return true;
        return false;
    };
    int completed=0;
    while(completed<rounds && remaining>1 && !terminal(anchor)) {
        const int requested=std::min(remaining-1,width);
        int inputs[8]={anchor}, best[8]={};
        const auto start=wz::Clock::now();
        int n=count;
        if(count) std::copy_n(lookup,n,inputs+1);
        else {
            n=wz_adaptive(s,anchor,requested,inputs+1,adaptive?0.30f:0.f);
            // Lookup-Chaining: when DFlash2 confidence truncates early, extend with Chrono-Suffix!
            if (n > 0 && n < requested) {
                int extra = s->history.propose_after(inputs + 1, n, requested - n, inputs + 1 + n);
                if (extra > 0) n += extra;
            }
        }
        if(n<0) return n;
        if(n>requested) return s->fail(WZ_RESULT);
        if(!n) break;
        const auto drafted=wz::Clock::now();
        int rc=count?wz_lookup(s,inputs,n+1,best):wz_verify(s,inputs,n+1,best);
        if(rc<0) return rc;
        const auto verified=wz::Clock::now();
        int prefix=0;
        while(prefix<n && best[prefix]==inputs[prefix+1] && !terminal(best[prefix])) ++prefix;
        rc=wz_commit(s,prefix+1);
        if(rc<0) return rc;
        const auto committed=wz::Clock::now();
        rows[0]=n;
        rows[1]=prefix;
        rows[2]=anchor=best[prefix];
        std::copy_n(inputs+1,prefix,rows+3);
        seconds[0]=std::chrono::duration<double>(drafted-start).count();
        seconds[1]=std::chrono::duration<double>(verified-drafted).count();
        seconds[2]=std::chrono::duration<double>(committed-verified).count();
        remaining-=prefix+1;
        ++completed;
        rows+=10;
        seconds+=3;
        if(count) break;
    }
    return completed;
}

// Called from the pipe reader. Only the owner reads or mutates model state.
WZ_API void wz_cancel(wz_execution* s) {
    if(s) s->cancelled.store(true,std::memory_order_release);
}
WZ_API int wz_sequence_reset(wz_execution* s) {
    if(!s || !s->qwen()) return WZ_INVALID;
    if(s->owner!=std::this_thread::get_id()) return WZ_OWNER;
    if(!s->active || s->pending || s->failed) return WZ_STATE;
    s->history.reset();
    return 0;
}
// Run a bounded group of independent verification rounds. The next anchor
// always comes from the target. Lookups never skip verification. Only the
// committed prefix is added to the index. Return at a stop or cancellation
// boundary without launching another model operation.
WZ_API int wz_sequence(wz_execution* s,int anchor,int width,int adaptive,
    const int* stop,int nstop,int remaining,int rounds,int* rows,double* seconds,int* sources) {
    if(!s || !s->qwen() || !rows || !seconds || !sources || width<1 || width>7 ||
       nstop<0 || (nstop && !stop) || rounds<1 || rounds>4 || remaining<2) return WZ_INVALID;
    if(s->owner!=std::this_thread::get_id()) return WZ_OWNER;
    if(!s->active || s->pending || s->failed) return WZ_STATE;
    int done=0;
    while(done<rounds && remaining>=2 && !s->cancelled.load(std::memory_order_acquire)) {
        if(nstop && std::find(stop,stop+nstop,anchor)!=stop+nstop) break;
        int candidate[7];
        s->history.append(anchor);
        int n=s->history.propose(std::min(width,remaining-1),candidate);
        int rc=wz_greedy(s,anchor,width,adaptive,candidate,n,stop,nstop,remaining,1,rows,seconds);
        if(rc<0) return rc;
        if(!rc) break;
        int matched=rows[1];
        sources[done]=n;
        if(n) s->history.observe(matched,n);
        for(int i=0;i<matched;++i) s->history.append(rows[i+3]);
        anchor=rows[2];
        remaining-=matched+1;
        ++done;
        rows+=10;seconds+=3;
    }
    return done;
}
