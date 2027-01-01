#pragma once
// Greedy verification stays inside the model library. The client chooses the
// streaming quantum. Each returned row is one complete, committed window.
// row = [offered, accepted, next, accepted_ids[7]], seconds = [draft, target, commit].
Q4_EXPORT int q4_greedy_run(void *handle, int anchor, int width, int adaptive,
    const int *lookup, int count, const int *stop, int nstop, int remaining,
    int rounds, int *rows, double *seconds) {
    using Clock=std::chrono::steady_clock;
    if(!handle || !rows || !seconds || width<1 || width>7 || count<0 ||
       count>width || (count && !lookup) || nstop<0 || (nstop && !stop) ||
       rounds<1 || rounds>64 || remaining<2 || count>=remaining) return -1;
    auto terminal=[&](int id) {
        for(int i=0;i<nstop;++i) if(stop[i]==id) return true;
        return false;
    };
    auto *eng = static_cast<Qwen4Engine *>(handle);
    int r=0;
    while(r<rounds && remaining>=2 && !terminal(anchor)) {
        int in[8]={anchor}, target[8]={};
        const int request=std::min(width,remaining-1);
        const int req_width=(!count && adaptive) ? eng->draft_policy.suggest_width(request) : request;
        const auto start=Clock::now();
        if(count) std::copy_n(lookup,count,in+1);
        int n=count?count:q4_draft_propose_adaptive(handle,anchor,req_width,in+1,adaptive?.20f:0.f);
        if(n<0 || n>request) return -2;
        if(!n) break;
        const auto proposed=Clock::now();
        int verified=count?q4_step_verify_lookup(handle,in,n+1,target):q4_step_verify(handle,in,n+1,target);
        if(verified!=n+1) return -3;
        const auto checked=Clock::now();
        int accepted=0;
        while(accepted<n && target[accepted]==in[accepted+1] && !terminal(target[accepted])) ++accepted;
        if(q4_verify_commit(handle,1+accepted)!=0) return -4;
        const auto committed=Clock::now();
        rows[0]=n; rows[1]=accepted; rows[2]=anchor=target[accepted];
        std::copy_n(in+1,accepted,rows+3);
        seconds[0]=std::chrono::duration<double>(proposed-start).count();
        seconds[1]=std::chrono::duration<double>(checked-proposed).count();
        seconds[2]=std::chrono::duration<double>(committed-checked).count();
        if (!count) eng->draft_policy.observe(n, accepted, seconds[0] + seconds[1] + seconds[2]);
        seconds+=3; rows+=10; remaining-=accepted+1; ++r;
        if(count) break;
    }
    return r;
}

// Extended greedy verification for lookup windows up to 15 draft tokens (M <= 16).
// row = [offered, accepted, next, accepted_ids[15]] (stride 18), seconds = [draft, target, commit].
Q4_EXPORT int q4_greedy_run16(void *handle, int anchor, int width, int adaptive,
    const int *lookup, int count, const int *stop, int nstop, int remaining,
    int rounds, int *rows, double *seconds) {
    using Clock=std::chrono::steady_clock;
    if(!handle || !rows || !seconds || width<1 || width>15 || count<0 ||
       count>width || (count && !lookup) || nstop<0 || (nstop && !stop) ||
       rounds<1 || rounds>64 || remaining<2 || count>=remaining) return -1;
    auto terminal=[&](int id) {
        for(int i=0;i<nstop;++i) if(stop[i]==id) return true;
        return false;
    };
    auto *eng = static_cast<Qwen4Engine *>(handle);
    int r=0;
    while(r<rounds && remaining>=2 && !terminal(anchor)) {
        int in[16]={anchor}, target[16]={};
        const int request=std::min(width,remaining-1);
        const int draft_lim=std::min(request,7);
        const int req_width=(!count && adaptive) ? eng->draft_policy.suggest_width(draft_lim) : draft_lim;
        const auto start=Clock::now();
        if(count) std::copy_n(lookup,count,in+1);
        int n=count?count:q4_draft_propose_adaptive(handle,anchor,req_width,in+1,adaptive?.20f:0.f);
        if(n<0 || n>request) return -2;
        if(!n) break;
        const auto proposed=Clock::now();
        int verified=count?q4_step_verify_lookup(handle,in,n+1,target):q4_step_verify(handle,in,n+1,target);
        if(verified!=n+1) return -3;
        const auto checked=Clock::now();
        int accepted=0;
        while(accepted<n && target[accepted]==in[accepted+1] && !terminal(target[accepted])) ++accepted;
        if(q4_verify_commit(handle,1+accepted)!=0) return -4;
        const auto committed=Clock::now();
        rows[0]=n; rows[1]=accepted; rows[2]=anchor=target[accepted];
        std::copy_n(in+1,accepted,rows+3);
        seconds[0]=std::chrono::duration<double>(proposed-start).count();
        seconds[1]=std::chrono::duration<double>(checked-proposed).count();
        seconds[2]=std::chrono::duration<double>(committed-checked).count();
        if (!count) eng->draft_policy.observe(n, accepted, seconds[0] + seconds[1] + seconds[2]);
        seconds+=3; rows+=18; remaining-=accepted+1; ++r;
        if(count) break;
    }
    return r;
}
