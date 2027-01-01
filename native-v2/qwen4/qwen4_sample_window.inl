
// Call the current execution owner's native ABI so scheduling, cancellation,
// plugin telemetry and rollback stay identical to regular verified windows.
using SampleDraft = int (*)(void*,int,int,int*,float);
using SampleVerify = int (*)(void*,const int*,int,int*);
using SampleCommit = int (*)(void*,int);
Q4_EXPORT int q4_sample_window(void *handle,void *owner,SampleDraft draft,
        SampleVerify verify,SampleCommit commit,uint64_t seed,uint64_t emitted,
        int token,int width,int adaptive,int coupled,const int *lookup,int count,
        int k,double temp,double top_p,double min_p,const int *stops,int nstop,
        int *result,double *seconds) {
    using Clock=std::chrono::steady_clock;
    auto *e=static_cast<Qwen4Engine *>(handle);
    const int eff_k = (k > 0) ? k : 64;
    if(!e || !owner || !draft || !verify || !commit || !result || !seconds ||
       width<1 || width>7 || count<0 || count>width || (count && !lookup) ||
       k<0 || k>64 || eff_k!=e->shortlist || !(temp>0) || e->need_full_logits ||
       nstop<0 || (nstop && !stops) || e->verify_pending) return -1;
    const auto start=Clock::now();
    int inputs[8]={token}, target[8]={};
    if(count) std::copy_n(lookup,count,inputs+1);
    const int req_width = (!count && adaptive) ? e->draft_policy.suggest_width(width) : width;
    int n=count ? count : draft(owner,token,req_width,inputs+1,adaptive?(coupled?.22f:.25f):0.f);
    if(n<=0 || n>width) return n<0?-2:0;
    auto &s=e->sampling;
    s.cols=0;
    s.top_k_req=k;
    s.temperature=float(temp); s.top_p=float(top_p); s.min_p=float(min_p);
    if(coupled && !count && e->selector_rows==n && e->drafter.gpu_selector.host) {
        auto &proposals=*e->drafter.gpu_selector.host;
        bool finite=true;
        for(int i=0;i<n;++i) for(int j=0;j<16;++j)
            finite=finite && std::isfinite(proposals.scores[i][j]) && proposals.ids[i][j]>=0;
        if(finite) {
            s.cols=16;
            for(int i=0;i<n;++i) {
                std::copy_n(proposals.ids[i],16,s.ids[i]);
                if(!wz::spec::draft(s.ids[i],proposals.scores[i],16,temp,
                        wz::spec::Philox(seed,emitted,i,0).u(),s.q[i],inputs[i+1])) return -3;
            }
        }
    }
    for(int i=0;i<=n;++i) {
        if(i<n) s.proposed[i]=inputs[i+1];
        s.accept[i]=wz::spec::Philox(seed,emitted,i,1).u();
        s.draw[i]=wz::spec::Philox(seed,emitted,i,i==n?3:2).u();
    }
    const auto drafted=Clock::now();
    s.n=n;
    const int verified=verify(owner,inputs,n+1,target);
    s.n=0;
    if(verified!=n+1) return -4;
    int acc=e->h_argmax[0], next=e->h_argmax[1];
    if(acc<0 || acc>n || next<0 || next>=e->desc.vocab_size) {
        commit(owner,0);
        return -5;
    }
    const auto checked=Clock::now();
    for(int i=0;i<acc;++i) for(int j=0;j<nstop;++j)
        if(inputs[i+1]==stops[j]) {acc=i; next=inputs[i+1]; break;}
    if(commit(owner,1+acc)!=0) return -6;
    result[0]=n; result[1]=acc; result[2]=next;
    std::copy_n(inputs+1,acc,result+3);
    const auto committed = Clock::now();
    seconds[0]=std::chrono::duration<double>(drafted-start).count();
    seconds[1]=std::chrono::duration<double>(checked-drafted).count();
    seconds[2]=std::chrono::duration<double>(committed-checked).count();
    if (!count) e->draft_policy.observe(n, acc, seconds[0] + seconds[1] + seconds[2]);
    return 1;
}

// Request-local n-gram index. Never carry text across unrelated API callers.
Q4_EXPORT int q4_sample_begin(void *handle,const int *prompt,int length) {
    auto *e=static_cast<Qwen4Engine *>(handle);
    if(!e || length<0 || (length && !prompt)) return -1;
    e->sample_history.reset();
    e->draft_policy.reset_prompt();
    try {
        auto h=std::make_unique<wizza::spec::ChronoSuffix>(4,32);
        h->append(prompt,size_t(length));
        e->sample_history=std::move(h);
        return 0;
    } catch(...) { return -1; }
}
Q4_EXPORT int q4_sample_direct(void *handle,int token) {
    auto *e=static_cast<Qwen4Engine *>(handle);
    if(!e || !e->sample_history) return -1;
    try {
        e->sample_history->append(token);
        e->drafter.gpu_selector.bank.note(token);
        return 0;
    } catch(...) { return -1; }
}
// Consume whole verification rounds only. The budget here governs when to
// return to the streaming caller, never the total number of generated tokens.
Q4_EXPORT int q4_sample_sequence(void *handle,void *owner,SampleDraft draft,
        SampleVerify verify,SampleVerify verify_lookup,SampleCommit commit,
        uint64_t seed,uint64_t emitted,int anchor,int width,int adaptive,int coupled,
        int k,double temp,double top_p,double min_p,const int *stops,int nstop,
        int remaining,int rounds,int *rows,double *seconds,int *sources) {
    auto *e=static_cast<Qwen4Engine *>(handle);
    if(!e || !e->sample_history || !verify || !verify_lookup || !commit || !draft ||
       !rows || !seconds || !sources || rounds<1 || rounds>4 || width<1 || width>7 ||
       remaining<2 || nstop<0 || (nstop && !stops)) return -1;
    auto &h=*e->sample_history;
    int done=0;
    try {
        while(done<rounds && remaining>=2) {
            if(nstop && std::find(stops,stops+nstop,anchor)!=stops+nstop) break;
            h.append(anchor);
            int ids[7]{};
            int requested=std::min(remaining-1,width);
            int n=h.propose(requested,ids);
            int rc=q4_sample_window(handle,owner,draft,n?verify_lookup:verify,commit,
                  seed,emitted,anchor,requested,adaptive,coupled,ids,n,k,temp,top_p,min_p,
                  stops,nstop,rows,seconds);
            if(rc<0) return rc;
            if(!rc) break;
            const int matched=rows[1];
            if(n) h.observe(matched,n);
            sources[done++]=n;
            for(int i=0;i<matched;++i) h.append(rows[3+i]);
            anchor=rows[2];
            remaining-=matched+1;
            emitted+=matched+1;
            rows+=10;
            seconds+=3;
        }
    } catch(...) { return -7; }
    return done;
}

// Extended device-sampled speculative verification supporting lookup windows up to 15 tokens (M <= 16).
// DFlash2 drafts remain <= 7 (coupled cols=16); pure lookup windows up to 15 use cols=0.
// result stride = 18: [offered, accepted, next, accepted_ids[15]].
Q4_EXPORT int q4_sample_window16(void *handle,void *owner,SampleDraft draft,
        SampleVerify verify,SampleCommit commit,uint64_t seed,uint64_t emitted,
        int token,int width,int adaptive,int coupled,const int *lookup,int count,
        int k,double temp,double top_p,double min_p,const int *stops,int nstop,
        int *result,double *seconds) {
    using Clock=std::chrono::steady_clock;
    auto *e=static_cast<Qwen4Engine *>(handle);
    const int eff_k = (k > 0) ? k : 64;
    if(!e || !owner || !draft || !verify || !commit || !result || !seconds ||
       width<1 || width>15 || count<0 || count>width || (count && !lookup) ||
       k<0 || k>64 || eff_k!=e->shortlist || !(temp>0) || e->need_full_logits ||
       nstop<0 || (nstop && !stops) || e->verify_pending) return -1;
    const auto start=Clock::now();
    int inputs[16]={token}, target[16]={};
    if(count) std::copy_n(lookup,count,inputs+1);
    const int draft_lim = std::min(width, 7);
    const int req_width = (!count && adaptive) ? e->draft_policy.suggest_width(draft_lim) : draft_lim;
    int n=count ? count : draft(owner,token,req_width,inputs+1,adaptive?(coupled?.22f:.25f):0.f);
    if(n<=0 || n>width) return n<0?-2:0;
    auto &s=e->sampling;
    s.cols=0;
    s.top_k_req=k;
    s.temperature=float(temp); s.top_p=float(top_p); s.min_p=float(min_p);
    if(coupled && !count && n<=7 && e->selector_rows==n && e->drafter.gpu_selector.host) {
        auto &proposals=*e->drafter.gpu_selector.host;
        bool finite=true;
        for(int i=0;i<n;++i) for(int j=0;j<16;++j)
            finite=finite && std::isfinite(proposals.scores[i][j]) && proposals.ids[i][j]>=0;
        if(finite) {
            s.cols=16;
            for(int i=0;i<n;++i) {
                std::copy_n(proposals.ids[i],16,s.ids[i]);
                if(!wz::spec::draft(s.ids[i],proposals.scores[i],16,temp,
                        wz::spec::Philox(seed,emitted,i,0).u(),s.q[i],inputs[i+1])) return -3;
            }
        }
    }
    for(int i=0;i<=n;++i) {
        if(i<n) s.proposed[i]=inputs[i+1];
        s.accept[i]=wz::spec::Philox(seed,emitted,i,1).u();
        s.draw[i]=wz::spec::Philox(seed,emitted,i,i==n?3:2).u();
    }
    const auto drafted=Clock::now();
    s.n=n;
    const int verified=verify(owner,inputs,n+1,target);
    s.n=0;
    if(verified!=n+1) return -4;
    int acc=e->h_argmax[0], next=e->h_argmax[1];
    if(acc<0 || acc>n || next<0 || next>=e->desc.vocab_size) {
        commit(owner,0);
        return -5;
    }
    const auto checked=Clock::now();
    for(int i=0;i<acc;++i) for(int j=0;j<nstop;++j)
        if(inputs[i+1]==stops[j]) {acc=i; next=inputs[i+1]; break;}
    if(commit(owner,1+acc)!=0) return -6;
    result[0]=n; result[1]=acc; result[2]=next;
    std::copy_n(inputs+1,acc,result+3);
    const auto committed = Clock::now();
    seconds[0]=std::chrono::duration<double>(drafted-start).count();
    seconds[1]=std::chrono::duration<double>(checked-drafted).count();
    seconds[2]=std::chrono::duration<double>(committed-checked).count();
    if (!count) e->draft_policy.observe(n, acc, seconds[0] + seconds[1] + seconds[2]);
    return 1;
}

Q4_EXPORT int q4_sample_sequence16(void *handle,void *owner,SampleDraft draft,
        SampleVerify verify,SampleVerify verify_lookup,SampleCommit commit,
        uint64_t seed,uint64_t emitted,int anchor,int width,int adaptive,int coupled,
        int k,double temp,double top_p,double min_p,const int *stops,int nstop,
        int remaining,int rounds,int *rows,double *seconds,int *sources) {
    auto *e=static_cast<Qwen4Engine *>(handle);
    if(!e || !e->sample_history || !verify || !verify_lookup || !commit || !draft ||
       !rows || !seconds || !sources || rounds<1 || rounds>4 || width<1 || width>15 ||
       remaining<2 || nstop<0 || (nstop && !stops)) return -1;
    auto &h=*e->sample_history;
    int done=0;
    try {
        while(done<rounds && remaining>=2) {
            if(nstop && std::find(stops,stops+nstop,anchor)!=stops+nstop) break;
            h.append(anchor);
            int ids[15]{};
            int requested=std::min(remaining-1,width);
            int eco_req=e->ecospec_lookup_cap(requested);
            int n=h.propose(eco_req,ids);
            int rc=q4_sample_window16(handle,owner,draft,n?verify_lookup:verify,commit,
                  seed,emitted,anchor,requested,adaptive,coupled,ids,n,k,temp,top_p,min_p,
                  stops,nstop,rows,seconds);
            if(rc<0) return rc;
            if(!rc) break;
            const int matched=rows[1];
            if(n) h.observe(matched,n);
            sources[done++]=n;
            for(int i=0;i<matched;++i) h.append(rows[3+i]);
            anchor=rows[2];
            remaining-=matched+1;
            emitted+=matched+1;
            rows+=18;
            seconds+=3;
        }
    } catch(...) { return -7; }
    return done;
}
