#define WZ_BUILD
#include "execution.hpp"
#include <new>


using Session=wz_execution;

WZ_API Session* wz_attach(uint32_t f,void* model,const wz_dispatch* d) {
    if(!model || !d || d->version!=WZ_DISPATCH_VERSION || d->size!=sizeof(*d) || !d->commit) return nullptr;
    switch(f) {
        case WZ_NEMO: if(!d->run || !d->nemo_batch) return nullptr; break;
        case WZ_MUSE: if(!d->run || !d->muse_batch) return nullptr; break;
        case WZ_QWEN4: case WZ_FLASH_NEXT:
            if(!d->prefill || !d->step || !d->verify) return nullptr;
            break;
        default: return nullptr;
    }
    return new(std::nothrow) Session{f,model,*d};
}
WZ_API int wz_begin(Session* s) {
    if(!s) return WZ_INVALID;
    if(s->owner!=std::this_thread::get_id()) return WZ_OWNER;
    if(s->active) return s->reject(WZ_STATE);
    auto seq=s->report.sequence+1;
    s->report={};
    s->report.sequence=seq;
    s->active=true;
    s->failed=false;
    s->head_seen=false;
    s->cancelled.store(false,std::memory_order_release);
    return 0;
}
WZ_API int wz_end(Session* s,wz_report* out,uint32_t size) {
    if(!s || !out || size!=sizeof(*out)) return WZ_INVALID;
    if(s->owner!=std::this_thread::get_id()) return WZ_OWNER;
    if(!s->active) return WZ_STATE;
    // A stopped stream can leave an unconsumed speculative suffix. Never
    // advance model state for it. Model reset/restore still belongs to plugins.
    s->report.abandoned=s->pending;
    s->pending=0;
    s->active=false;
    *out=s->report;
    return 0;
}
WZ_API int wz_detach(Session* s) {
    if(!s) return WZ_INVALID;
    if(s->owner!=std::this_thread::get_id()) return WZ_OWNER;
    if(s->active) return WZ_STATE;
    delete s;
    return 0;
}
WZ_API int wz_prefill(Session* s,const int* t,int n) {
    if(!s) return WZ_INVALID;
    int rc = s->execute(WZ_PREFILL,n,s->qwen() && t,[&]{return s->ops.prefill(s->model,t,n);});
    if (rc >= 0 && t && n > 0) s->history.append(t, size_t(n));
    return rc;
}
WZ_API int wz_step(Session* s,int token) {
    if(!s) return WZ_INVALID;
    return s->execute(WZ_DECODE,1,s->qwen(),[&]{return s->ops.step(s->model,token);});
}
static int verify(Session* s,const int* t,int n,int* best,bool lookup) {
    if(!s) return WZ_INVALID;
    auto op=lookup?s->ops.lookup:s->ops.verify;
    return s->execute(WZ_VERIFY,n,s->qwen() && op && t && best,[&]{return op(s->model,t,n,best);});
}
WZ_API int wz_verify(Session* s,const int* t,int n,int* best) {return verify(s,t,n,best,false);}
WZ_API int wz_lookup(Session* s,const int* t,int n,int* best) {return verify(s,t,n,best,true);}
WZ_API int wz_commit(Session* s,int n) {
    if(!s) return WZ_INVALID;
    return s->execute(WZ_COMMIT,n,true,[&]{return s->ops.commit(s->model,n);});
}
WZ_API int wz_draft(Session* s,int token,int n,int* out) {
    if(!s) return WZ_INVALID;
    return s->execute(WZ_DRAFT,n,s->qwen() && s->ops.draft && out,
        [&]{return s->ops.draft(s->model,token,n,out);});
}
WZ_API int wz_adaptive(Session* s,int token,int n,int* out,float threshold) {
    if(!s) return WZ_INVALID;
    return s->execute(WZ_DRAFT,n,s->qwen() && s->ops.adaptive && out,
        [&]{return s->ops.adaptive(s->model,token,n,out,threshold);});
}
WZ_API int wz_run(Session* s,int token,int head) {
    if(!s) return WZ_INVALID;
    if(s->owner!=std::this_thread::get_id()) return WZ_OWNER;
    // Muse and Nemo always reserve the final prompt row for the first LM
    // head. Count it as prompt work, even for a one-token uncached suffix.
    int rc=s->execute(s->head_seen?WZ_DECODE:WZ_PREFILL,1,!s->qwen() && (head==0 || head==1),
        [&]{return s->ops.run(s->model,token,head);});
    if(rc>=0 && head) s->head_seen=true;
    return rc;
}
WZ_API int wz_batch(Session* s,int* t,int n,int v,int* best,float* logits) {
    if(!s) return WZ_INVALID;
    bool valid=t && !s->qwen() && (v==0 || (v==1 && best) || (v==-1 && s->family==WZ_MUSE));
    return s->execute(v==1?WZ_VERIFY:WZ_PREFILL,n,valid,[&]{
        return s->family==WZ_NEMO?s->ops.nemo_batch(s->model,t,n,v,best,logits):
                                  s->ops.muse_batch(s->model,t,n,v,best,logits);
    });
}
static int propose(Session* s,int token,int* out,int n,bool confidence) {
    if(!s) return WZ_INVALID;
    auto op=confidence?s->ops.nemo_predict:s->ops.nemo_propose;
    return s->execute(WZ_DRAFT,n,s->family==WZ_NEMO && op && out,[&]{return op(s->model,token,out,n);});
}
WZ_API int wz_nemo_propose(Session* s,int t,int* out,int n) {return propose(s,t,out,n,false);}
WZ_API int wz_nemo_predict(Session* s,int t,int* out,int n) {return propose(s,t,out,n,true);}
WZ_API int wz_muse_propose(Session* s,int token,int n,int* out,float* scores) {
    if(!s) return WZ_INVALID;
    return s->execute(WZ_DRAFT,n,s->family==WZ_MUSE && s->ops.muse_propose && out && scores,
        [&]{return s->ops.muse_propose(s->model,token,n,out,scores);});
}
WZ_API int wz_muse_propose_walk(Session* s,int token,int n,float temp,const float* random,
                                int* proposed,int* candidates,float* probabilities) {
    if(!s) return WZ_INVALID;
    const bool valid = s->family==WZ_MUSE && s->muse_walk && proposed &&
                       (temp==0.f || (temp>0.f && random && candidates && probabilities));
    return s->execute(WZ_DRAFT,n,valid,[&]{
        return s->muse_walk(s->model,token,n,temp,random,proposed,candidates,probabilities);
    });
}
