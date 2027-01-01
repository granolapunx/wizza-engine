#pragma once
// Internal snapshot ABI. No file offsets or tensor dimensions are trusted.
// Import builds an inactive slot and only q4_snapshot_seal can publish it.
static void capture_expert_plan(const Qwen4Engine &e, std::vector<uint64_t> &map) {
    const size_t n=e.h_exp_freq.size();
    map.resize(n+4);
    for(size_t j=0;j<n;++j)
            map[j]=(uint64_t(e.h_exp_freq[j])<<32)|uint32_t(e.h_exp_to_slot[j]+1);
        map[n]=e.age_rows; map[n+1]=e.promo_clock;
        map[n+2]=e.free_scan_small; map[n+3]=e.free_scan_large;
}

Q4_EXPORT int q4_snapshot_views_v2(void *handle,int slot,int load,int pos,int *hist,
                                 void **base,uint64_t *sizes) {
    if(!handle || unsigned(slot)>1 || !base || !sizes || !hist) return -1;
    auto &e=*static_cast<Qwen4Engine*>(handle);
    auto &s=e.snaps[slot];
    if(load) {
        if(pos<=0 || pos>=e.max_ctx || e.verify_pending) return -1;
        for(int j=0;j<2;++j) if(hist[j]<0 || hist[j]>=e.desc.vocab_size) return -1;
        s.valid=false;
        s.pos=pos;
        s.ple_tok_hist[0]=hist[0]; s.ple_tok_hist[1]=hist[1];
        s.draft_ctx_len=e.drafter.loaded?pos:0;
        try {
            e.size_snapshot(s,pos);
            const auto &d=e.drafter;
            size_t n=d.loaded?size_t(d.n_layers)*std::min(pos,d.window)*d.kv_heads*d.head_dim:0;
            s.draft_k.resize(n); s.draft_v.resize(n);
        } catch(...) {return -1;}
    } else {
        if(!s.valid || (e.drafter.loaded && s.draft_ctx_len!=s.pos)) return -1;
        hist[0]=int(s.ple_tok_hist[0]); hist[1]=int(s.ple_tok_hist[1]);
    }
    int i=0;
    auto plane=[&](auto &v){base[i]=v.data(); sizes[i++]=v.size()*sizeof(v[0]);};
    plane(s.ple_conv_hist); plane(s.gdn_S); plane(s.gdn_conv); plane(s.qsa_k);
    plane(s.qsa_v); plane(s.idx_ck); plane(s.idx_tail); plane(s.draft_k); plane(s.draft_v);
    const size_t n=e.h_exp_freq.size();
    try { s.expert_map.resize(n+4); } catch(...) {return -1;}
    if(!load) {
        capture_expert_plan(e,s.expert_map);
    }
    plane(s.expert_map);
    return s.pos;
}
// Reconstruct the split between host and device experts before continuing
// a saved conversation. The checkpoint contains IDs and counters, never pointers.
static bool restore_expert_plan(Qwen4Engine &e,const std::vector<uint64_t> &plan,int pos) {
    const size_t n=e.h_exp_freq.size();
    if(plan.size()!=n+4 || plan[n]>63 || plan[n+2]>e.pool_slots.size()+n ||
       plan[n+3]>e.pool_slots.size()+n || !e.reserve_rows(pos)) return false;
    const size_t slots=e.exp_slot_count;
    std::vector<int> owner(slots,-1);
    std::vector<int> order;
    std::vector<uint32_t> freq(n);
    for(size_t x=0;x<n;++x) {
        freq[x]=uint32_t(plan[x]>>32);
        unsigned slot=uint32_t(plan[x]);
        if(!slot) continue;
        if(slot>n || freq[x]>0x7fffffffu) return false;
        order.push_back(int(x));
    }
    if(order.size()>slots) return false;
    // Keep the exact owner map on matching devices. If a bank shrank, put
    // larger rows first, then use small slots. Refuse partial restoration.
    bool exact=true;
    for(int flat:order) {
        size_t s=uint32_t(plan[flat])-1;
        if(s>=slots || owner[s]>=0 ||
           e.slot_cap[s]<e.dev_layers[flat/e.desc.n_experts].total_exp_bytes) {exact=false;break;}
        owner[s]=flat;
    }
    if(!exact) {
        std::fill(owner.begin(),owner.end(),-1);
        auto bytes=[&](int flat){return e.dev_layers[flat/e.desc.n_experts].total_exp_bytes;};
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return bytes(a)>bytes(b);});
        std::vector<size_t> free(slots);
        for(size_t i=0;i<slots;++i) free[i]=i;
        std::stable_sort(free.begin(),free.end(),[&](size_t a,size_t b){return e.slot_cap[a]>e.slot_cap[b];});
        for(size_t i=0;i<order.size();++i) {
            if(bytes(order[i])>e.slot_cap[free[i]]) return false;
            owner[free[i]]=order[i];
        }
    }
    e.streams.sync_all();
    e.promo_pending=false;
    e.pending_promos.clear();
    e.commit_promos.clear();
    std::fill(e.h_exp_to_slot.begin(),e.h_exp_to_slot.end(),-1);
    std::fill(e.h_slot_ptr.begin(),e.h_slot_ptr.end(),nullptr);
    int copied=0;
    for(size_t s=0;s<slots;++s) {
        int flat=owner[s];
        if(flat>=0) {
            if(e.h_slot_to_exp[s]!=flat) {
                int b=copied++&(Qwen4Engine::N_STAGE-1);
                if(cudaEventSynchronize(e.h_stage_done[b])!=cudaSuccess) e.upload_failed=true;
                if(e.upload_failed) return false;
                e.stage_expert_async(flat/e.desc.n_experts,flat%e.desc.n_experts,e.pool_slots[s],b);
                if(cudaEventRecord(e.h_stage_done[b],e.streams.transfer)!=cudaSuccess) e.upload_failed=true;
            }
            e.h_exp_to_slot[flat]=int(s);
            e.h_slot_ptr[flat]=e.pool_slots[s];
        }
        e.h_slot_to_exp[s]=flat;
    }
    if(cudaStreamSynchronize(e.streams.transfer)!=cudaSuccess ||
       cudaMemcpy(e.d_slot_ptr,e.h_slot_ptr.data(),n*sizeof(void*),cudaMemcpyHostToDevice)!=cudaSuccess)
        e.upload_failed=true;
    if(e.upload_failed) return false;
    e.h_exp_freq.swap(freq);
    e.exp_slots_used=order.size();
    e.age_rows=unsigned(plan[n]); e.promo_clock=size_t(plan[n+1]);
    e.free_scan_small=exact?std::min(slots,size_t(plan[n+2])):0;
    e.free_scan_large=exact?std::min(slots,size_t(plan[n+3])):0;
    return true;
}
Q4_EXPORT int q4_snapshot_seal(void *handle,int slot,int pos) {
    if(!handle || unsigned(slot)>1 || pos<=0) return -1;
    auto &s=static_cast<Qwen4Engine*>(handle)->snaps[slot];
    if(s.pos!=pos || s.valid || s.gdn_S.empty()) return -1;
    try {
        if(!restore_expert_plan(*static_cast<Qwen4Engine*>(handle),s.expert_map,pos)) return -1;
    } catch(...) { return -1; }
    s.valid=true;
    return 0;
}

// A request may have advanced farther than its last yielded token because
// the target commits a complete speculative window at once. Save that exact
// position and ownership. Slot 2 holds the initial placement for new lanes.
Q4_EXPORT int q4_lane_state(void *handle,int slot,int save) {
    if(!handle || unsigned(slot)>2) return -1;
    auto &e=*static_cast<Qwen4Engine*>(handle);
    auto &map=slot==2 ? e.lane_seed : e.snaps[slot].expert_map;
    try {
        if(save) {
            if(e.verify_pending || (slot!=2 && !e.save_snapshot(slot))) return -1;
            capture_expert_plan(e,map);
            return 0;
        }
        if(slot!=2 && !e.snaps[slot].valid) return -1;
        if(!restore_expert_plan(e,map,slot==2?0:e.snaps[slot].pos)) return -1;
        if(slot!=2 && !e.restore_snapshot(slot)) return -1;
        return 0;
    } catch(...) { return -1; }
}
