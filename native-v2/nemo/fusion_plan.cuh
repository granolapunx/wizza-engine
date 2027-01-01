// Included inside Engine. Calibration uses the normal resident expert
// projections on the current device. One bit per verification width.
bool fusion_enabled=false;
unsigned char fusion_mask[40]{};
bool use_fusion(int i,bool head,W up,W dn) const {
    return head && !split && fusion_enabled && lanes>=1 && lanes<=8 &&
           (fusion_mask[i]&(1u<<(lanes-1))) && fusion_pair(up,dn);
}
void invalidate_fusion_graphs() {
    CU(cudaStreamSynchronize(stream));
    for(auto &row:graphs) if(row[1]){
        CU(cudaGraphExecDestroy(row[1]));row[1]=nullptr;
    }
    for(auto &row:batches)for(int j=1;j<B;++j)if(row[j]){
        CU(cudaGraphExecDestroy(row[j]));row[j]=nullptr;
    }
}
int set_fused(bool active) {
    if(pending || (active && (!fused_q || split)))return 0;
    if(active==fusion_enabled)return 1;
    invalidate_fusion_graphs();
    fusion_enabled=active;
    return 1;
}
int fusion_plan(unsigned char *masks,bool restore,float *samples) {
    if(!fused_q || pending || split || !masks || lanes!=1 || fusion_enabled)return 0;
    const int limit=max(1,min(8,verify_max));
    unsigned char next[40]{};
    if(!restore && !samples)return 0;
    if(restore){
        for(int i=0;i<40;i++){
            if(!masks[i])continue;
            string key="blk."+to_string(i)+".";
            if(!l[i].cache.count || (masks[i]>>limit) ||
               !fusion_pair(model.at(key+"ffn_up_exps.weight"),model.at(key+"ffn_down_exps.weight")))return 0;
            next[i]=masks[i];
        }
    }else{
        struct Scratch {
            Engine &e;
            string saved;
            cudaEvent_t marks[5]{};
            ~Scratch(){
                for(auto mark:marks)if(mark)cudaEventDestroy(mark);
                e.lanes=1;e.last=nullptr;e.prefix=saved;
            }
        } r{*this,prefix};
        for(auto &mark:r.marks) CU(cudaEventCreate(&mark));
        CU(cudaStreamSynchronize(stream));
        // Two projections can reuse the same weight bank. The branch reading
        // integer activations needs a distinct output until all tiles finish.
        float *x=tmp,*a=x+P*limit,*b=a+P*limit;
        int *bad=reinterpret_cast<int*>(b+P*limit);
        fusion_input<<<dim3(D/256,1,limit),256,0,stream>>>(x);
        quant<<<dim3(D/256,1,limit),256,0,stream>>>(x,quantbuf,D);
        for(int i=0;i<40;i++){
            auto &bank=l[i].cache;
            if(!bank.count)continue;
            prefix="blk."+to_string(i)+".";
            W up=wt("ffn_up_exps.weight"),dn=wt("ffn_down_exps.weight");
            if(!fusion_pair(up,dn))continue;
            const bool packed=uses_act(dn);
            int stable=bank.spare?bank.fixed:bank.count;
            if(stable<K)continue;
            int pitch=up.bytes*F+dn.bytes*D;
            for(lanes=1;lanes<=limit;++lanes){
                fusion_slots<<<1,128,0,stream>>>(slots,bank.pool,stable,pitch,up.bytes*F,lanes);
                if(lanes>1)build_exp_groups<<<1,128,0,stream>>>(slots,lanes,exp_groups);
                auto run=[&](bool fuse){
                    if(fuse){
                        if(lanes==1)build_exp_groups<<<1,128,0,stream>>>(slots,1,exp_groups);
                        launch_fused_up(up,x,quantbuf,b,packed?fused_q:nullptr,exp_groups,lanes,xxs_grid,stream);
                    }else{
                        last=x;
                        mm("ffn_up_exps",x,a,1);
                        if(packed)act_quant<<<grid(K*F/256),256,0,stream>>>(a,quantbuf_up);
                        else act<<<grid(K*F/256),256,0,stream>>>(a);
                    }
                };
                run(false);run(true);
                CU(cudaMemsetAsync(bad,0,sizeof(int),stream));
                const int count=packed?K*F/32*(sizeof(Act)/4):K*F;
                const int stride=packed?2048*(sizeof(Act)/4):P;
                fusion_compare<<<dim3((count+255)/256,lanes),256,0,stream>>>(
                    packed?(int*)quantbuf_up:(int*)a,packed?(int*)fused_q:(int*)b,count,stride,bad);
                constexpr int reps=3;
                for(int k=0;k<4;k++){
                    CU(cudaEventRecord(r.marks[k],stream));
                    for(int j=0;j<reps;j++)run(k==1||k==2);
                }
                CU(cudaEventRecord(r.marks[4],stream));
                int mismatch=0;
                CU(cudaMemcpyAsync(&mismatch,bad,sizeof(int),cudaMemcpyDeviceToHost,stream));
                CU(cudaStreamSynchronize(stream));
                auto *s=samples+5*(8*i+lanes-1);
                for(int k=0;k<4;k++){
                    CU(cudaEventElapsedTime(s+k,r.marks[k],r.marks[k+1]));
                    s[k]*=1000.f/reps;
                }
                s[4]=mismatch?0.f:1.f;
                if(!mismatch && s[1]>0 && s[2]>0 && s[0]>1.025f*s[1] && s[3]>1.025f*s[2])
                    next[i]|=1u<<(lanes-1);
            }
        }
    }
    memcpy(fusion_mask,next,40);
    memcpy(masks,next,40);
    int count=0;
    for(auto bits:next)count+=bits!=0;
    return count;
}
