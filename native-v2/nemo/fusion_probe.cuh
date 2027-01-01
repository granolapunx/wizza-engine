// Test-only production geometry. Shifted matrix starts give distinct expert
// addresses without allocating a full 512-expert bank per format.
API int nc_fusion_probe(int u,int v,int ub,int vb,const void *up,const void *dn,int n){
    if(n<1 || n>8 || !fusion_type(u) || !fusion_type(v) || !up || !dn ||
       ub<=0 || ub>D*4 || vb<=0 || vb>F*4)return -1;
    TRY(
        Engine e;
        e.space=SIZE_MAX;
        CU(cudaStreamCreate(&e.stream));
        e.lanes=n;
        auto make=[&](const char *name,int ty,int bytes,int cols,int rows,const void *src){
            size_t len=size_t(bytes)*(rows+8*K);
            auto p=e.alloc<byte_t>(len);
            CU(cudaMemcpy(p,src,len,cudaMemcpyHostToDevice));
            W w{p,ty,cols,rows,bytes};
            e.model[name]=w;
            return w;
        };
        W a=make("u.weight",u,ub,D,F,up),b=make("v.weight",v,vb,F,D,dn);
        const byte_t *host[16*K]{};
        for(int t=0;t<n;t++)for(int k=0;k<K;k++){
            int id=k<3?k:(k<6?k+K*(t/3):k+K*t);
            host[t*K*2+k]=a.p+id*ub;
            host[t*K*2+K+k]=b.p+id*vb;
        }
        e.slots=e.alloc<const byte_t*>(16*K);
        CU(cudaMemcpy(e.slots,host,sizeof(host),cudaMemcpyHostToDevice));
        e.exp_groups=e.alloc<ExpGroups>(1);
        e.quantbuf=e.alloc<Act>(n*2048);
        Act *other=e.alloc<Act>(n*2048);
        float *x=e.alloc<float>(P*n), *h=e.alloc<float>(P*n), *y=e.alloc<float>(P*n);
        float *hf=e.alloc<float>(P*n),*yf=e.alloc<float>(P*n);
        int *bad=e.alloc<int>(2);
        build_exp_groups<<<1,128,0,e.stream>>>(e.slots,n,e.exp_groups);
        fusion_input<<<dim3(D/256,1,n),256,0,e.stream>>>(x);
        e.mm("u",x,h,1);
        bool packed=e.uses_act(b);
        launch_fused_up(a,x,e.quantbuf,hf,packed?other:nullptr,e.exp_groups,n,nullptr,e.stream);
        if(packed)act_quant<<<e.grid(K*F/256),256,0,e.stream>>>(h,e.quantbuf);
        else act<<<e.grid(K*F/256),256,0,e.stream>>>(h);
        int size=packed?K*F/32*(sizeof(Act)/4):K*F;
        int stride=packed?2048*(sizeof(Act)/4):P;
        fusion_compare<<<dim3((size+255)/256,n),256,0,e.stream>>>(
            packed?(int*)e.quantbuf:(int*)h,packed?(int*)other:(int*)hf,size,stride,bad);
        e.last=h;e.mm("v",h,y,2);
        e.quantbuf=other;e.last=hf;e.mm("v",hf,yf,2);
        fusion_compare<<<dim3(K*D/256,n),256,0,e.stream>>>((int*)y,(int*)yf,K*D,P,bad+1);
        int result[2];
        CU(cudaMemcpyAsync(result,bad,sizeof(result),cudaMemcpyDeviceToHost,e.stream));
        CU(cudaStreamSynchronize(e.stream));
        return result[0]+2*result[1]
    )
}
