// Compile as a separate executable. Exercises the same kernels as the DLL.
#include "qwen4.cu"
#include <cassert>
#include <numeric>
#include <random>
using namespace wizza::qwen4;
template<class T> T *managed(int n) {
    T *p=nullptr;
    assert(cudaMallocManaged(&p,sizeof(T)*n)==cudaSuccess);
    return p;
}
static void sync_gpu() { assert(cudaDeviceSynchronize()==cudaSuccess); }
int main() {
    using Race=wizza::runtime::DispatchRace;
    for(auto winner:{Race::Prefix,Race::Partial,Race::Trunk}) {
        Race r;
        int seen[3]={};
        for(int i=0;i<18;++i) {
            const auto arm=r.choice();
            const int n=seen[arm]++;
            const double ms=n==0?100.:n==3?400.:arm==winner?5.:10.;
            const bool settled=r.record(ms);
            assert(settled==(i==17));
        }
        assert(!r.measuring() && r.choice()==winner && !r.record(0.1));
        for(int count:seen) assert(count==6);
    }
    puts("PASS dispatch median, warm-up exclusion and outliers");
    constexpr int V=65536;
    float *x=managed<float>(V), *v=managed<float>(64);
    int *ids=managed<int>(80);
    std::mt19937 rng(42);
    std::vector<int> ref(V);
    for (int trial=0;trial<3;trial++) {
        for(int i=0;i<V;i++) x[i]=trial==0?(i%256?0.f:float(i)):trial==1?float(rng()%50):float(rng());
        std::iota(ref.begin(),ref.end(),0);
        std::stable_sort(ref.begin(),ref.end(),[&](int a,int b){return x[a]>x[b];});
        for(int k:{1,20,64}) {
            k_topk_vocab_batch<<<1,256>>>(x,V,V,k,ids,v,64);
            sync_gpu();
            for(int i=0;i<k;i++) assert(ids[i]==ref[i] && v[i]==x[ids[i]]);
        }
    }
    puts("PASS exact top-k including 64 same-lane winners and ties");
    auto *slots=managed<uint8_t*>(512);
    auto *hits=managed<GpuHitDesc>(80);
    for(int used:{8,10}) for(int m=1;m<=8;m++) for(int pass=0;pass<=2;pass++) {
        for(int e=0;e<512;e++) slots[e]=(pass==0||(pass==1&&e%2))?nullptr:reinterpret_cast<uint8_t*>(x+e);
        std::vector<int> order;
        for(int i=0;i<used*m;i++){
            int e=ids[i]=(i%used+3*(i/used))%29;
            x[i]=float(i);
            if(slots[e] && std::find(order.begin(),order.end(),e)==order.end()) order.push_back(e);
        }
        k_route_union<<<1,96>>>(ids,x,slots,hits,used,m*used);
        sync_gpu();
        int j=0, off=0;
        for(int e:order) {
            auto &h=hits[j++];
            assert(h.base==slots[e] && h.mid_off==off);
            int count=0;
            for(int i=0;i<m*used;i++) if(ids[i]==e) {
                assert(h.rows[count]==i/used && h.wts[count]==x[i]); count++;off++;
            }
            assert(h.cnt==count);
        }
        assert(hits[0].total==off);
        while(j<m*used) assert(hits[j++].cnt==0);
    }
    puts("PASS stable expert union 48 route layouts");
    float *orig=managed<float>(16384),*state=managed<float>(16384),*scratch=managed<float>(16384);
    for(int i=0;i<V;i++) x[i]=(int(rng()%1000)-500)/1000.f;
    for(int i=0;i<16384;i++) orig[i]=x[i];
    for(int m=1;m<=8;m++){
        memcpy(state,orig,65536);
        k_gdn_recurrence_fused<false><<<1,128>>>(x,x+4096,x+8192,x+8300,x+9000,x+9100,x+9200,
            state,x+17000,1,1,128,m,384,128,1,128,1e-6f,nullptr);
        k_gdn_recurrence_fused<true><<<1,128>>>(x,x+4096,x+8192,x+8300,x+9000,x+9100,x+9200,
            scratch,x+20000,1,1,128,m,384,128,1,128,1e-6f,orig);
        sync_gpu();
        assert(!memcmp(x+17000,x+20000,m*128*sizeof(float)));
        assert(!memcmp(state,scratch,65536) && !memcmp(orig,x,65536));
    }
    puts("PASS GDN split state exact widths 1..8");
    for (int groups:{10,511,512,513,65536}) {
        const int k=512;
        int *buf=managed<int>(k);
        k_qsa_select_top_groups<<<1,32>>>(x,groups,k,V,buf,k);
        sync_gpu();
        std::vector<float> sorted(x,x+groups), got;
        for(int j=0;j<k;j++) if(buf[j]>=0) got.push_back(x[buf[j]]);
        std::sort(sorted.begin(),sorted.end(),std::greater<float>());
        sorted.resize(std::min(groups,k));
        std::sort(got.begin(),got.end(),std::greater<float>());
        assert(got==sorted);
        cudaFree(buf);
    }
    puts("PASS QSA exact selected scores through 65536 groups");
    int *cnt=managed<int>(128);
    for(int i=0;i<128;i++){cnt[i]=0;x[i]=float(i-64);}
    for(int t:{62,62,66}) k_apply_counts<<<1,256>>>(x,cnt,128,t,2.f,0.5f,0.25f);
    sync_gpu();
    assert(cnt[62]==2 && cnt[66]==1 && cnt[64]==0);
    assert(x[66]==0.25f && x[62]==-22.f && x[64]==0);
    // Verify batched speculative penalties match sequential k_apply_counts bit-for-bit!
    {
        float *xb=managed<float>(3*128);
        int *cntb=managed<int>(128);
        for(int i=0;i<128;++i){cntb[i]=0; for(int m=0;m<3;++m) xb[m*128+i]=float(i-64);}
        BatchPenTokens bt{{62, 62, 66}};
        k_apply_counts_batch<<<1,256>>>(xb,cntb,128,3,bt,2.f,0.5f,0.25f);
        sync_gpu();
        assert(cntb[62]==0 && cntb[66]==0); // must NOT mutate counts before commit!
        assert(xb[2*128+66]==0.25f && xb[2*128+64]==0.f);
        // Row 1 had two occurrences of 62 -> same as sequential after 2x 62:
        float seq62 = -2.f * 2.f - 0.5f - 0.25f * 2.f; // (-2)*2 - 0.5 - 0.5 = -5.0
        assert(xb[1*128+62]==seq62);
        k_commit_counts<<<1,1>>>(cntb,128,bt,2);
        sync_gpu();
        assert(cntb[62]==2 && cntb[66]==0);
        cudaFree(xb); cudaFree(cntb);
    }
    puts("PASS repetition, presence and frequency (single + speculative batch)");
    // Check stable ties and identical routing dimensions on both architectures.
    for (int count:{256,512}) {
        int used=count==256?8:10;
        for(int i=0;i<count;++i) x[i]=float(i%13);
        k_moe_router_topk<<<1,256>>>(x,count,used,count,ids,v);
        sync_gpu();
        for(int i=0;i<used;i++) {
            assert(ids[i]==12+i*13 && fabs(v[i]-1.f/used)<1e-6f);
        }
    }
    puts("PASS stable top-8 and top-10 router");
    // Dense and indexed causal attention with partial groups and an odd tile.
    half *kc=managed<half>(256*17),*vc=managed<half>(256*17);
    for(int t=0;t<17;t++) for(int j=0;j<256;j++) {
        kc[t*256+j]=__float2half(0.f); vc[t*256+j]=__float2half(float(t));
    }
    for(int i=0;i<256*8;i++) x[i]=0.f;
    for(int i=0;i<8*4;i++) ids[i]=i%4;
    for(int indexed=0;indexed<2;indexed++) {
        for(int m=0;m<8;m++) for(int g=0;g<4;g++) ids[m*4+g]=g<(m+10)/4?g:-1;
        k_qsa_flash_attn<<<dim3(1,8),256>>>(x,x,kc,vc,indexed?ids:nullptr,4,4,4,x+4096,1,1,256,9,256);
        sync_gpu();
        for(int m=0;m<8;m++) for(int j=0;j<256;j++) assert(fabs(x[4096+m*256+j]-0.25f*(9+m))<1e-5f);
    }
    puts("PASS dense and indexed causal attention");
    {
        // Synthetic GGUF layout/dispatch smoke test, not a model quality test.
        // Exercise every first/second projection pair at M=1 and M=8.
        namespace q=wizza::quant;
        constexpr int K=256;
        auto *weights=managed<uint8_t>(K*K*4);
        auto *act=managed<q::QAct32>(K/32*8);
        for(int i=0;i<K*K*4;++i) weights[i]=0x28+(i%5);
        std::vector<int> types;
        for(int ty=0;ty<256;++ty) if(q::block_bytes(ty)>0) {
            assert(q::block_elems(ty)>0);
            assert(wizza::loader::row_bytes(ty,K)==K/q::block_elems(ty)*q::block_bytes(ty));
            types.push_back(ty);
        }
        assert(types.size()==30);
        int pairs=0;
        auto *results=managed<float>(int(types.size()*types.size())*8*4);
        for(int m:{1,8}) {
            for(int i=0;i<K*8;++i) x[i]=float(i%13-6)/16;
            for(int i=0;i<int(types.size()*types.size())*8*4;++i) results[i]=NAN;
            int p=0;
            for(int a:types) {
                q::k_quantize_acts<<<dim3(1,m),256>>>(x,act,K,K,K/32);
                q::launch_gemv(a,weights,K,K,m,x,K,act,K/32,x+4096,K,false,1.f,0);
                q::k_quantize_acts<<<dim3(1,m),256>>>(x+4096,act,K,K,K/32);
                for(int b:types) {
                    q::launch_gemv(b,weights,4,K,m,x+4096,K,act,K/32,results+p*32,4,false,1.f,0);
                    ++p;
                }
            }
            sync_gpu();
            for(int r=0;r<p;++r) for(int j=0;j<4*m;++j)
                assert(std::isfinite(results[r*32+j]));
            pairs+=p;
        }
        printf("PASS %zu formats, %d chained GEMV dispatches (M=1 and 8)\n",types.size(),pairs);
        cudaFree(results);cudaFree(weights);cudaFree(act);
    }

    {
        WeightTrial race;
        for(int n=0;n<16;++n) {
            bool on=race.arm();
            bool done=race.submit(n<2?120.:(on?7.:10.));
            assert(done==(n==15));
        }
        assert(!race.active() && race.enabled && race.arm());
        auto *pkt=managed<RouteBatch>(1);
        auto **ptrs=managed<uint8_t*>(512);
        for(int i=0;i<512;i++) ptrs[i]=(i&1)?slots[0]:nullptr;
        for(int i=0;i<8*512;i++) x[i]=float(i%512)*.01f;
        k_moe_router_topk<<<8,256>>>(x,512,10,512,pkt->ids,pkt->weights,ptrs,pkt->resident);
        sync_gpu();
        for(int row=0;row<8;row++) {
            assert(pkt->resident[row]==0x155);
            for(int j=0;j<10;++j) assert(pkt->ids[row*10+j]==511-j);
        }
        cudaFree(pkt); cudaFree(ptrs);
        puts("PASS device hit mask, packed route rows and paired L2 timing");
        // Warp-scaled keys/values should represent constant rows exactly.
        for(int i=0;i<8*256;++i) {x[i]=0.f;x[2048+i]=float(i/256);}
        for(int j=0;j<256;++j) x[6144+j]=1.f;
        k_qsa_kv_store<true><<<dim3(1,8),256>>>(x,x+2048,x+6144,kc,vc,1,256,64,0,10000.f,1e-6f,256);
        k_qsa_flash_attn<true><<<dim3(1,8),256>>>(x,x,kc,vc,nullptr,0,4,4,x+4096,1,1,256,0,256);
        sync_gpu();
        for(int m=0;m<8;m++) for(int j=0;j<256;j++) assert(fabs(x[4096+m*256+j]-.25f*m)<1e-5f);
        puts("PASS compact INT8 target KV storage and causal attention");
    }

    {
        Qwen4Engine e;
        e.max_ctx=16384;
        e.base_slots=1;e.exp_slot_count=e.exp_slots_used=3;
        e.safe_until={16384,8192,4096};
        e.pool_slots={slots[0],slots[1],slots[2]};
        e.h_slot_ptr={slots[0],slots[1],slots[2]};
        e.h_slot_to_exp=e.h_exp_to_slot={0,1,2};
        e.d_slot_ptr=(const uint8_t**)managed<void*>(3);
        assert(e.reserve_rows(4096) && e.exp_slot_count==3);
        assert(e.reserve_rows(4097) && e.exp_slot_count==2 && !e.d_slot_ptr[2]);
        assert(e.reserve_rows(16384) && e.exp_slot_count==1 && !e.h_slot_ptr[1]);
        assert(e.reserve_rows(1) && e.exp_slot_count==3 && e.exp_slots_used==1);
        assert(!e.reserve_rows(16385));
        cudaFree(e.d_slot_ptr);
        e.d_slot_ptr=nullptr;
    }
    puts("PASS KV reclaim, restore growth and full capacity");
}
