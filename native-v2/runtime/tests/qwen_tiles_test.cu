// Build with nvcc -std=c++17 -arch=native -O3 qwen_tiles_test.cu
#include "../../qwen4/qwen4_kernels.cuh"
#include "../../qwen4/qwen4_gdn_tiles.cuh"
#include "../../qwen4/qwen4_qsa_scan.cuh"
#include "../src/kernels/layer_weights.cuh"
#include "../src/kernels/route_segments.cuh"
#include "../src/kernels/hc_gate_mix.cuh"
#include "../src/loader/hc_upload.cuh"
#include "../src/memory/expert_victims.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <cstring>
#include <vector>
using namespace wizza;
using namespace wizza::qwen4;
static void check(cudaError_t e) {
    if(e!=cudaSuccess) { fprintf(stderr,"%s\n",cudaGetErrorString(e)); exit(2); }
}
template<class T> struct Buffer {
    T *p;
    explicit Buffer(int n) {
        check(cudaMalloc(&p,size_t(n)*sizeof(T)));
        std::mt19937 rng(5824+n);
        std::uniform_real_distribution<float> dist(-0.25f,0.25f);
        std::vector<T> host(n);
        for(auto &x:host) x=T(dist(rng));
        check(cudaMemcpy(p,host.data(),sizeof(T)*n,cudaMemcpyHostToDevice));
    }
    std::vector<T> get(int n) {
        std::vector<T> x(n);
        check(cudaMemcpy(x.data(),p,sizeof(T)*n,cudaMemcpyDeviceToHost));
        return x;
    }
    ~Buffer(){ cudaFree(p); }
};
// Verify clipped expert tiles and permutation-invariant FP32 reduction.
// Groups straddle a wave boundary, with one empty expert between them.
static void test_route_segments() {
    constexpr int rows=67, used=3, width=128, count=rows*used, cap=64;
    Buffer<int> offsets(5), inverse(count), mask(count), cursors(4), ntiles(1);
    Buffer<float> weight(count), values(cap*width), result(rows*width);
    std::vector<int> e(count);
    std::vector<float> w(count), x(cap*width), zero(rows*width);
    int off[]={0,rows,rows,2*rows,3*rows};
    for(int r=0;r<rows;++r) {
        e[3*r]=3; e[3*r+1]=0; e[3*r+2]=2;
        w[3*r]=r+1.f; w[3*r+1]=1.e10f; w[3*r+2]=-1.e10f;
    }
    auto put=[](void* dst,const void* src,size_t bytes) {
        check(cudaMemcpy(dst,src,bytes,cudaMemcpyHostToDevice));
    };
    put(offsets.p,off,sizeof(off));
    put(cursors.p,off,sizeof(int)*4);
    put(inverse.p,e.data(),count*sizeof(int));
    put(weight.p,w.data(),count*sizeof(float));
    put(result.p,zero.data(),width*rows*sizeof(float));
    runtime::index_routes<<<1,256>>>(inverse.p,cursors.p,mask.p,count,used);
    auto inv=inverse.get(count), order=mask.get(count);
    for(int i=0;i<count;++i) {
        assert(inv[i]>=off[e[i]] && inv[i]<off[e[i]+1]);
        assert(order[inv[i]]==i/used);
    }
    runtime::MoeTile *tiles=nullptr;
    check(cudaMalloc(&tiles,8*sizeof(*tiles)));
    for(int skip=0;skip<count+cap;skip+=cap) {
        runtime::plan_segment<<<1,1>>>(offsets.p,0,4,skip,cap,tiles,ntiles.p);
        int n=ntiles.get(1)[0], total=0;
        assert(n>=0 && n<=8);
        runtime::MoeTile host[8]{};
        check(cudaMemcpy(host,tiles,sizeof(host),cudaMemcpyDeviceToHost));
        for(int j=0;j<n;++j) {
            assert(host[j].row_start==skip+total && host[j].mid_start==total);
            total+=host[j].rows;
        }
        assert(total==std::min(cap,std::max(0,count-skip)));
        std::fill(x.begin(),x.end(),1.f);
        put(values.p,x.data(),x.size()*sizeof(float));
        runtime::fold_segment<<<(rows+3)/4,128>>>(offsets.p,0,4,skip,cap,
            inverse.p,weight.p,used,rows,width,values.p,result.p);
    }
    check(cudaFree(tiles));
    auto y=result.get(rows*width);
    for(int i=0;i<rows*width;++i) assert(y[i]==1.f+i/width);
    puts("[PASS] Empty expert, inverse route map, clipped segments, fixed FP32 order");
}

int main(){
    test_route_segments();
    runtime::Victims v;
    v.add(0,1,true);v.add(1,7,false);v.add(2,3,false);v.ready();
    assert(v.admit(8,false)==2);
    assert(v.admit(7,false)==-1);
    assert(v.admit(4,true)==0);
    assert(v.admit(10,false)==1);
    assert(v.admit(99,true)==-1);
    runtime::SpanArena s{nullptr,32};
    assert(!s.get<float>(9) && !s.get<float>(1));
    constexpr int H=4,K=2,D=128,I=H*D,P=2*K*D+I,S=I*D;
    for(int m:{1,8,128}) {
        Buffer<float> q(P*m),z(I*m),alpha(H*m),beta(H*m),a(H),bias(H),norm(D);
        Buffer<float> init(S),old(S),now(S),o(I*m),y(I*m);
        std::vector<float> decay(H,-0.4f);
        check(cudaMemcpy(a.p,decay.data(),H*sizeof(float),cudaMemcpyHostToDevice));
        for(int r=0;r<m;r+=8){
            int n=std::min(8,m-r);
            k_gdn_recurrence_fused<true><<<H,D>>>(q.p+r*P,z.p+r*I,alpha.p+r*H,beta.p+r*H,
                a.p,bias.p,norm.p,old.p,o.p+r*I,K,H,D,n,P,I,H,I,1e-6f,r?nullptr:init.p);
        }
        gdn_columns<<<dim3(H,4),32>>>(q.p,alpha.p,beta.p,a.p,bias.p,init.p,now.p,y.p,K,H,m,P);
        gdn_gate<<<m*H,D>>>(y.p,z.p,norm.p,1e-6f);
        Buffer<float> fast_s(S), fast_y(I*m);
        gdn_columns_fast<<<dim3(H,4),128>>>(q.p,alpha.p,beta.p,a.p,bias.p,init.p,fast_s.p,fast_y.p,K,H,m,P);
        gdn_gate<<<m*H,D>>>(fast_y.p,z.p,norm.p,1e-6f);
        check(cudaDeviceSynchronize());
        auto x1=old.get(S),x2=now.get(S),v1=o.get(m*I),v2=y.get(m*I);
        auto xf=fast_s.get(S),vf=fast_y.get(m*I);
        float ds=0, dv=0;
        for(size_t i=0;i<xf.size();++i) ds=std::max(ds,fabsf(x1[i]-xf[i]));
        for(size_t i=0;i<vf.size();++i) dv=std::max(dv,fabsf(v1[i]-vf[i]));
        printf("GDN %d rows: state %d, output %d | fast max_ds=%.3e max_dv=%.3e\n",m,int(x1==x2),int(v1==v2),ds,dv);
        if(x1!=x2 || v1!=v2 || ds>1e-5f || dv>1e-5f) return 3;
    }

    // Test GPU BF16 -> Q8_0 quantizer + fused hc_gate_mix_q8 parity!
    {
        constexpr int MH=256, MC=4, MR=256, MM=8;
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<uint16_t> h_bf16(MC * MH * MR);
        for (auto &w : h_bf16) {
            float fv = dist(rng);
            uint32_t u; memcpy(&u, &fv, 4);
            w = uint16_t(u >> 16);
        }
        uint16_t *d_bf16 = nullptr; uint8_t *d_q8 = nullptr; int *d_bad = nullptr;
        size_t n_blk = size_t(MC * MH * MR) / 32u;
        check(cudaMalloc(&d_bf16, h_bf16.size() * 2));
        check(cudaMalloc(&d_q8, n_blk * 34u));
        check(cudaMalloc(&d_bad, sizeof(int)));
        check(cudaMemset(d_bad, 0, sizeof(int)));
        check(cudaMemcpy(d_bf16, h_bf16.data(), h_bf16.size() * 2, cudaMemcpyHostToDevice));
        runtime::k_bf16_to_q8_0<<<unsigned((n_blk + 3) / 4), 128>>>(d_bf16, d_q8, n_blk, d_bad);
        check(cudaDeviceSynchronize());
        int h_bad = 0;
        check(cudaMemcpy(&h_bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost));
        assert(h_bad == 0);

        Buffer<float> x_down(MM * MR), hn(MM * MC * MH), up_ref(MM * MC * MH), out_ref(MM * MH), out_fused(MM * MH);
        quant::QAct32 *d_act = nullptr;
        int act_stride = MR / 32;
        check(cudaMalloc(&d_act, MM * act_stride * sizeof(quant::QAct32)));
        quant::k_quantize_acts<<<dim3((MR + 255) / 256, MM), 256>>>(x_down.p, d_act, MR, MR, act_stride);
        quant::launch_gemv(8, d_q8, MC * MH, MR, MM, x_down.p, MR, d_act, act_stride, up_ref.p, MC * MH, false, 1.0f, 0);
        k_hc_read_mix<<<dim3((MH + 255) / 256, MM), 256>>>(hn.p, up_ref.p, out_ref.p, MH, MC, MC * MH, MH);
        bool ok_mix = runtime::hc_mix_q8(MM, d_q8, d_act, act_stride, hn.p, out_fused.p, MH, MR, 0);
        assert(ok_mix);
        check(cudaDeviceSynchronize());
        auto r1 = out_ref.get(MM * MH), r2 = out_fused.get(MM * MH);
        float max_d = 0.0f;
        for (size_t i = 0; i < r1.size(); ++i) max_d = std::max(max_d, fabsf(r1[i] - r2[i]));
        printf("hc_mix_q8 M=%d H=%d K=%d: max_diff=%.3e\n", MM, MH, MR, max_d);
        assert(max_d < 1e-5f);
        cudaFree(d_act); cudaFree(d_bf16); cudaFree(d_q8); cudaFree(d_bad);
    }

    int major=0;
    check(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,0));
    if(major>=8) {
        // 1. Original identity test
        {
            constexpr int R=128,C=64;
            Buffer<float> src(R*C),out(R*C);
            Buffer<__nv_bfloat16> mat(C*C),tmp(R*C);
            std::vector<__nv_bfloat16> eye(C*C,__float2bfloat16(0.f));
            for(int i=0;i<C;++i) eye[i*(C+1)]=__float2bfloat16(1.f);
            check(cudaMemcpy(mat.p,eye.data(),C*C*2,cudaMemcpyHostToDevice));
            runtime::prefill_projection(src.p,mat.p,out.p,tmp.p,R,C,C,0);
            check(cudaDeviceSynchronize());
            auto a=src.get(R*C),b=out.get(R*C);
            for(int i=0;i<R*C;++i) if(__bfloat162float(__float2bfloat16(a[i]))!=b[i]) return 4;
        }
        // 2. Non-64-aligned M=100, N=192, K=128 SMEM-tiled GEMM accuracy test!
        {
            constexpr int TM = 100, TN = 192, TK = 128;
            Buffer<float> src(TM * TK), out(TM * TN);
            Buffer<__nv_bfloat16> w(TN * TK), tmp(TM * TK);
            runtime::prefill_projection(src.p, w.p, out.p, tmp.p, TM, TN, TK, 0);
            check(cudaDeviceSynchronize());
            auto ha = src.get(TM * TK), hc = out.get(TM * TN);
            auto hw = w.get(TN * TK);
            float max_d = 0.0f;
            for (int r = 0; r < TM; ++r) {
                for (int c = 0; c < TN; ++c) {
                    float ref = 0.0f;
                    for (int k = 0; k < TK; ++k) {
                        ref += __bfloat162float(__float2bfloat16(ha[r * TK + k])) * __bfloat162float(hw[c * TK + k]);
                    }
                    max_d = std::max(max_d, fabsf(ref - hc[r * TN + c]));
                }
            }
            printf("k_gemm_bf16_tiled (%dx%dx%d): max_diff=%.3e\n", TM, TN, TK, max_d);
            assert(max_d < 1e-4f);
        }
        // 3. All 9 fast BF16 dequantizers bit-exact match vs universal dev_coeff!
        {
            std::mt19937 rng(999);
            const int types[] = {8, 12, 13, 14, 23, 22, 16, 17, 29, 42};
            for (int ty : types) {
                int be = quant::block_elems(ty), bb = quant::block_bytes(ty);
                size_t n_elems = 2048;
                size_t n_blks = n_elems / size_t(be);
                std::vector<uint8_t> raw(n_blks * size_t(bb));
                for (size_t i = 0; i < raw.size(); ++i) raw[i] = uint8_t(rng() & 0xFFu);
                // Avoid NaN/Inf FP16 scales in random bytes!
                for (size_t b = 0; b < n_blks; ++b) {
                    uint8_t *p = raw.data() + b * size_t(bb);
                    uint16_t h1 = __half_as_ushort(__float2half(0.05f));
                    uint16_t h2 = __half_as_ushort(__float2half(0.03f));
                    if (ty == 14) { memcpy(p + 208, &h1, 2); }
                    else if (ty == 29) { p[49] = (p[49] & 0x0Fu) | 0x00u; p[51] = (p[51] & 0x0Fu) | 0x20u; p[53] = (p[53] & 0x0Fu) | 0xC0u; p[55] = (p[55] & 0x0Fu) | 0x30u; }
                    else { memcpy(p, &h1, 2); if (ty == 12 || ty == 13) memcpy(p + 2, &h2, 2); }
                }
                uint8_t *d_src = nullptr; __nv_bfloat16 *d_fast = nullptr, *d_ref = nullptr;
                check(cudaMalloc(&d_src, raw.size()));
                check(cudaMalloc(&d_fast, n_elems * 2));
                check(cudaMalloc(&d_ref, n_elems * 2));
                check(cudaMemcpy(d_src, raw.data(), raw.size(), cudaMemcpyHostToDevice));
                runtime::dequant_to_bf16(ty, d_src, d_fast, n_elems, 0);
                runtime::unpack_bf16<<<unsigned((n_elems + 255) / 256), 256>>>(ty, d_src, d_ref, n_elems, be, bb);
                check(cudaDeviceSynchronize());
                std::vector<uint16_t> hf(n_elems), hr(n_elems);
                check(cudaMemcpy(hf.data(), d_fast, n_elems * 2, cudaMemcpyDeviceToHost));
                check(cudaMemcpy(hr.data(), d_ref, n_elems * 2, cudaMemcpyDeviceToHost));
                int diffs = 0;
                for (size_t i = 0; i < n_elems; ++i) if (hf[i] != hr[i]) ++diffs;
                printf("dequant_to_bf16 ty=%2d: bit_diffs=%d\n", ty, diffs);
                assert(diffs == 0);
                // Process experts 1 .. 2 in a four-expert wave. Empty plans
                // must preserve every canary. Check inter-expert indexing.
                runtime::MoeTile *plan=nullptr;
                check(cudaMalloc(&plan,2*sizeof(*plan)));
                runtime::MoeTile entries[2]={{1,0,0,2},{2,2,2,4}};
                check(cudaMemcpy(plan,entries,sizeof(entries),cudaMemcpyHostToDevice));
                Buffer<int> used(1);
                for(int n : {0,2}) {
                    check(cudaMemset(d_fast,0xa5,n_elems*2));
                    check(cudaMemcpy(used.p,&n,sizeof(n),cudaMemcpyHostToDevice));
                    assert(runtime::dequant_wave(ty,d_src,d_fast,n_elems,0,plan,used.p,n_elems/4));
                    check(cudaMemcpy(hf.data(),d_fast,n_elems*2,cudaMemcpyDeviceToHost));
                    for(size_t j=0;j<n_elems;j++)
                        assert(hf[j]==((n && j>=n_elems/4 && j<3*n_elems/4)?hr[j]:uint16_t(0xa5a5)));
                }
                check(cudaFree(plan));
                cudaFree(d_src); cudaFree(d_fast); cudaFree(d_ref);
            }
        }
        // 4. QSA Tiled BF16 Indexer + Tensor-Core GQA Causal & Sparse FlashAttention (FP16 & INT8 KV!)
        {
            constexpr int QM = 40, NH = 16, NKV = 2, QD = 256, QPOS0 = 64, NSEQ = 128;
            constexpr int IH = 4, ID = 128, NGRP = 140;
            // 4a. Indexer tiled vs reference
            Buffer<float> iq(QM * IH * ID), sc_ref(QM * NGRP), sc_tc(QM * NGRP);
            std::mt19937 rng(2026);
            std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
            std::vector<half> h_ck(NGRP * ID);
            for (auto &x : h_ck) x = __float2half(dist(rng));
            half *d_ck = nullptr;
            check(cudaMalloc(&d_ck, h_ck.size() * sizeof(half)));
            check(cudaMemcpy(d_ck, h_ck.data(), h_ck.size() * sizeof(half), cudaMemcpyHostToDevice));
            QsaPosition ipos(QPOS0 * 4 + 100);
            k_qsa_idx_score_groups<<<dim3(NGRP, QM), ID>>>(iq.p, d_ck, sc_ref.p, IH, ID, NGRP, ipos, 4, IH * ID, NGRP);
            k_qsa_idx_score_tiled<<<dim3((NGRP + 63) / 64, (QM + 15) / 16), 128>>>(iq.p, d_ck, sc_tc.p, IH, QM, NGRP, ipos, 4, IH * ID, NGRP);
            check(cudaDeviceSynchronize());
            auto r_sc = sc_ref.get(QM * NGRP), t_sc = sc_tc.get(QM * NGRP);
            float max_isc = 0.0f;
            for (size_t i = 0; i < r_sc.size(); ++i) {
                if (r_sc[i] < -1e20f && t_sc[i] < -1e20f) continue;
                max_isc = std::max(max_isc, fabsf(r_sc[i] - t_sc[i]));
            }
            printf("k_qsa_idx_score_tiled: max_diff=%.3e\n", max_isc);
            assert(max_isc < 2e-2f);
            cudaFree(d_ck);

            // 4b. Causal & Sparse FlashAttention-2 TC vs reference (both FP16 and CompactKV!)
            Buffer<float> q(QM * NH * QD), g(QM * NH * QD), o_ref(QM * NH * QD), o_tc(QM * NH * QD);
            std::vector<half> hk(NSEQ * NKV * QD), hv(NSEQ * NKV * QD);
            for (auto &x : hk) x = __float2half(dist(rng));
            for (auto &x : hv) x = __float2half(dist(rng));
            half *dk = nullptr, *dv = nullptr;
            check(cudaMalloc(&dk, hk.size() * sizeof(half)));
            check(cudaMalloc(&dv, hv.size() * sizeof(half)));
            check(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(half), cudaMemcpyHostToDevice));
            check(cudaMemcpy(dv, hv.data(), hv.size() * sizeof(half), cudaMemcpyHostToDevice));
            // CompactKV buffers
            size_t c_units = size_t(NSEQ) * NKV * (QD / 32) * sizeof(CompactKV);
            half *dkc = nullptr, *dvc = nullptr;
            check(cudaMalloc(&dkc, c_units));
            check(cudaMalloc(&dvc, c_units));
            Buffer<float> kf(NSEQ * NKV * QD), vf(NSEQ * NKV * QD), kn(QD);
            k_qsa_kv_store<true><<<dim3(NKV, NSEQ), QD>>>(kf.p, vf.p, kn.p, dkc, dvc, NKV, QD, 64, QsaPosition(0), 1000000.f, 1e-6f, NKV * QD);

            // Causal FP16
            QsaPosition cpos(QPOS0);
            k_qsa_flash_attn<false><<<dim3(NH, QM), QD>>>(q.p, g.p, dk, dv, nullptr, 0, 512, 4, o_ref.p, NH, NKV, QD, cpos, NH * QD);
            k_qsa_flash_causal_tc<false><<<dim3((QM * (NH / NKV) + 31) / 32, NKV), 256>>>(q.p, g.p, dk, dv, o_tc.p, QM, NH, NKV, cpos, NH * QD);
            check(cudaDeviceSynchronize());
            auto r1 = o_ref.get(QM * NH * QD), t1 = o_tc.get(QM * NH * QD);
            float d_cf16 = 0.0f;
            for (size_t i = 0; i < r1.size(); ++i) d_cf16 = std::max(d_cf16, fabsf(r1[i] - t1[i]));

            // Causal INT8 CompactKV
            k_qsa_flash_attn<true><<<dim3(NH, QM), QD>>>(q.p, g.p, dkc, dvc, nullptr, 0, 512, 4, o_ref.p, NH, NKV, QD, cpos, NH * QD);
            k_qsa_flash_causal_tc<true><<<dim3((QM * (NH / NKV) + 31) / 32, NKV), 256>>>(q.p, g.p, dkc, dvc, o_tc.p, QM, NH, NKV, cpos, NH * QD);
            check(cudaDeviceSynchronize());
            auto r2 = o_ref.get(QM * NH * QD), t2 = o_tc.get(QM * NH * QD);
            float d_ci8 = 0.0f;
            for (size_t i = 0; i < r2.size(); ++i) d_ci8 = std::max(d_ci8, fabsf(r2[i] - t2[i]));

            // Sparse FP16 & INT8 (n_sel_groups = 12)
            constexpr int NSEL = 12;
            std::vector<int> h_sel(QM * 512, 0);
            for (int m = 0; m < QM; ++m)
                for (int s = 0; s < NSEL; ++s) h_sel[m * 512 + s] = (m + s * 3) % (QPOS0 / 4);
            int *d_sel = nullptr;
            check(cudaMalloc(&d_sel, h_sel.size() * sizeof(int)));
            check(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int), cudaMemcpyHostToDevice));

            k_qsa_flash_attn<false><<<dim3(NH, QM), QD>>>(q.p, g.p, dk, dv, d_sel, NSEL, 512, 4, o_ref.p, NH, NKV, QD, cpos, NH * QD);
            k_qsa_flash_sparse_tc<false><<<dim3(QM, NKV, 1), 128>>>(q.p, g.p, dk, dv, d_sel, NSEL, 512, 4, o_tc.p, NH, NKV, cpos, NH * QD);
            check(cudaDeviceSynchronize());
            auto r3 = o_ref.get(QM * NH * QD), t3 = o_tc.get(QM * NH * QD);
            float d_sf16 = 0.0f;
            for (size_t i = 0; i < r3.size(); ++i) d_sf16 = std::max(d_sf16, fabsf(r3[i] - t3[i]));

            k_qsa_flash_attn<true><<<dim3(NH, QM), QD>>>(q.p, g.p, dkc, dvc, d_sel, NSEL, 512, 4, o_ref.p, NH, NKV, QD, cpos, NH * QD);
            k_qsa_flash_sparse_tc<true><<<dim3(QM, NKV, 1), 128>>>(q.p, g.p, dkc, dvc, d_sel, NSEL, 512, 4, o_tc.p, NH, NKV, cpos, NH * QD);
            check(cudaDeviceSynchronize());
            auto r4 = o_ref.get(QM * NH * QD), t4 = o_tc.get(QM * NH * QD);
            float d_si8 = 0.0f;
            for (size_t i = 0; i < r4.size(); ++i) d_si8 = std::max(d_si8, fabsf(r4[i] - t4[i]));

            printf("QSA Flash TC max_diff: causal_f16=%.3e causal_i8=%.3e sparse_f16=%.3e sparse_i8=%.3e\n",
                   d_cf16, d_ci8, d_sf16, d_si8);
            assert(d_cf16 < 5e-3f && d_ci8 < 5e-3f && d_sf16 < 5e-3f && d_si8 < 5e-3f);
            cudaFree(dk); cudaFree(dv); cudaFree(dkc); cudaFree(dvc); cudaFree(d_sel);
        }
    }
    puts("OK");
}
