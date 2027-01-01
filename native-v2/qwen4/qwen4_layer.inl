    void attention_input(int l,int M,cudaStream_t st,float *d_H,float *d_h_in,float *d_hc_inj) {
        const auto &DL=dev_layers[l];
        const int H=desc.H, C=desc.hc_count, HC_DIM=H*C;
        auto quant_acts = [&](const float *x, int width, int stride) {
            quant::k_quantize_acts<<<dim3((width + 255) / 256, M), 256, 0, st>>>(x, d_act, width, stride, act_stride);
        };
        const quant::QAct32 *act_ptr = d_act;
        const bool pack=quant::has_fast_dp4a(DL.ty_hc_attn_down) || quant::has_fast_dp4a(DL.ty_hc_attn_inject);
        if(pack && M<=MAX_B && norm_packed[M]) {
            geometry::norm_pack(kernel_shape,M,st,d_H,DL.hc_attn_norm,d_hn,desc.rms_eps,d_act,act_stride);
        } else {
            geometry::norm(kernel_shape,M,st,d_H,DL.hc_attn_norm,d_hn,C,H,HC_DIM,desc.rms_eps);
            if(pack) quant_acts(d_hn, HC_DIM, HC_DIM);
        }
        if (!(fused_hc_down && core_v3::launch_hc_down_silu_inject(
                DL.ty_hc_attn_down, DL.hc_attn_down, DL.ty_hc_attn_inject, DL.hc_attn_inject,
                desc.hc_lowrank, C, HC_DIM, M, d_hn, act_ptr, act_stride, d_hc_down, d_hc_inj, st, staged_hc[M]))) {
            quant::launch_gemv(DL.ty_hc_attn_down, DL.hc_attn_down, desc.hc_lowrank, HC_DIM, M,
                               d_hn, HC_DIM, act_ptr, act_stride, d_hc_down, desc.hc_lowrank, false, 1.0f, st);
            quant::launch_gemv(DL.ty_hc_attn_inject, DL.hc_attn_inject, C, HC_DIM, M,
                               d_hn, HC_DIM, act_ptr, act_stride, d_hc_inj, C, false, 1.0f, st);
            k_scale_silu<<<dim3((desc.hc_lowrank + 255) / 256, M), 256, 0, st>>>(
                d_hc_down, desc.hc_lowrank, desc.hc_lowrank, 1.0f / float(C));
        }
        if (quant::has_fast_dp4a(DL.ty_hc_attn_up)) {
            quant_acts(d_hc_down, desc.hc_lowrank, desc.hc_lowrank);
        }
        bool attn_mixed = false;
        if (hc_fused && C == 4) {
            if (DL.ty_hc_attn_up == 30) {
                attn_mixed = runtime::hc_mix(M, DL.hc_attn_up, d_hc_down, d_hn, d_h_in, H, desc.hc_lowrank, st);
            } else if (DL.ty_hc_attn_up == 8) {
                attn_mixed = runtime::hc_mix_q8(M, DL.hc_attn_up, act_ptr, act_stride, d_hn, d_h_in, H, desc.hc_lowrank, st);
            }
        }
        if (!attn_mixed) {
            quant::launch_gemv(DL.ty_hc_attn_up, DL.hc_attn_up, HC_DIM, desc.hc_lowrank, M,
                           d_hc_down, desc.hc_lowrank, act_ptr, act_stride, d_hc_up, HC_DIM, false, 1.0f, st);
            k_hc_read_mix<<<dim3((H + 255) / 256, M), 256, 0, st>>>(d_hn, d_hc_up, d_h_in, H, C, HC_DIM, H);
        }
    }

    void qsa_prepare(int l,int M,QsaPosition origin,cudaStream_t st,float *d_h_in,
                     float *d_qsa_q,float *d_qsa_g,float *d_idx_q, bool allow_side = true) {
        const auto &DL=dev_layers[l];
        const int H=desc.H;
        const int q_stride=desc.attn_n_heads*desc.attn_head_d;
        const int kv_stride=desc.attn_n_kv*desc.attn_head_d;
        const int idx_q_stride=desc.idx_n_heads*desc.idx_head_d;
        const quant::QAct32 *act_ptr = d_act;
        int qi = desc.layer_to_qsa[l];
        int qg_rows = q_stride * 2;
        half *kc = d_qsa_k + size_t(qi) * max_ctx * kv_units;
        half *vc = d_qsa_v + size_t(qi) * max_ctx * kv_units;
        half *ck = d_idx_ck + size_t(qi) * (max_ctx / desc.idx_compress) * desc.idx_head_d;
        float *tl = d_idx_tail + size_t(qi) * desc.idx_compress * desc.idx_head_d;

        // SIDE_MIXER (Wizza Core v4): run K/V + Indexer projections, RoPE & KV store on `shared_lane`
        // concurrently with the heavy `attn_q` projection + Q RoPE on `st` (bitwise identical!).
        const bool side = allow_side && side_mixer && shared_lane.lane();
        cudaStream_t kv_st = st;
        if (side) {
            if (shared_lane.begin(st)) kv_st = shared_lane.lane();
            else { graph_fault = true; return; }
        }

        quant::launch_gemv(DL.ty_attn_q, DL.attn_q, qg_rows, H, M,
                           d_h_in, H, act_ptr, act_stride, d_qkv, qg_rows, false, 1.0f, st);
        k_qsa_q_norm_rope<<<dim3(desc.attn_n_heads, M), desc.attn_head_d, 0, st>>>(
            d_qkv, DL.attn_q_norm, d_qsa_q, d_qsa_g,
            desc.attn_n_heads, desc.attn_head_d, desc.rope_dim, origin, desc.rope_theta, desc.rms_eps, qg_rows, q_stride);

        quant::launch_gemv(DL.ty_attn_k, DL.attn_k, kv_stride, H, M,
                           d_h_in, H, act_ptr, act_stride, d_qsa_k_in, kv_stride, false, 1.0f, kv_st);
        quant::launch_gemv(DL.ty_attn_v, DL.attn_v, kv_stride, H, M,
                           d_h_in, H, act_ptr, act_stride, d_qsa_v_in, kv_stride, false, 1.0f, kv_st);
        if(compact_kv) k_qsa_kv_store<true><<<dim3(desc.attn_n_kv, M), desc.attn_head_d, 0, kv_st>>>(
            d_qsa_k_in, d_qsa_v_in, DL.attn_k_norm, kc, vc,
            desc.attn_n_kv, desc.attn_head_d, desc.rope_dim, origin, desc.rope_theta, desc.rms_eps, kv_stride);
        else k_qsa_kv_store<false><<<dim3(desc.attn_n_kv, M), desc.attn_head_d, 0, kv_st>>>(
            d_qsa_k_in, d_qsa_v_in, DL.attn_k_norm, kc, vc,
            desc.attn_n_kv, desc.attn_head_d, desc.rope_dim, origin, desc.rope_theta, desc.rms_eps, kv_stride);

        quant::launch_gemv(DL.ty_idx_q_proj, DL.idx_q_proj, idx_q_stride, H, M,
                           d_h_in, H, act_ptr, act_stride, d_idx_q, idx_q_stride, false, 1.0f, kv_st);
        k_qsa_idx_q_norm_rope<<<dim3(desc.idx_n_heads, M), desc.idx_head_d, 0, kv_st>>>(
            d_idx_q, DL.idx_q_norm, desc.idx_n_heads, desc.idx_head_d, desc.rope_dim, origin, desc.rope_theta, desc.rms_eps, idx_q_stride);

        quant::launch_gemv(DL.ty_idx_k_proj, DL.idx_k_proj, desc.idx_head_d, H, M,
                           d_h_in, H, act_ptr, act_stride, d_idx_k, desc.idx_head_d, false, 1.0f, kv_st);
        if (recording_verify && d_rep_idx_k) {
            cudaMemcpyAsync(d_rep_idx_k + size_t(qi) * MAX_B * desc.idx_head_d, d_idx_k,
                            size_t(M) * desc.idx_head_d * sizeof(float), cudaMemcpyDeviceToDevice, kv_st);
        }
        k_qsa_idx_k_compress<<<1, desc.idx_head_d, 0, kv_st>>>(
            d_idx_k, DL.idx_k_norm, tl, ck, desc.idx_head_d, desc.rope_dim,
            desc.idx_compress, origin, M, desc.rope_theta, desc.rms_eps, desc.idx_head_d);

        if (side && !shared_lane.finish(st)) { graph_fault = true; return; }
    }

    void qsa_attention(int l,int M,QsaPosition origin,int pos,bool captured,int bucket,int count_groups,
                       cudaStream_t st,float *d_qsa_q,float *d_qsa_g,float *d_idx_q,
                       float *d_idx_scores,int *d_idx_sel,float *d_qsa_o,int idx_max_g,
                       quant::QAct32 *o_act=nullptr,int o_act_stride=0) {
        const int q_stride=desc.attn_n_heads*desc.attn_head_d;
        const int idx_q_stride=desc.idx_n_heads*desc.idx_head_d;
        int qi=desc.layer_to_qsa[l];
        half *kc = d_qsa_k + size_t(qi) * max_ctx * kv_units;
        half *vc = d_qsa_v + size_t(qi) * max_ctx * kv_units;
        half *ck = d_idx_ck + size_t(qi) * (max_ctx / desc.idx_compress) * desc.idx_head_d;
        int *sel_ptr = nullptr;
        int n_sel = 0;
        if (pos + M > desc.idx_top_k) {
            int n_grp = captured ? bucket : count_groups;
            int grp_budget = desc.idx_top_k / desc.idx_compress;

            k_qsa_idx_score_groups<<<dim3(n_grp, M), desc.idx_head_d, 0, st>>>(
                d_idx_q, ck, d_idx_scores, desc.idx_n_heads, desc.idx_head_d, n_grp,
                origin, desc.idx_compress, idx_q_stride, idx_max_g);
            core_v3::k_qsa_radix_topk<<<M, 256, 0, st>>>(
                d_idx_scores, n_grp, grp_budget, idx_max_g, d_idx_sel, 512);
            sel_ptr = d_idx_sel;
            n_sel = grp_budget;
        }

        if(scan_scores && desc.attn_head_d==256 && desc.idx_compress==4 && desc.idx_top_k==2048) {
            const int heads=desc.attn_n_heads, kv=desc.attn_n_kv;
            // The LM head runs only after all layers. Reuse its output arena
            // in stream order, without shrinking the context or expert cache.
            int pitch=captured ? 2080 : ((std::min(2051,pos+M)+31)/32)*32;
            const int limit=(MAX_B*desc.vocab_size)/(pitch*heads);
            if(limit>=M || (limit>0 && !captured)) {
                auto run=[&](auto tag){
                    constexpr bool compact=decltype(tag)::value;
                    for(int off=0;off<M;off+=limit) {
                        int n=std::min(M-off,limit);
                        QsaPosition p(origin.offset+off,origin.current);
                        auto list=sel_ptr?sel_ptr+size_t(off)*512:nullptr;
                        panel_dot<compact><<<dim3(pitch/32,heads,n),256,0,st>>>(
                            d_qsa_q+off*q_stride,kc,list,n_sel,heads,kv,p,pitch,d_logits);
                        qsa_scan<compact><<<dim3(heads,n),256,0,st>>>(
                            d_logits,d_qsa_g+off*q_stride,pitch,vc,list,n_sel,d_qsa_o+off*q_stride,heads,kv,p,
                            o_act ? (o_act + size_t(off) * o_act_stride) : nullptr, o_act_stride);
                    }
                };
                if(compact_kv)run(std::true_type{});else run(std::false_type{});
                return;
            }
        }
        if(compact_kv) runtime::launch_pdl(k_qsa_flash_attn<true>, dim3(desc.attn_n_heads, M), desc.attn_head_d, 0, st,
            d_qsa_q, d_qsa_g, kc, vc, sel_ptr, n_sel, 512, desc.idx_compress,
            d_qsa_o, desc.attn_n_heads, desc.attn_n_kv, desc.attn_head_d, origin, q_stride, o_act, o_act_stride);
        else runtime::launch_pdl(k_qsa_flash_attn<false>, dim3(desc.attn_n_heads, M), desc.attn_head_d, 0, st,
            d_qsa_q, d_qsa_g, kc, vc, sel_ptr, n_sel, 512, desc.idx_compress,
            d_qsa_o, desc.attn_n_heads, desc.attn_n_kv, desc.attn_head_d, origin, q_stride, o_act, o_act_stride);

    }

    void qsa_prefill(int l,int count,runtime::WideRows &a,cudaStream_t st) {
        const int H=desc.H,J=desc.idx_n_heads*desc.idx_head_d,Q=desc.attn_n_heads*desc.attn_head_d;
        const auto &dl=dev_layers[l];
        for(int offset=0;offset<count;) {
            int n=std::min(count-offset,128);
            int start=pos+offset;
            // Preserve the original switch from full to indexed attention, even at an unaligned prefix.
            if(start<desc.idx_top_k && start+n>desc.idx_top_k)
                n=std::max(PREFILL_B,((desc.idx_top_k-start)/PREFILL_B)*PREFILL_B);
            for(int r=0;r<n;r+=PREFILL_B) {
                auto x=a.read+size_t(offset+r)*H;
                attention_input(l,PREFILL_B,st,a.state+size_t(offset+r)*H*desc.hc_count,x,
                                a.inject+size_t(offset+r)*desc.hc_count);
                quant::k_quantize_acts<<<dim3((H+255)/256,PREFILL_B),256,0,st>>>(x,d_act,H,H,act_stride);
                qsa_prepare(l,PREFILL_B,QsaPosition(start+r,nullptr),st,x,a.q+r*Q,a.g+r*Q,a.index+r*J);
            }
            int groups=(start+n)/desc.idx_compress;
            qsa_attention(l,n,QsaPosition(start,nullptr),start,false,0,groups,st,a.q,a.g,a.index,
                          a.scores,a.selected,a.attention,a.groups);
            for(int r=0;r<n;r+=PREFILL_B) {
                auto x=a.attention+r*Q;
                if(quant::has_fast_dp4a(dl.ty_attn_output))
                    quant::k_quantize_acts<<<dim3((Q+255)/256,PREFILL_B),256,0,st>>>(x,d_act,Q,Q,act_stride);
                quant::launch_gemv(dl.ty_attn_output,dl.attn_output,H,Q,PREFILL_B,x,Q,d_act,act_stride,
                                   a.qout+size_t(offset+r)*H,H,false,1.f,st);
            }
            offset+=n;
        }
    }

    void project_layer(int l,int M,bool captured,int bucket,int count_groups,QsaPosition origin,
                       cudaStream_t st,float *d_H,float *d_ple_emb,float *features,
                       const uint8_t *const *slots,int pos,runtime::WideRows *wide=nullptr,int row=0) {
        const auto &DL=dev_layers[l];
        const int H = desc.H;
        const int C = desc.hc_count;
        const int HC_DIM = C * H;
        const int conv_dim = 2 * desc.ssm_n_kh * desc.ssm_head_d + desc.ssm_inner;
        const int q_stride = desc.attn_n_heads * desc.attn_head_d;
        auto quant_acts = [&](const float *x, int width, int stride) {
            quant::k_quantize_acts<<<dim3((width + 255) / 256, M), 256, 0, st>>>(x, d_act, width, stride, act_stride);
        };
        const quant::QAct32 *act_ptr = d_act;
        // (A) PLE Injection on layer 1
        if (DL.has_ple) {
            if (quant::has_fast_dp4a(DL.ty_ple_key) || quant::has_fast_dp4a(DL.ty_ple_value)) {
                quant_acts(d_ple_emb, H, H);
            }
            quant::launch_gemv(DL.ty_ple_key, DL.ple_key, HC_DIM, H, M,
                               d_ple_emb, H, act_ptr, act_stride, d_ple_k, HC_DIM, false, 1.0f, st);
            quant::launch_gemv(DL.ty_ple_value, DL.ple_value, H, H, M,
                               d_ple_emb, H, act_ptr, act_stride, d_ple_v, H, false, 1.0f, st);
            geometry::norm(kernel_shape, M, st, d_ple_k, DL.ple_norm_key, d_ple_k, C, H, HC_DIM, desc.rms_eps);
            geometry::norm(kernel_shape, M, st, d_H, DL.ple_norm_query, d_ple_q, C, H, HC_DIM, desc.rms_eps);
            k_ple_cross_gate<<<dim3(C, M), 256, 0, st>>>(d_ple_k, d_ple_q, d_ple_v, d_ple_gv, H, C, HC_DIM, H);
            geometry::norm(kernel_shape, M, st, d_ple_gv, DL.ple_norm_conv, d_ple_gvn, C, H, HC_DIM, desc.rms_eps);
            if (recording_verify && d_rep_ple_gvn) {
                cudaMemcpyAsync(d_rep_ple_gvn, d_ple_gvn, size_t(M) * HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice, st);
            }
            k_ple_dilated_conv_add<<<(HC_DIM + 255) / 256, 256, 0, st>>>(
                d_H, d_ple_gv, d_ple_gvn, DL.ple_conv1d, d_ple_conv_hist, HC_DIM, M, HC_DIM);
        }

        // Capture DFlash2 target tap mode 1 (pre-layer 4-stream mean) if configured
        if (capture_taps && taps.kind == DraftTaps::PreMean && drafter.loaded && l < 64 && taps.slot[l] >= 0) {
            int slot = taps.slot[l];
            int tap_dim = static_cast<int>(drafter.tap_layers.size()) * H;
            k_hc_mean_streams<<<dim3((H + 255) / 256, M), 256, 0, st>>>(
                d_H, features + size_t(slot) * H, H, C, HC_DIM, tap_dim);
        }

        // (B) Attention Hyper-Connection Read-Mix (ZERO wasted quant_acts when BF16!)
        if(wide && wide->qsa) {
            cudaMemcpyAsync(d_h_in,wide->read+row*H,size_t(M)*H*4,cudaMemcpyDeviceToDevice,st);
            cudaMemcpyAsync(d_hc_inj,wide->inject+row*C,size_t(M)*C*4,cudaMemcpyDeviceToDevice,st);
        } else if (wide) {
            auto hn=wide->hn+row*HC_DIM;
            if(quant::has_fast_dp4a(DL.ty_hc_attn_inject)) quant_acts(hn,HC_DIM,HC_DIM);
            quant::launch_gemv(DL.ty_hc_attn_inject,DL.hc_attn_inject,C,HC_DIM,M,
                               hn,HC_DIM,act_ptr,act_stride,d_hc_inj,C,false,1.f,st);
            cudaMemcpyAsync(d_h_in,wide->read+row*H,size_t(M)*H*4,cudaMemcpyDeviceToDevice,st);
        } else {
            attention_input(l,M,st,d_H,d_h_in,d_hc_inj);
        }

        // Capture DFlash2 target tap mode 0 (block-input `d_h_in`)
        if (capture_taps && taps.kind == DraftTaps::BlockInput && drafter.loaded && l < 64 && taps.slot[l] >= 0) {
            int slot = taps.slot[l];
            int tap_dim = static_cast<int>(drafter.tap_layers.size()) * H;
            cudaMemcpy2DAsync(features + size_t(slot) * H, size_t(tap_dim) * sizeof(float),
                              d_h_in, size_t(H) * sizeof(float), size_t(H) * sizeof(float),
                              M, cudaMemcpyDeviceToDevice, st);
        }

        // (C) Token Mixing: GDN or QSA
        quant_acts(d_h_in, H, H);
        if (DL.is_gdn) {
            if(wide && wide->gdn) {
                cudaMemcpyAsync(d_sub_out,wide->gout+row*H,size_t(M)*H*4,cudaMemcpyDeviceToDevice,st);
            } else {
                int gi = desc.layer_to_gdn[l];
                // SIDE_MIXER (Wizza Core v4): overlap GDN gate/alpha/beta projections on `shared_lane`
                // while `attn_qkv` + `conv1d_silu` execute on `st` (disjoint buffers, bitwise identical!).
                const bool side = !wide && side_mixer && shared_lane.lane();
                cudaStream_t g_st = st;
                if (side) {
                    if (shared_lane.begin(st)) g_st = shared_lane.lane();
                    else { graph_fault = true; return; }
                }

                quant::launch_gemv(DL.ty_attn_qkv, DL.attn_qkv, conv_dim, H, M,
                                   d_h_in, H, act_ptr, act_stride, d_qkv, conv_dim, false, 1.0f, st);
                if (recording_verify && d_rep_gdn_qkv) {
                    cudaMemcpyAsync(d_rep_gdn_qkv + size_t(gi) * MAX_B * conv_dim, d_qkv,
                                    size_t(M) * conv_dim * sizeof(float), cudaMemcpyDeviceToDevice, st);
                }
                float *conv_hist = d_gdn_conv + size_t(gi) * 3 * conv_dim;
                k_gdn_conv1d_silu<<<(conv_dim + 255) / 256, 256, 0, st>>>(
                    d_qkv, DL.ssm_conv1d, conv_hist, conv_dim, M, conv_dim);

                quant::launch_gemv(DL.ty_attn_gate, DL.attn_gate, desc.ssm_inner, H, M,
                                   d_h_in, H, act_ptr, act_stride, d_z, desc.ssm_inner, false, 1.0f, g_st);
                quant::launch_gemv(DL.ty_ssm_alpha, DL.ssm_alpha, desc.ssm_n_vh, H, M,
                                   d_h_in, H, act_ptr, act_stride, d_alpha, desc.ssm_n_vh, false, 1.0f, g_st);
                quant::launch_gemv(DL.ty_ssm_beta, DL.ssm_beta, desc.ssm_n_vh, H, M,
                                   d_h_in, H, act_ptr, act_stride, d_beta, desc.ssm_n_vh, false, 1.0f, g_st);
                if (recording_verify && d_rep_gdn_qkv) {
                    cudaMemcpyAsync(d_rep_gdn_alpha + size_t(gi) * MAX_B * desc.ssm_n_vh, d_alpha,
                                    size_t(M) * desc.ssm_n_vh * sizeof(float), cudaMemcpyDeviceToDevice, g_st);
                    cudaMemcpyAsync(d_rep_gdn_beta + size_t(gi) * MAX_B * desc.ssm_n_vh, d_beta,
                                    size_t(M) * desc.ssm_n_vh * sizeof(float), cudaMemcpyDeviceToDevice, g_st);
                }
                if (side && !shared_lane.finish(st)) { graph_fault = true; return; }

                float *S_ptr = d_gdn_S + size_t(gi) * desc.ssm_n_vh * desc.ssm_head_d * desc.ssm_head_d;
                if(column_gdn && desc.ssm_head_d==128) {
                    auto dst=recording_verify ? d_bak_gdn_S+(S_ptr-d_gdn_S) : S_ptr;
                    gdn_columns<<<dim3(desc.ssm_n_vh,4),32,0,st>>>(d_qkv,d_alpha,d_beta,DL.ssm_a,DL.ssm_dt_bias,
                        S_ptr,dst,d_gdn_o,desc.ssm_n_kh,desc.ssm_n_vh,M,conv_dim);
                    gdn_gate<<<M*desc.ssm_n_vh,128,0,st>>>(d_gdn_o,d_z,DL.ssm_norm,desc.rms_eps);
                } else if (register_gdn) runtime::launch_pdl(k_gdn_recurrence_fused<true>, dim3(desc.ssm_n_vh), dim3(desc.ssm_head_d), 0, st,
                    d_qkv, d_z, d_alpha, d_beta, DL.ssm_a, DL.ssm_dt_bias, DL.ssm_norm,
                    recording_verify ? d_bak_gdn_S+(S_ptr-d_gdn_S) : S_ptr, d_gdn_o, desc.ssm_n_kh, desc.ssm_n_vh, desc.ssm_head_d, M,
                    conv_dim, desc.ssm_inner, desc.ssm_n_vh, desc.ssm_inner, desc.rms_eps, recording_verify ? S_ptr : nullptr, static_cast<const CommitWeights*>(nullptr));
                else runtime::launch_pdl(k_gdn_recurrence_fused<false>, dim3(desc.ssm_n_vh), dim3(desc.ssm_head_d), 0, st,
                    d_qkv, d_z, d_alpha, d_beta, DL.ssm_a, DL.ssm_dt_bias, DL.ssm_norm,
                    recording_verify ? d_bak_gdn_S+(S_ptr-d_gdn_S) : S_ptr, d_gdn_o, desc.ssm_n_kh, desc.ssm_n_vh, desc.ssm_head_d, M,
                    conv_dim, desc.ssm_inner, desc.ssm_n_vh, desc.ssm_inner, desc.rms_eps, recording_verify ? S_ptr : nullptr, static_cast<const CommitWeights*>(nullptr));

                if (quant::has_fast_dp4a(DL.ty_ssm_out)) {
                    quant_acts(d_gdn_o, desc.ssm_inner, desc.ssm_inner);
                }
                quant::launch_gemv(DL.ty_ssm_out, DL.ssm_out, H, desc.ssm_inner, M,
                                   d_gdn_o, desc.ssm_inner, act_ptr, act_stride, d_sub_out, H, false, 1.0f, st);
            }
        } else if(wide && wide->qsa) {
            cudaMemcpyAsync(d_sub_out,wide->qout+row*H,size_t(M)*H*4,cudaMemcpyDeviceToDevice,st);
        } else {
            const bool pack_qsa_o = quant::has_fast_dp4a(DL.ty_attn_output);
            qsa_prepare(l,M,origin,st,d_h_in,d_qsa_q,d_qsa_g,d_idx_q,!wide);
            qsa_attention(l,M,origin,pos,captured,bucket,count_groups,st,d_qsa_q,d_qsa_g,d_idx_q,
                          d_idx_scores,d_idx_sel,d_qsa_o,max_ctx/desc.idx_compress,
                          pack_qsa_o ? d_act : nullptr, act_stride);
            quant::launch_gemv(DL.ty_attn_output, DL.attn_output, H, q_stride, M,
                               d_qsa_o, q_stride, act_ptr, act_stride, d_sub_out, H, false, 1.0f, st);
        }

        const bool ffn_need_pack = quant::has_fast_dp4a(DL.ty_hc_ffn_down) || quant::has_fast_dp4a(DL.ty_hc_ffn_inject);
        bool ffn_packed = false;
        if (fused_residual && (H==2048 || H==2560)) {
            if (ffn_need_pack) {
                if(H==2048) runtime::launch_pdl(runtime::residual_norm<2048,true>, dim3(C,M), 256, 0, st,
                    d_H,d_sub_out,d_hc_inj,DL.hc_ffn_norm,d_hn,C,desc.rms_eps,d_act,act_stride);
                else runtime::launch_pdl(runtime::residual_norm<2560,true>, dim3(C,M), 256, 0, st,
                    d_H,d_sub_out,d_hc_inj,DL.hc_ffn_norm,d_hn,C,desc.rms_eps,d_act,act_stride);
                ffn_packed = true;
            } else {
                if(H==2048) runtime::launch_pdl(runtime::residual_norm<2048,false>, dim3(C,M), 256, 0, st,
                    d_H,d_sub_out,d_hc_inj,DL.hc_ffn_norm,d_hn,C,desc.rms_eps, static_cast<quant::QAct32*>(nullptr), 0);
                else runtime::launch_pdl(runtime::residual_norm<2560,false>, dim3(C,M), 256, 0, st,
                    d_H,d_sub_out,d_hc_inj,DL.hc_ffn_norm,d_hn,C,desc.rms_eps, static_cast<quant::QAct32*>(nullptr), 0);
            }
        } else {
            // (D) Inject Attention Output into 4 HC Streams
            k_hc_write_inject<<<dim3((HC_DIM + 255) / 256, M), 256, 0, st>>>(
                d_H, d_sub_out, d_hc_inj, H, C, HC_DIM, H, C);
            // (E) FFN Hyper-Connection Read-Mix (ZERO wasted quant_acts when BF16!)
            geometry::norm(kernel_shape, M, st, d_H, DL.hc_ffn_norm, d_hn, C, H, HC_DIM, desc.rms_eps);
        }
        if (ffn_need_pack && !ffn_packed) {
            quant_acts(d_hn, HC_DIM, HC_DIM);
        }
        if (!(fused_hc_down && core_v3::launch_hc_down_silu_inject(
                DL.ty_hc_ffn_down, DL.hc_ffn_down, DL.ty_hc_ffn_inject, DL.hc_ffn_inject,
                desc.hc_lowrank, C, HC_DIM, M, d_hn, act_ptr, act_stride, d_hc_down, d_hc_inj, st, staged_hc[M]))) {
            quant::launch_gemv(DL.ty_hc_ffn_down, DL.hc_ffn_down, desc.hc_lowrank, HC_DIM, M,
                               d_hn, HC_DIM, act_ptr, act_stride, d_hc_down, desc.hc_lowrank, false, 1.0f, st);
            quant::launch_gemv(DL.ty_hc_ffn_inject, DL.hc_ffn_inject, C, HC_DIM, M,
                               d_hn, HC_DIM, act_ptr, act_stride, d_hc_inj, C, false, 1.0f, st);
            k_scale_silu<<<dim3((desc.hc_lowrank + 255) / 256, M), 256, 0, st>>>(
                d_hc_down, desc.hc_lowrank, desc.hc_lowrank, 1.0f / float(C));
        }
        if (quant::has_fast_dp4a(DL.ty_hc_ffn_up)) {
            quant_acts(d_hc_down, desc.hc_lowrank, desc.hc_lowrank);
        }
        bool ffn_mixed = false;
        if (hc_fused && C == 4) {
            if (DL.ty_hc_ffn_up == 30) {
                ffn_mixed = runtime::hc_mix(M, DL.hc_ffn_up, d_hc_down, d_hn, d_h_in, H, desc.hc_lowrank, st);
            } else if (DL.ty_hc_ffn_up == 8) {
                ffn_mixed = runtime::hc_mix_q8(M, DL.hc_ffn_up, act_ptr, act_stride, d_hn, d_h_in, H, desc.hc_lowrank, st);
            }
        }
        if (!ffn_mixed) {
            quant::launch_gemv(DL.ty_hc_ffn_up, DL.hc_ffn_up, HC_DIM, desc.hc_lowrank, M,
                           d_hc_down, desc.hc_lowrank, act_ptr, act_stride, d_hc_up, HC_DIM, false, 1.0f, st);
            k_hc_read_mix<<<dim3((H + 255) / 256, M), 256, 0, st>>>(d_hn, d_hc_up, d_h_in, H, C, HC_DIM, H);
        }

        // (F) Sparse MoE: Router + Shared Expert + Zero-Stall CPU/GPU Overlapped Routed Experts!
        if (quant::has_fast_dp4a(DL.ty_ffn_gate_inp)) {
            quant_acts(d_h_in, H, H);
        }
        quant::launch_gemv(DL.ty_ffn_gate_inp, DL.ffn_gate_inp, desc.n_experts, H, M,
                           d_h_in, H, act_ptr, act_stride, d_router_logits, desc.n_experts, false, 1.0f, st);
        geometry::route(kernel_shape, M, st, d_router_logits, desc.n_experts, desc.n_used, desc.n_experts, d_router_ids, d_router_wts,
            slots,device_routes->resident);
    }

    void shared_expert(int l,int M,int H,cudaStream_t st, bool prepared=false, int scratch_start=0) {
        const auto &DL=dev_layers[l];
        auto quant_acts = [&](const float *x, int width, int stride) {
            quant::k_quantize_acts<<<dim3((width + 255) / 256, M), 256, 0, st>>>(x, d_act, width, stride, act_stride);
        };
        const quant::QAct32 *act_ptr = d_act;
        // Quantize `d_h_in` ONCE for Shared Expert & GPU Hit Routed Experts!
        if(!prepared) quant_acts(d_h_in, H, H);
        auto scratch=d_act_ffn+size_t(scratch_start)*act_stride;
        // Shared Expert runs on GPU IMMEDIATELY while transfer stream completes D2H!
        if (DL.ty_ffn_gate_shexp == DL.ty_ffn_up_shexp &&
            quant::launch_gemv_dual_swiglu(DL.ty_ffn_gate_shexp, DL.ffn_gate_shexp, DL.ffn_up_shexp,
                                           desc.sh_ffn, H, M, act_ptr, act_stride, d_sh_gate, desc.sh_ffn, st)) {
        } else {
            quant::launch_gemv(DL.ty_ffn_gate_shexp, DL.ffn_gate_shexp, desc.sh_ffn, H, M,
                               d_h_in, H, act_ptr, act_stride, d_sh_gate, desc.sh_ffn, false, 1.0f, st);
            quant::launch_gemv(DL.ty_ffn_up_shexp, DL.ffn_up_shexp, desc.sh_ffn, H, M,
                               d_h_in, H, act_ptr, act_stride, d_sh_up, desc.sh_ffn, false, 1.0f, st);
            k_swiglu_mul<<<dim3((desc.sh_ffn + 255) / 256, M), 256, 0, st>>>(d_sh_gate, d_sh_up, d_sh_gate, desc.sh_ffn, desc.sh_ffn);
        }
        quant::k_quantize_acts<<<dim3((desc.sh_ffn + 255) / 256, M), 256, 0, st>>>(d_sh_gate, scratch, desc.sh_ffn, desc.sh_ffn, act_stride);
        quant::launch_gemv(DL.ty_ffn_down_shexp, DL.ffn_down_shexp, H, desc.sh_ffn, M,
                           d_sh_gate, desc.sh_ffn, scratch, act_stride, d_sh_out, H, false, 1.0f, st);

    }

    void routed_hits(int l,int M,int H,cudaStream_t st,const uint8_t *const *layer_d_slots) {
        const auto &DL=dev_layers[l];
        const int count=M*desc.n_used;
        const bool fork=shared_lane.lane() && M>1;
        if(!quant::has_fast_dp4a(DL.ty_ffn_gate_inp))
            quant::k_quantize_acts<<<dim3((H+255)/256,M),256,0,st>>>(d_h_in,d_act,H,H,act_stride);
        if(fork && !shared_lane.begin(st)) {graph_fault=true;return;}
        auto shared_st=fork?shared_lane.lane():st;
        shared_expert(l,M,H,shared_st,true,fork?count:0);
        k_compute_shexp_gate_scalar<<<M,256,0,shared_st>>>(
            d_h_in,DL.ffn_gate_inp_shexp,d_sh_gate_s,H,H,DL.ty_ffn_gate_inp_shexp);
        geometry::group(kernel_shape,st,d_router_ids,d_router_wts,layer_d_slots,d_gpu_hits,desc.n_used,count);
        launch_moe_batch_hits_gate_up_swiglu(DL.gate_ty,d_gpu_hits,count,DL.off_u,
            d_act,act_stride,d_exp_gate,desc.moe_ffn,H,st);
        k_moe_batch_hits_quant_mid<<<dim3((desc.moe_ffn+255)/256,count),256,0,st>>>(
            d_exp_gate,d_act_ffn,desc.moe_ffn,act_stride,count,d_gpu_hits);
        if(fork && !shared_lane.finish(st)) {graph_fault=true;return;}
        if(expert_panels && M>=3 && desc.moe_ffn<=512 && H%4==0 &&
           size_t(count)*H<=size_t(MAX_B)*desc.vocab_size &&
           launch_expert_panels(DL.down_ty,d_gpu_hits,count,DL.off_d,d_act_ffn,act_stride,
                                nullptr,nullptr,d_logits,H,desc.moe_ffn,M,st)) {
            runtime::ordered_expert_sum<<<(H+127)/128,128,0,st>>>(
                d_gpu_hits,count,d_logits,d_sh_out,d_sh_gate_s,d_sub_out,H,M);
            return;
        }
        launch_moe_batch_hits_down_add_shexp(DL.down_ty,d_gpu_hits,count,DL.off_d,
            d_act_ffn,act_stride,d_sh_out,d_sh_gate_s,d_sub_out,H,desc.moe_ffn,M,st);
    }
