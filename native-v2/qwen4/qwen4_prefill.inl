    // Layer-major prompt processing with:
    //   - Full-Layer Tensor-Core Projections + Tiled Dense Phase (`chunk` up to 16384 in ~2.8 GiB!)
    //   - High-Occupancy Cooperative `gdn_columns_fast` (0 local-memory spill!)
    //   - Tensor-Core GQA FlashAttention-2 (`k_qsa_flash_causal_tc` + `k_qsa_flash_sparse_tc`) + Tiled BF16 Indexer
    //   - Universal Grouped Tensor-Core MoE (Qwen4 256E/512 & Flash Next 512E/1024, all 31 quants)
    //   - Dedicated Background Multi-Thread Wave PCIe Streamer (4 ping-pong GPU wave slots + 4x8MiB WC pinned ring)
    //   - Post-Prefill Hot-Expert Cache Warming
    int prefill_wide(const int *ids, int count) {
        const char *env = getenv("WIZZA_Q4_PREFILL_ROWS");
        int major = 0;
        const bool sm80 = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_ord) == cudaSuccess && major >= 8);
        // When the model is cold and the prompt is long enough to amortize
        // the wide workspace, dispatch staged grouped kernels even below 384.
        // Never discard a warmed expert pool to service a short follow-up.
        const char *short_env=getenv("WIZZA_Q4_SHORT_TC");
        const int original=(desc.n_layers>=48)?256:384;
        const bool short_tc=sm80 && !pos && (!short_env ? exp_slots_used==0 : atoi(short_env)>0);
        const int min_prompt=short_tc ? 127 : original;
        int width = env ? std::min(24576, atoi(env)) : (sm80 ? 24576 : 0);
        if (width < 64 || count <= min_prompt || !fixed_pool_bytes || peer_end > peer_begin ||
            verify_pending || recording_verify || desc.n_used > 10) return 0;
        width = std::min(width, count - 1) & ~3;
        if (width < 64) return 0;

        const int H = desc.H, C = desc.hc_count, D = C * H, E = desc.n_experts, R = desc.hc_lowrank;
        const int U = desc.n_used, Fm = desc.moe_ffn, Sh = desc.sh_ffn;
        const int T = drafter.loaded ? int(drafter.tap_layers.size()) : 0;
        const size_t hist_size = size_t(E) * desc.n_layers;
        const int V = desc.ssm_n_vh, K = desc.ssm_n_kh, F = desc.ssm_inner, B = 2 * K * desc.ssm_head_d + F;
        const int Q = desc.attn_n_heads * desc.attn_head_d;
        const int KV = desc.attn_n_kv * desc.attn_head_d;
        const int J = desc.idx_n_heads * desc.idx_head_d;
        const int idx_d = desc.idx_head_d;
        const int target_batch_e = std::min(E, E >= 512 ? 16 : 32);

        const char *tc_env = getenv("WIZZA_Q4_PREFILL_TC");
        const bool tc = sm80 && (!tc_env || atoi(tc_env) != 0) && !(D % 32) && !(R % 32) && R <= D && !(H % 32);

        size_t largest = 0, largest_wave = 0;
        bool all_full_tc = tc && (Fm % 16 == 0) && (E % 16 == 0) && (Sh % 16 == 0) &&
                           (size_t(U) * size_t(Fm) >= size_t(Sh)) &&
                           (size_t(64) * size_t(U) * size_t(H) >= size_t(128) * size_t(Q));
        for (const auto &d : dev_layers) {
            if (!d.host_gate_base || !d.host_up_base || !d.host_down_base) return 0;
            size_t g_all = size_t(E) * d.gate_exp_bytes;
            size_t u_all = size_t(E) * d.up_exp_bytes;
            size_t d_all = size_t(E) * d.down_exp_bytes;
            size_t slab_b = mem::align_up(mem::align_up(g_all, 256) + u_all, 256) + d_all;
            size_t inter_b = size_t(E) * mem::align_up(d.total_exp_bytes, 256);
            largest = std::max(largest, std::max(mem::align_up(slab_b, 256), inter_b));

            size_t gw = size_t(target_batch_e) * d.gate_exp_bytes;
            size_t uw = size_t(target_batch_e) * d.up_exp_bytes;
            size_t dw = size_t(target_batch_e) * d.down_exp_bytes;
            size_t wb = mem::align_up(mem::align_up(gw, 256) + uw, 256) + dw;
            largest_wave = std::max(largest_wave, mem::align_up(wb, 256));

            bool layer_tc = runtime::can_project(d.ty_hc_attn_down, R, D) &&
                            runtime::can_project(d.ty_hc_attn_up, D, R) &&
                            runtime::can_project(d.ty_hc_ffn_down, R, D) &&
                            runtime::can_project(d.ty_hc_ffn_up, D, R) &&
                            runtime::can_project(d.ty_ffn_gate_inp, E, H) &&
                            runtime::can_project(d.ty_ffn_gate_shexp, Sh, H) &&
                            runtime::can_project(d.ty_ffn_up_shexp, Sh, H) &&
                            runtime::can_project(d.ty_ffn_down_shexp, H, Sh) &&
                            runtime::can_project(d.gate_ty, Fm, H) &&
                            runtime::can_project(d.up_ty, Fm, H) &&
                            runtime::can_project(d.down_ty, H, Fm);
            if (d.has_ple) {
                layer_tc = layer_tc && runtime::can_project(d.ty_ple_key, D, H) &&
                           runtime::can_project(d.ty_ple_value, H, H);
            }
            if (d.is_gdn) {
                layer_tc = layer_tc && (desc.ssm_head_d == 128) && (F == 128 * V) &&
                           runtime::can_project(d.ty_attn_qkv, B, H) &&
                           runtime::can_project(d.ty_attn_gate, F, H) &&
                           runtime::can_project(d.ty_ssm_out, H, F) &&
                           runtime::can_project(d.ty_ssm_alpha, V, H) &&
                           runtime::can_project(d.ty_ssm_beta, V, H);
            } else {
                layer_tc = layer_tc && (desc.idx_top_k / desc.idx_compress <= 512) &&
                           runtime::can_project(d.ty_attn_q, Q * 2, H) &&
                           runtime::can_project(d.ty_attn_k, KV, H) &&
                           runtime::can_project(d.ty_attn_v, KV, H) &&
                           runtime::can_project(d.ty_idx_q_proj, J, H) &&
                           runtime::can_project(d.ty_idx_k_proj, idx_d, H) &&
                           runtime::can_project(d.ty_attn_output, H, Q);
            }
            if (!layer_tc) all_full_tc = false;
            if (!all_full_tc && (d.gate_ty != d.up_ty || !quant::has_fast_dp4a(d.gate_ty) || !quant::has_fast_dp4a(d.down_ty))) {
                return 0;
            }
        }
        const char *gtc_env = getenv("WIZZA_Q4_GROUPED_TC");
        if (gtc_env && atoi(gtc_env) == 0) all_full_tc = false;
        if (!all_full_tc) width = (width / 64) * 64;
        if (width < 64) return 0;

        const char *input_mode=getenv("WIZZA_Q4_INDEXED_PREFILL");
        const bool indexed = !input_mode || atoi(input_mode) != 0;
        runtime::WideRows a;
        runtime::SpanArena arena{d_exp_pool_base, fixed_pool_bytes};
        while (!a.bind(arena, width, H, C, R, T, E, desc.n_layers, largest, tc, B, F, V,
                       Q, J, (pos + count) / desc.idx_compress,
                       KV, idx_d, Sh, Fm, U, all_full_tc, all_full_tc ? largest_wave : 0,indexed)) {
            width = (width > 4096) ? ((width - 512) / 64 * 64) : (width / 128 * 64);
            if (width < 64) {
                if (all_full_tc) {
                    all_full_tc = false;
                    width = std::min(env ? std::min(8192, atoi(env)) : 2048, count - 1) / 64 * 64;
                    arena.offset = 0;
                    continue;
                }
                return 0;
            }
            arena.offset = 0;
        }
        const bool use_full_tc = all_full_tc && a.grouped_tc && a.n_wave_slots >= 2;

        if(indexed && use_full_tc)
            logger.logf("INFO","Indexed BF16 gate/up rows=%d scratch avoided %.2f MiB",
                        width,double(width)*U*H*sizeof(__nv_bfloat16)/1048576.);
        PromptBins bins{};
        const char *bin_flag = getenv("WIZZA_Q4_BINS");
        bool grouped = !use_full_tc && (!bin_flag || atoi(bin_flag)) && E <= 512 && U == 8 &&
                       Fm == 512 && H % 32 == 0 && bins.bind(arena, H, C, Fm, 8, E);

        if (use_full_tc && !dma_registered && !ensure_pf_ring()) return 0;
        if (layer_pte_warmed.size() != size_t(desc.n_layers)) {
            layer_pte_warmed.assign(desc.n_layers, ram_all_experts_warm ? 1 : 0);
        }

        std::vector<float> x(size_t(width) * H), p(size_t(width) * H);
        std::vector<unsigned> hist(hist_size);
        streams.sync_all();
        const int total_wide = all_full_tc ? ((count - 1) & ~3) : (((count - 1) / 64) * 64);
        if (upload_failed || !reserve_rows(pos + total_wide)) return -1;
        auto st = streams.compute;
        auto tx = streams.transfer;
        capture_taps = drafter.loaded;
        int done = 0;

        cudaEvent_t wave_ready_ev[runtime::WideRows::MAX_WAVE_SLOTS] = {};
        cudaEvent_t wave_done_ev[runtime::WideRows::MAX_WAVE_SLOTS] = {};
        for (int i = 0; i < runtime::WideRows::MAX_WAVE_SLOTS; ++i) {
            cudaEventCreateWithFlags(&wave_ready_ev[i], cudaEventDisableTiming);
            cudaEventCreateWithFlags(&wave_done_ev[i], cudaEventDisableTiming);
        }
        const bool pf_prof = getenv("WIZZA_Q4_PREFILL_PROFILE") && atoi(getenv("WIZZA_Q4_PREFILL_PROFILE")) != 0;
        const bool pf_detail = pf_prof && getenv("WIZZA_Q4_PF_DETAIL") && atoi(getenv("WIZZA_Q4_PF_DETAIL")) != 0;
        double prof_dma_ms = 0, prof_hc_ms = 0, prof_gdn_ms = 0, prof_qsa_ms = 0, prof_shexp_ms = 0, prof_moe_ms = 0;
        double prof_warm_ms = 0, prof_host_wait_ms = 0, prof_bg_dma_ms = 0, prof_embed_ms = 0;
        double dt_gdn_proj = 0, dt_gdn_conv = 0, dt_gdn_wy = 0, dt_gdn_out = 0;
        double dt_qsa_idx = 0, dt_qsa_topk = 0, dt_qsa_attn = 0, dt_qsa_out = 0;
        double dt_moe_gu = 0, dt_moe_dn = 0;
        cudaEvent_t ev_d[4] = {};
        if (pf_detail) for (int k = 0; k < 4; ++k) cudaEventCreate(&ev_d[k]);
        auto dtime = [&](cudaEvent_t a_ev, cudaEvent_t b_ev, double &acc) {
            float ms = 0; cudaEventElapsedTime(&ms, a_ev, b_ev); acc += ms;
        };
        cudaEvent_t pe[64][6] = {};
        if (pf_prof) {
            for (int l = 0; l < desc.n_layers && l < 64; ++l)
                for (int k = 0; k < 6; ++k) cudaEventCreate(&pe[l][k]);
        }

        const char *tile_setting=getenv("WIZZA_Q4_TILE_CACHE");
    const bool cache_tiles=!tile_setting || atoi(tile_setting);
    const char *order_setting=getenv("WIZZA_Q4_ORDERED");
    const bool ordered=order_setting && atoi(order_setting) && (H%128==0);
    const char *span_env = getenv("WIZZA_Q4_WAVE_SPAN");
    const bool span_convert = !span_env || atoi(span_env) != 0;
    const bool parallel_idx=!getenv("WIZZA_Q4_GROUP_INDEX") || atoi(getenv("WIZZA_Q4_GROUP_INDEX"));
    auto run_qsa_tc = [&](int l, int m, bool defer_hc_write) {
            const auto &dl = dev_layers[l];
            const int qi = desc.layer_to_qsa[l];
            half *kc = d_qsa_k + size_t(qi) * max_ctx * kv_units;
            half *vc = d_qsa_v + size_t(qi) * max_ctx * kv_units;
            half *ck = d_idx_ck + size_t(qi) * (max_ctx / desc.idx_compress) * idx_d;
            float *tl = d_idx_tail + size_t(qi) * desc.idx_compress * idx_d;
            const int gqa = desc.attn_n_heads / desc.attn_n_kv;
            // Core v5: Convert `a.read[m, H]` to FP16 ONCE into `a.low` & run 94.5-TFLOPS FP16 TC dense projections!
            const bool use_f16_dense = sm80 && ((H & 31) == 0) && ((Q & 31) == 0) && ((KV & 31) == 0);
            if (use_f16_dense) {
                runtime::k_f32_to_f16<<<unsigned(((size_t(m) * H + 3u) / 4u + 255u) / 256u), 256, 0, st>>>(
                    a.read, reinterpret_cast<__half *>(a.low), size_t(m) * H);
            } else {
                runtime::convert_bf16<<<((m * H + 3) / 4 + 255) / 256, 256, 0, st>>>(a.read, a.low, m * H);
            }
            runtime::LayerMatrix tiles[] = {
                {dl.ty_attn_q, dl.attn_q, Q * 2, H},
                {dl.ty_attn_k, dl.attn_k, KV, H},
                {dl.ty_attn_v, dl.attn_v, KV, H},
                {dl.ty_idx_q_proj, dl.idx_q_proj, J, H},
                {dl.ty_idx_k_proj, dl.idx_k_proj, idx_d, H},
                {dl.ty_attn_output, dl.attn_output, H, Q},
            };
            if (cache_tiles && m > a.qsa_tile) {
                if (use_f16_dense) runtime::stage_layer_f16(tiles, a.weights, a.weight_cap_elems, st);
                else               runtime::stage_layer(tiles, a.weights, a.weight_cap_elems, st);
            }
            for (int offset = 0; offset < m;) {
                int n = std::min(m - offset, a.qsa_tile);
                int start = pos + offset;
                if (start < desc.idx_top_k && start + n > desc.idx_top_k) {
                    n = std::max(PREFILL_B, ((desc.idx_top_k - start) / PREFILL_B) * PREFILL_B);
                }
                if (use_f16_dense) {
                    const __half *x_tile = reinterpret_cast<const __half *>(a.low) + size_t(offset) * H;
                    tiles[0].run_f16(x_tile, a.qsa_qg, a.weights, n, st);
                    tiles[1].run_f16(x_tile, a.qsa_k_in, a.weights, n, st);
                    tiles[2].run_f16(x_tile, a.qsa_v_in, a.weights, n, st);
                    tiles[3].run_f16(x_tile, a.index, a.weights, n, st);
                    tiles[4].run_f16(x_tile, a.qsa_idx_k, a.weights, n, st);
                } else {
                    const __nv_bfloat16 *x_tile = a.low + size_t(offset) * H;
                    tiles[0].run(x_tile, a.qsa_qg, a.weights, n, st);
                    tiles[1].run(x_tile, a.qsa_k_in, a.weights, n, st);
                    tiles[2].run(x_tile, a.qsa_v_in, a.weights, n, st);
                    tiles[3].run(x_tile, a.index, a.weights, n, st);
                    tiles[4].run(x_tile, a.qsa_idx_k, a.weights, n, st);
                }

                QsaPosition origin(start, nullptr);
                k_qsa_q_norm_rope<<<dim3(desc.attn_n_heads, n), desc.attn_head_d, 0, st>>>(
                    a.qsa_qg, dl.attn_q_norm, a.q, a.g,
                    desc.attn_n_heads, desc.attn_head_d, desc.rope_dim, origin, desc.rope_theta, desc.rms_eps, Q * 2, Q);
                if (compact_kv) {
                    k_qsa_kv_store<true><<<dim3(desc.attn_n_kv, n), desc.attn_head_d, 0, st>>>(
                        a.qsa_k_in, a.qsa_v_in, dl.attn_k_norm, kc, vc,
                        desc.attn_n_kv, desc.attn_head_d, desc.rope_dim, origin, desc.rope_theta, desc.rms_eps, KV);
                } else {
                    k_qsa_kv_store<false><<<dim3(desc.attn_n_kv, n), desc.attn_head_d, 0, st>>>(
                        a.qsa_k_in, a.qsa_v_in, dl.attn_k_norm, kc, vc,
                        desc.attn_n_kv, desc.attn_head_d, desc.rope_dim, origin, desc.rope_theta, desc.rms_eps, KV);
                }
                k_qsa_idx_q_norm_rope<<<dim3(desc.idx_n_heads, n), idx_d, 0, st>>>(
                    a.index, dl.idx_q_norm, desc.idx_n_heads, idx_d, desc.rope_dim, origin, desc.rope_theta, desc.rms_eps, J);
                if(parallel_idx && idx_d==128 && desc.idx_compress==4 && !(start&3) && !(n&3)) {
                    runtime::compress_groups4<<<n/4,128,0,st>>>(
                        a.qsa_idx_k,dl.idx_k_norm,tl,ck,start/4,idx_d,desc.rms_eps,
                        GroupRotation{int(desc.rope_dim),float(desc.rope_theta)});
                } else k_qsa_idx_k_compress<<<1, idx_d, 0, st>>>(
                    a.qsa_idx_k, dl.idx_k_norm, tl, ck, idx_d, desc.rope_dim,
                    desc.idx_compress, origin, n, desc.rope_theta, desc.rms_eps, idx_d);

                int groups = (start + n) / desc.idx_compress;
                const bool fast_qsa = sm80 && desc.attn_head_d == 256 && desc.idx_head_d == 128 &&
                                      desc.idx_compress == 4 && !(start < desc.idx_top_k && start + n > desc.idx_top_k);
                if (fast_qsa) {
                    if (pf_detail) { cudaEventRecord(ev_d[0], st); }
                    if (start + n <= desc.idx_top_k) {
                        if (compact_kv) {
                            k_qsa_flash_causal_tc<true><<<dim3((n * gqa + 31) / 32, desc.attn_n_kv), 256, 0, st>>>(
                                a.q, a.g, kc, vc, a.attention, n, desc.attn_n_heads, desc.attn_n_kv, origin, Q);
                        } else {
                            k_qsa_flash_causal_tc<false><<<dim3((n * gqa + 31) / 32, desc.attn_n_kv), 256, 0, st>>>(
                                a.q, a.g, kc, vc, a.attention, n, desc.attn_n_heads, desc.attn_n_kv, origin, Q);
                        }
                        if (pf_detail) { cudaEventRecord(ev_d[1], st); cudaEventSynchronize(ev_d[1]); dtime(ev_d[0], ev_d[1], dt_qsa_attn); }
                    } else {
                        const int grp_budget = desc.idx_top_k / desc.idx_compress;
                        k_qsa_idx_score_tiled<<<dim3((groups + 63) / 64, (n + 15) / 16), 128, 0, st>>>(
                            a.index, ck, a.scores, desc.idx_n_heads, n, groups, origin, desc.idx_compress, J, a.groups);
                        if (pf_detail) cudaEventRecord(ev_d[1], st);
                        core_v3::k_qsa_radix_topk<<<n, 256, 0, st>>>(
                            a.scores, groups, grp_budget, a.groups, a.selected, 512);
                        if (pf_detail) cudaEventRecord(ev_d[2], st);
                        if (compact_kv) {
                            if (desc.idx_compress == 4 && gqa <= 8) {
                                k_qsa_flash_sparse_tc_compact_r4<<<dim3(n, desc.attn_n_kv, 1), 128, 0, st>>>(
                                    a.q, a.g, kc, vc, a.selected, grp_budget, 512,
                                    a.attention, desc.attn_n_heads, desc.attn_n_kv, origin, Q);
                            } else if (desc.idx_compress == 4 && gqa <= 12) {
                                // Wave C: exact 12-head CTA (`16.3 KB` SMEM -> 6 CTAs/SM, 1x CompactKV load, -24.1% latency!)
                                k_qsa_flash_sparse_tc_compact_r4_g12<<<dim3(n, desc.attn_n_kv, 1), 128, 0, st>>>(
                                    a.q, a.g, kc, vc, a.selected, grp_budget, 512,
                                    a.attention, desc.attn_n_heads, desc.attn_n_kv, origin, Q);
                            } else if (desc.idx_compress == 4) {
                                // gqa > 12: keep 16 heads/CTA to load CompactKV ONCE + Ratio4 shifts!
                                k_qsa_flash_sparse_tc<true, true><<<dim3(n, desc.attn_n_kv, (gqa + 15) / 16), 128, 0, st>>>(
                                    a.q, a.g, kc, vc, a.selected, grp_budget, 512, 4,
                                    a.attention, desc.attn_n_heads, desc.attn_n_kv, origin, Q);
                            } else {
                                k_qsa_flash_sparse_tc<true, false><<<dim3(n, desc.attn_n_kv, (gqa + 15) / 16), 128, 0, st>>>(
                                    a.q, a.g, kc, vc, a.selected, grp_budget, 512, desc.idx_compress,
                                    a.attention, desc.attn_n_heads, desc.attn_n_kv, origin, Q);
                            }
                        } else {
                            k_qsa_flash_sparse_tc<false><<<dim3(n, desc.attn_n_kv, (gqa + 15) / 16), 128, 0, st>>>(
                                a.q, a.g, kc, vc, a.selected, grp_budget, 512, desc.idx_compress,
                                a.attention, desc.attn_n_heads, desc.attn_n_kv, origin, Q);
                        }
                        if (pf_detail) {
                            cudaEventRecord(ev_d[3], st); cudaEventSynchronize(ev_d[3]);
                            dtime(ev_d[0], ev_d[1], dt_qsa_idx);
                            dtime(ev_d[1], ev_d[2], dt_qsa_topk);
                            dtime(ev_d[2], ev_d[3], dt_qsa_attn);
                        }
                    }
                } else {
                    qsa_attention(l, n, origin, start, false, 0, groups, st,
                                  a.q, a.g, a.index, a.scores, a.selected, a.attention, a.groups);
                }
                if (pf_detail) cudaEventRecord(ev_d[0], st);
                // `a.qsa_qg` is dead after `k_qsa_q_norm_rope` and holds `qsa_tile*2Q` floats (`4x` `qsa_tile*Q` FP16/BF16)!
                // When defer_hc_write is true, write directly to `a.moe_acc + offset*H` and fuse write-inject into `hc_ffn`!
                float *qsa_dst = defer_hc_write ? (a.moe_acc + size_t(offset) * H) : a.qout;
                if (use_f16_dense) {
                    tiles[5].run_float_f16(a.attention, qsa_dst, reinterpret_cast<__half *>(a.qsa_qg), a.weights, n, st);
                } else {
                    tiles[5].run_float(a.attention, qsa_dst, reinterpret_cast<__nv_bfloat16 *>(a.qsa_qg), a.weights, n, st);
                }
                if (!defer_hc_write) {
                    k_hc_write_inject<<<dim3((D + 255) / 256, n), 256, 0, st>>>(
                        a.state + size_t(offset) * D, a.qout, a.inject + size_t(offset) * C, H, C, D, H, C);
                }
                if (pf_detail) { cudaEventRecord(ev_d[1], st); cudaEventSynchronize(ev_d[1]); dtime(ev_d[0], ev_d[1], dt_qsa_out); }
                offset += n;
            }
        };

        auto run = [&]() -> bool {
            if (cudaMemsetAsync(a.hist, 0, hist_size * sizeof(unsigned), st) != cudaSuccess) return false;
            const int align_mask = use_full_tc ? ~3 : ~63;
            const int min_chunk = use_full_tc ? 32 : 64;
            while (((count - done - 1) & align_mask) >= min_chunk) {
                int m = std::min(width, (count - done - 1) & align_mask);

                if (use_full_tc) {
                    const int S = a.n_wave_slots;
                    const int mt = a.mt;
                    const int tot_r = m * U;
                    std::atomic<int64_t> ready_seq{-1};
                    std::atomic<int64_t> done_seq{-1};
                    std::atomic<bool> dma_abort{false};
                    double chunk_bg_ms = 0.0;

                    // Launch dedicated background wave PCIe streamer IMMEDIATELY (overlaps even `embed_rows`!).
                    // Wave C defaults:
                    //   - Warm PTEs use 1T WC memcpy (`19.57 GB/s` vs `11.05 GB/s` 8T parallel_copy, zero L3 thrash!).
                    //   - Do NOT throttle `dma_thread` with THREAD_MODE_BACKGROUND_BEGIN (it sits on prefill's critical path!).
                    const char *par_env = getenv("WIZZA_Q4_PF_PAR_COPY");
                    const bool pf_par_warm = par_env && atoi(par_env) != 0;
                    const char *bg_env = getenv("WIZZA_Q4_PF_BG_PRIO");
                    const bool pf_skip_bg_prio = !bg_env || atoi(bg_env) == 0;
                    std::thread dma_thread([&]() {
                        if (!pf_skip_bg_prio) runtime::WorkerPlacement::set_background_io_priority();
                        auto t_bg0 = pf_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        if (cudaSetDevice(device_ord) != cudaSuccess) {
                            dma_abort.store(true, std::memory_order_release);
                            return;
                        }
                        int64_t wseq = 0;
                        int ring_cur = 0;
                        auto copy_part = [&](uint8_t *dst_gpu, const uint8_t *src_host, size_t nbytes, bool pte_warm) -> bool {
                            if (dma_registered) {
                                return cudaMemcpyAsync(dst_gpu, src_host, nbytes, cudaMemcpyHostToDevice, tx) == cudaSuccess;
                            }
                            size_t off = 0;
                            while (off < nbytes) {
                                size_t len = std::min(PF_RING_CHUNK, nbytes - off);
                                int r = (ring_cur++) & (PF_RING_SLOTS - 1);
                                if (cudaEventSynchronize(pf_ring_done[r]) != cudaSuccess) return false;
                                // Cold NVMe pages (model > RAM) or explicit parallel warm mode: multi-thread copy!
                                if ((!pte_warm || pf_par_warm) && len >= (1u << 20)) {
                                    cpu_moe.parallel_copy(h_pf_ring[r], src_host + off, len);
                                } else {
                                    memcpy(h_pf_ring[r], src_host + off, len);
                                }
                                if (cudaMemcpyAsync(dst_gpu + off, h_pf_ring[r], len, cudaMemcpyHostToDevice, tx) != cudaSuccess ||
                                    cudaEventRecord(pf_ring_done[r], tx) != cudaSuccess) return false;
                                off += len;
                            }
                            return true;
                        };
                        for (int l = 0; l < desc.n_layers && !dma_abort.load(std::memory_order_acquire); ++l) {
                            const auto &d = dev_layers[l];
                            const bool pte_warm = (layer_pte_warmed[l] != 0);
                            if (!d.dma_ok && !pte_warm && l + 2 < desc.n_layers && !layer_pte_warmed[l + 2]) {
                                const auto &dp = dev_layers[l + 2];
                                if (!dp.dma_ok) {
                                    hint_ram(dp.host_gate_base, size_t(E) * dp.gate_exp_bytes);
                                    hint_ram(dp.host_up_base, size_t(E) * dp.up_exp_bytes);
                                    hint_ram(dp.host_down_base, size_t(E) * dp.down_exp_bytes);
                                }
                            }
                            for (int e0 = 0; e0 < E && !dma_abort.load(std::memory_order_acquire); e0 += a.batch_e, ++wseq) {
                                const int slot = int(wseq % S);
                                const int be_cnt = std::min(a.batch_e, E - e0);
                                if (wseq >= S) {
                                    while (done_seq.load(std::memory_order_acquire) < wseq - S) {
                                        if (dma_abort.load(std::memory_order_acquire)) return;
                                        std::this_thread::yield();
                                    }
                                    if (cudaStreamWaitEvent(tx, wave_done_ev[slot], 0) != cudaSuccess) {
                                        dma_abort.store(true, std::memory_order_release);
                                        return;
                                    }
                                }
                                const size_t gb = size_t(be_cnt) * d.gate_exp_bytes;
                                const size_t ub = size_t(be_cnt) * d.up_exp_bytes;
                                const size_t db = size_t(be_cnt) * d.down_exp_bytes;
                                const size_t off_u = mem::align_up(gb, 256);
                                const size_t off_d = mem::align_up(off_u + ub, 256);
                                uint8_t *dst = a.wave_buf[slot];
                                bool ok_w = false;
                                if (d.dma_ok) {
                                    void *dsts[3] = {dst, dst + off_u, dst + off_d};
                                    const void *srcs[3] = {
                                        d.host_gate_base + size_t(e0) * d.gate_exp_bytes,
                                        d.host_up_base   + size_t(e0) * d.up_exp_bytes,
                                        d.host_down_base + size_t(e0) * d.down_exp_bytes
                                    };
                                    const size_t lens[3] = {gb, ub, db};
                                    ok_w = (wizza::transport::copy_blobs_batched(dsts, srcs, lens, 3, tx) == cudaSuccess) &&
                                           (cudaEventRecord(wave_ready_ev[slot], tx) == cudaSuccess);
                                } else if (!h_ram_gate.empty()) {
                                    // Partial non-VRAM RAM copy: stream RAM-resident experts from `experts_in_ram`
                                    // via WriteCombined pinned ring, avoiding evicted-mmap SSD stalls AND avoiding
                                    // illegal direct cudaMemcpyAsync on unregistered pageable mmap pointers!
                                    auto copy_plane_ram = [&](uint8_t *pdst, int which_plane, const uint8_t *mmap_base, size_t eb) -> bool {
                                        const auto &ram_vec = (which_plane == 0) ? h_ram_gate : ((which_plane == 1) ? h_ram_up : h_ram_down);
                                        int run_e = 0;
                                        while (run_e < be_cnt) {
                                            const int flat0 = l * E + e0 + run_e;
                                            const bool in_ram = (ram_vec[flat0] != nullptr);
                                            const uint8_t *src0 = in_ram ? ram_vec[flat0] : (mmap_base + size_t(e0 + run_e) * eb);
                                            if (in_ram) {
                                                // Each expert in partial_copy is individually addressed -> copy per expert (fast L1/WC)
                                                if (!copy_part(pdst + size_t(run_e) * eb, src0, eb, true)) return false;
                                                ++run_e;
                                            } else {
                                                int run_end = run_e + 1;
                                                while (run_end < be_cnt && ram_vec[l * E + e0 + run_end] == nullptr) ++run_end;
                                                if (!copy_part(pdst + size_t(run_e) * eb, src0, size_t(run_end - run_e) * eb, pte_warm)) return false;
                                                run_e = run_end;
                                            }
                                        }
                                        return true;
                                    };
                                    ok_w = copy_plane_ram(dst,         0, d.host_gate_base, d.gate_exp_bytes) &&
                                           copy_plane_ram(dst + off_u, 1, d.host_up_base,   d.up_exp_bytes)   &&
                                           copy_plane_ram(dst + off_d, 2, d.host_down_base, d.down_exp_bytes) &&
                                           (cudaEventRecord(wave_ready_ev[slot], tx) == cudaSuccess);
                                } else {
                                    ok_w = copy_part(dst, d.host_gate_base + size_t(e0) * d.gate_exp_bytes, gb, pte_warm) &&
                                           copy_part(dst + off_u, d.host_up_base + size_t(e0) * d.up_exp_bytes, ub, pte_warm) &&
                                           copy_part(dst + off_d, d.host_down_base + size_t(e0) * d.down_exp_bytes, db, pte_warm) &&
                                           (cudaEventRecord(wave_ready_ev[slot], tx) == cudaSuccess);
                                }
                                if (!ok_w) {
                                    dma_abort.store(true, std::memory_order_release);
                                    return;
                                }
                                ready_seq.store(wseq, std::memory_order_release);
                            }
                            layer_pte_warmed[l] = 1;
                        }
                        if (pf_prof) {
                            chunk_bg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_bg0).count();
                        }
                    });
                    struct JoinGuard {
                        std::thread &th;
                        std::atomic<bool> &ab;
                        ~JoinGuard() {
                            if (th.joinable()) {
                                ab.store(true, std::memory_order_release);
                                th.join();
                            }
                        }
                    } join_guard{dma_thread, dma_abort};

                    auto t_emb0 = pf_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (!embed_rows(ids + done, m, ple_tok_hist, x.data(), p.data())) return false;
                    if (pf_prof) {
                        prof_embed_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_emb0).count();
                    }
                    if (desc.has_ple) {
                        if (cudaMemcpyAsync(a.emb, p.data(), size_t(m) * H * 4, cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
                        runtime::convert_bf16<<<((m * H + 3) / 4 + 255) / 256, 256, 0, st>>>(a.emb, a.ple_bf16, m * H);
                    }
                    if (cudaMemcpyAsync(a.emb, x.data(), size_t(m) * H * 4, cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
                    k_expand_streams<<<dim3((D + 255) / 256, m), 256, 0, st>>>(a.emb, a.state, H, C, H, D);

                    int64_t wseq = 0;
                    const dim3 grid_up((Fm + 63) / 64, a.max_tiles);
                    const dim3 grid_dn((H + 63) / 64, a.max_tiles);
                    bool pending_ffn_write = false;

                    for (int l = 0; l < desc.n_layers; ++l) {
                        const auto &d = dev_layers[l];
                        if (pf_prof && l < 64) cudaEventRecord(pe[l][0], st);

                        // (A) PLE Injection on layer 1 (mt-tiled, 100% Tensor Core, directly from BF16 `a.ple_bf16`!)
                        if (d.has_ple) {
                            if (pending_ffn_write) {
                                k_hc_write_inject<<<dim3((D + 255) / 256, m), 256, 0, st>>>(a.state, a.moe_acc, a.inject, H, C, D, H, C);
                                pending_ffn_write = false;
                            }
                            for (int off = 0; off < m; off += mt) {
                                int n = std::min(mt, m - off);
                                const __nv_bfloat16 *ple_tile = a.ple_bf16 + size_t(off) * H;
                                runtime::tiled_projection_bf16(d.ty_ple_key, d.ple_key, ple_tile, a.ple_k, a.weights, n, D, H, st);
                                runtime::tiled_projection_bf16(d.ty_ple_value, d.ple_value, ple_tile, a.ple_v, a.weights, n, H, H, st);
                                geometry::norm(kernel_shape, n, st, a.ple_k, d.ple_norm_key, a.ple_k, C, H, D, desc.rms_eps);
                                geometry::norm(kernel_shape, n, st, a.state + size_t(off) * D, d.ple_norm_query, a.ple_q, C, H, D, desc.rms_eps);
                                k_ple_cross_gate<<<dim3(C, n), 256, 0, st>>>(a.ple_k, a.ple_q, a.ple_v, a.ple_gv, H, C, D, H);
                                geometry::norm(kernel_shape, n, st, a.ple_gv, d.ple_norm_conv, a.ple_gvn, C, H, D, desc.rms_eps);
                                k_ple_dilated_conv_add<<<(D + 255) / 256, 256, 0, st>>>(
                                    a.state + size_t(off) * D, a.ple_gv, a.ple_gvn, d.ple_conv1d, d_ple_conv_hist, D, n, D);
                            }
                        }
                        if (T && taps.kind == DraftTaps::PreMean && l < 64 && taps.slot[l] >= 0) {
                            if (pending_ffn_write) {
                                k_hc_write_inject<<<dim3((D + 255) / 256, m), 256, 0, st>>>(a.state, a.moe_acc, a.inject, H, C, D, H, C);
                                pending_ffn_write = false;
                            }
                            runtime::k_hc_mean_streams_bf16<<<dim3((H + 255) / 256, m), 256, 0, st>>>(
                                a.state, a.features_bf16 + size_t(taps.slot[l]) * H, H, C, D, T * H);
                        }

                        // (B) Attention Hyper-Connection Read-Mix (Core v5: 142-TFLOPS FP16 TC Fused write+norm & down+inject & up+mix!)
                        {
                            runtime::LayerMatrix hc_attn_tiles[] = {
                                {d.ty_hc_attn_down,   d.hc_attn_down,   R, D},
                                {d.ty_hc_attn_up,     d.hc_attn_up,     D, R},
                                {d.ty_hc_attn_inject, d.hc_attn_inject, C, D},
                            };
                            const bool want_f16_hc = sm80 && (C == 4) && ((H & 63) == 0) && ((R & 31) == 0) && ((D & 31) == 0) &&
                                                     (size_t(R) * D * 2u + size_t(C) * D <= a.weight_cap_elems);
                            if (want_f16_hc) runtime::stage_layer_f16(hc_attn_tiles, a.weights, a.weight_cap_elems, st);
                            else             runtime::stage_layer(hc_attn_tiles, a.weights, a.weight_cap_elems, st);
                            const bool fused_hc_f16 = want_f16_hc && hc_attn_tiles[0].type == 1 &&
                                                      hc_attn_tiles[1].type == 1 && hc_attn_tiles[2].type == 1;
                            const bool fused_hc = !fused_hc_f16 && (C == 4) && ((H & 63) == 0) && ((R & 31) == 0) &&
                                                  hc_attn_tiles[1].type == 30 && hc_attn_tiles[2].type == 30;
                            const bool fused_down_inj = fused_hc && hc_attn_tiles[0].type == 30 && ((D & 31) == 0);
                            const size_t inj_rb = size_t(loader::row_bytes(d.ty_hc_attn_inject, D));
                            const int inj_be = quant::block_elems(d.ty_hc_attn_inject), inj_bb = quant::block_bytes(d.ty_hc_attn_inject);
                            if (!fused_hc_f16 && !fused_hc && pending_ffn_write) {
                                k_hc_write_inject<<<dim3((D + 255) / 256, m), 256, 0, st>>>(a.state, a.moe_acc, a.inject, H, C, D, H, C);
                                pending_ffn_write = false;
                            }
                            for (int off = 0; off < m; off += mt) {
                                int n = std::min(mt, m - off);
                                if (fused_hc_f16) {
                                    __half *hn16 = reinterpret_cast<__half *>(a.low);
                                    if (pending_ffn_write) {
                                        runtime::k_prefill_hc_write_norm_f16<<<dim3(C, n), 256, 0, st>>>(
                                            a.state + size_t(off) * D, a.moe_acc + size_t(off) * H,
                                            a.inject + size_t(off) * C, d.hc_attn_norm, hn16, C, H, D, desc.rms_eps);
                                    } else {
                                        runtime::k_group_rmsnorm_f16<<<dim3(C, n), 256, 0, st>>>(
                                            a.state + size_t(off) * D, d.hc_attn_norm, hn16, C, H, D, desc.rms_eps);
                                    }
                                    runtime::k_gemm_f16_128x32_hc_down_inj<<<dim3(R / 32, (n + 127) / 128), 256, 0, st>>>(
                                        hn16, static_cast<const __half *>(hc_attn_tiles[0].data),
                                        static_cast<const __half *>(hc_attn_tiles[2].data),
                                        a.down, a.inject + size_t(off) * C, n, R, D);
                                    runtime::k_prefill_hc_up_read_mix_f16<<<dim3(H / 64, (n + 63) / 64), 256, 0, st>>>(
                                        a.down, static_cast<const __half *>(hc_attn_tiles[1].data),
                                        hn16, a.read + size_t(off) * H, n, H, R);
                                } else if (fused_hc) {
                                    if (pending_ffn_write) {
                                        runtime::k_prefill_hc_write_norm_bf16<<<dim3(C, n), 256, 0, st>>>(
                                            a.state + size_t(off) * D, a.moe_acc + size_t(off) * H,
                                            a.inject + size_t(off) * C, d.hc_attn_norm, a.low, C, H, D, desc.rms_eps);
                                    } else {
                                        runtime::k_group_rmsnorm_bf16<<<dim3(C, n), 256, 0, st>>>(
                                            a.state + size_t(off) * D, d.hc_attn_norm, a.low, C, H, D, desc.rms_eps);
                                    }
                                    if (fused_down_inj && n >= 64) {
                                        runtime::k_gemm_bf16_128x32_hc_down_inj<<<dim3(R / 32, (n + 127) / 128), 256, 0, st>>>(
                                            a.low, static_cast<const __nv_bfloat16 *>(hc_attn_tiles[0].data),
                                            static_cast<const __nv_bfloat16 *>(hc_attn_tiles[2].data),
                                            a.down, a.inject + size_t(off) * C, n, R, D);
                                    } else {
                                        runtime::k_prefill_hc_inject_bf16<<<n, 256, 0, st>>>(
                                            a.low, static_cast<const __nv_bfloat16 *>(hc_attn_tiles[2].data),
                                            a.inject + size_t(off) * C, n, D);
                                        hc_attn_tiles[0].run(a.low, a.down, a.weights, n, st);
                                    }
                                    runtime::k_prefill_hc_up_read_mix_bf16<<<dim3(H / 64, (n + 63) / 64), 256, 0, st>>>(
                                        a.down, static_cast<const __nv_bfloat16 *>(hc_attn_tiles[1].data),
                                        a.low, a.read + size_t(off) * H, n, H, R);
                                } else {
                                    geometry::norm(kernel_shape, n, st, a.state + size_t(off) * D, d.hc_attn_norm, a.hn, C, H, D, desc.rms_eps);
                                    runtime::k_prefill_hc_inject<<<dim3(C, n), 256, 0, st>>>(
                                        d.ty_hc_attn_inject, static_cast<const uint8_t *>(d.hc_attn_inject), inj_rb,
                                        a.hn, a.inject + size_t(off) * C, n, C, D, inj_be, inj_bb);
                                    runtime::convert_bf16<<<((n * D + 3) / 4 + 255) / 256, 256, 0, st>>>(a.hn, a.low, n * D);
                                    hc_attn_tiles[0].run(a.low, a.down, a.weights, n, st);
                                    k_scale_silu<<<dim3((R + 255) / 256, n), 256, 0, st>>>(a.down, R, R, 1.0f / float(C));
                                    hc_attn_tiles[1].run_float(a.down, a.up, a.low, a.weights, n, st);
                                    k_hc_read_mix<<<dim3((H + 255) / 256, n), 256, 0, st>>>(a.hn, a.up, a.read + size_t(off) * H, H, C, D, H);
                                }
                            }
                            pending_ffn_write = false;
                        }
                        if (T && taps.kind == DraftTaps::BlockInput && l < 64 && taps.slot[l] >= 0) {
                            runtime::k_copy_f32_to_bf16_strided<<<dim3((H + 255) / 256, m), 256, 0, st>>>(
                                a.read, a.features_bf16 + size_t(taps.slot[l]) * H, H, m, H, T * H);
                        }
                        if (pf_prof && l < 64) cudaEventRecord(pe[l][1], st);

                        // (C+D) Token Mixing + Deferred HC Write-Inject into `hc_ffn` (eliminates 40+ GB DRAM roundtrip!)
                        const bool can_defer_attn = (C == 4) && ((H & 63) == 0) && ((R & 31) == 0);
                        bool pending_attn_write = false;
                        if (d.is_gdn) {
                            const int gi = desc.layer_to_gdn[l];
                            float *state_s = d_gdn_S + size_t(gi) * V * 128 * 128;
                            const bool use_f16_gdn = sm80 && ((H & 31) == 0) && ((F & 31) == 0) && ((B & 31) == 0);
                            runtime::LayerMatrix tiles[] = {
                                {d.ty_attn_qkv, d.attn_qkv, B, H},
                                {d.ty_attn_gate, d.attn_gate, F, H},
                                {d.ty_ssm_alpha, d.ssm_alpha, V, H},
                                {d.ty_ssm_beta, d.ssm_beta, V, H},
                                {d.ty_ssm_out, d.ssm_out, H, F},
                            };
                            if (cache_tiles && m > mt) {
                                if (use_f16_gdn) runtime::stage_layer_f16(tiles, a.weights, a.weight_cap_elems, st);
                                else             runtime::stage_layer(tiles, a.weights, a.weight_cap_elems, st);
                            }
                            for (int off = 0; off < m; off += mt) {
                                int n = std::min(mt, m - off);
                                if (pf_detail) cudaEventRecord(ev_d[0], st);
                                if (use_f16_gdn) {
                                    __half *x_f16 = reinterpret_cast<__half *>(a.low);
                                    runtime::k_f32_to_f16<<<unsigned(((size_t(n) * H + 3u) / 4u + 255u) / 256u), 256, 0, st>>>(
                                        a.read + size_t(off) * H, x_f16, size_t(n) * H);
                                    tiles[0].run_f16(x_f16, a.qkv, a.weights, n, st);
                                    tiles[1].run_f16(x_f16, a.z, a.weights, n, st);
                                    tiles[2].run_f16(x_f16, a.alpha, a.weights, n, st);
                                    tiles[3].run_f16(x_f16, a.beta, a.weights, n, st);
                                } else {
                                    runtime::convert_bf16<<<((n * H + 3) / 4 + 255) / 256, 256, 0, st>>>(a.read + size_t(off) * H, a.low, n * H);
                                    tiles[0].run(a.low, a.qkv, a.weights, n, st);
                                    tiles[1].run(a.low, a.z, a.weights, n, st);
                                    tiles[2].run(a.low, a.alpha, a.weights, n, st);
                                    tiles[3].run(a.low, a.beta, a.weights, n, st);
                                }
                                if (pf_detail) cudaEventRecord(ev_d[1], st);
                                if (n >= 32 && (B & 127) == 0 && size_t(n) * size_t(F) >= size_t((n + 63) / 64) * 3u * size_t(B)) {
                                    core_v3::launch_gdn_conv1d_silu_fast(a.qkv, d.ssm_conv1d, d_gdn_conv + size_t(gi) * 3 * B, a.gout, B, n, st);
                                } else {
                                    k_gdn_conv1d_silu<<<(B + 255) / 256, 256, 0, st>>>(
                                        a.qkv, d.ssm_conv1d, d_gdn_conv + size_t(gi) * 3 * B, B, n, B);
                                }
                                if (pf_detail) cudaEventRecord(ev_d[2], st);
                                const bool use_wy = sm80 && n >= 32 && (!getenv("WIZZA_Q4_GDN_WY") || atoi(getenv("WIZZA_Q4_GDN_WY")) != 0);
                                const char *gf_env = getenv("WIZZA_Q4_GDN_FUSE");
                                const bool fuse_wy_f16 = use_wy && use_f16_gdn && (gf_env && atoi(gf_env) != 0);
                                float *gdn_dst = can_defer_attn ? (a.moe_acc + size_t(off) * H) : a.qout;
                                if (fuse_wy_f16) {
                                    core_v3::launch_gdn_wy_tc_fused_f16(
                                        a.qkv, a.alpha, a.beta, d.ssm_a, d.ssm_dt_bias, a.z, d.ssm_norm,
                                        state_s, state_s, reinterpret_cast<__half *>(a.low), K, V, n, B, desc.rms_eps, st);
                                    if (pf_detail) cudaEventRecord(ev_d[3], st);
                                    tiles[4].run_f16(reinterpret_cast<const __half *>(a.low), gdn_dst, a.weights, n, st);
                                } else {
                                    if (use_wy) {
                                        core_v3::launch_gdn_wy_tc(a.qkv, a.alpha, a.beta, d.ssm_a, d.ssm_dt_bias, state_s, state_s, a.gout, K, V, n, B, st);
                                    } else {
                                        gdn_columns_fast<<<dim3(V, 4), 128, 0, st>>>(
                                            a.qkv, a.alpha, a.beta, d.ssm_a, d.ssm_dt_bias, state_s, state_s, a.gout, K, V, n, B);
                                    }
                                    if (use_f16_gdn) {
                                        core_v3::k_gdn_gate_to_half16<true><<<n * V, 128, 0, st>>>(
                                            a.gout, a.z, d.ssm_norm, a.low, desc.rms_eps);
                                        if (pf_detail) cudaEventRecord(ev_d[3], st);
                                        tiles[4].run_f16(reinterpret_cast<const __half *>(a.low), gdn_dst, a.weights, n, st);
                                    } else {
                                        gdn_gate<<<n * V, 128, 0, st>>>(a.gout, a.z, d.ssm_norm, desc.rms_eps);
                                        if (pf_detail) cudaEventRecord(ev_d[3], st);
                                        tiles[4].run_float(a.gout, gdn_dst, a.low, a.weights, n, st);
                                    }
                                }
                                if (pf_detail) {
                                    cudaEventSynchronize(ev_d[3]);
                                    dtime(ev_d[0], ev_d[1], dt_gdn_proj);
                                    dtime(ev_d[1], ev_d[2], dt_gdn_conv);
                                    dtime(ev_d[2], ev_d[3], dt_gdn_wy);
                                    cudaEventRecord(ev_d[0], st);
                                }
                                if (!can_defer_attn) {
                                    k_hc_write_inject<<<dim3((D + 255) / 256, n), 256, 0, st>>>(
                                        a.state + size_t(off) * D, a.qout, a.inject + size_t(off) * C, H, C, D, H, C);
                                }
                                if (pf_detail) { cudaEventRecord(ev_d[1], st); cudaEventSynchronize(ev_d[1]); dtime(ev_d[3], ev_d[1], dt_gdn_out); }
                            }
                            pending_attn_write = can_defer_attn;
                        } else {
                            run_qsa_tc(l, m, can_defer_attn);
                            pending_attn_write = can_defer_attn;
                        }
                        if (pf_prof && l < 64) cudaEventRecord(pe[l][2], st);

                        // (E) FFN Hyper-Connection Read-Mix (Core v5: 142-TFLOPS FP16 TC Fused write+norm & down+inject & up+mix!)
                        {
                            runtime::LayerMatrix hc_ffn_tiles[] = {
                                {d.ty_hc_ffn_down,   d.hc_ffn_down,   R, D},
                                {d.ty_hc_ffn_up,     d.hc_ffn_up,     D, R},
                                {d.ty_hc_ffn_inject, d.hc_ffn_inject, C, D},
                            };
                            const bool want_f16_hc = sm80 && (C == 4) && ((H & 63) == 0) && ((R & 31) == 0) && ((D & 31) == 0) &&
                                                     (size_t(R) * D * 2u + size_t(C) * D <= a.weight_cap_elems);
                            if (want_f16_hc) runtime::stage_layer_f16(hc_ffn_tiles, a.weights, a.weight_cap_elems, st);
                            else             runtime::stage_layer(hc_ffn_tiles, a.weights, a.weight_cap_elems, st);
                            const bool fused_hc_f16 = want_f16_hc && hc_ffn_tiles[0].type == 1 &&
                                                      hc_ffn_tiles[1].type == 1 && hc_ffn_tiles[2].type == 1;
                            const bool fused_hc = !fused_hc_f16 && (C == 4) && ((H & 63) == 0) && ((R & 31) == 0) &&
                                                  hc_ffn_tiles[1].type == 30 && hc_ffn_tiles[2].type == 30;
                            const bool fused_down_inj = fused_hc && hc_ffn_tiles[0].type == 30 && ((D & 31) == 0);
                            const size_t inj_rb = size_t(loader::row_bytes(d.ty_hc_ffn_inject, D));
                            const int inj_be = quant::block_elems(d.ty_hc_ffn_inject), inj_bb = quant::block_bytes(d.ty_hc_ffn_inject);
                            if (!fused_hc_f16 && !fused_hc && pending_attn_write) {
                                k_hc_write_inject<<<dim3((D + 255) / 256, m), 256, 0, st>>>(a.state, a.moe_acc, a.inject, H, C, D, H, C);
                                pending_attn_write = false;
                            }
                            for (int off = 0; off < m; off += mt) {
                                int n = std::min(mt, m - off);
                                if (fused_hc_f16) {
                                    __half *hn16 = reinterpret_cast<__half *>(a.low);
                                    if (pending_attn_write) {
                                        runtime::k_prefill_hc_write_norm_f16<<<dim3(C, n), 256, 0, st>>>(
                                            a.state + size_t(off) * D, a.moe_acc + size_t(off) * H,
                                            a.inject + size_t(off) * C, d.hc_ffn_norm, hn16, C, H, D, desc.rms_eps);
                                    } else {
                                        runtime::k_group_rmsnorm_f16<<<dim3(C, n), 256, 0, st>>>(
                                            a.state + size_t(off) * D, d.hc_ffn_norm, hn16, C, H, D, desc.rms_eps);
                                    }
                                    runtime::k_gemm_f16_128x32_hc_down_inj<<<dim3(R / 32, (n + 127) / 128), 256, 0, st>>>(
                                        hn16, static_cast<const __half *>(hc_ffn_tiles[0].data),
                                        static_cast<const __half *>(hc_ffn_tiles[2].data),
                                        a.down, a.inject + size_t(off) * C, n, R, D);
                                    runtime::k_prefill_hc_up_read_mix_f16<<<dim3(H / 64, (n + 63) / 64), 256, 0, st>>>(
                                        a.down, static_cast<const __half *>(hc_ffn_tiles[1].data),
                                        hn16, a.read + size_t(off) * H, n, H, R);
                                } else if (fused_hc) {
                                    if (pending_attn_write) {
                                        runtime::k_prefill_hc_write_norm_bf16<<<dim3(C, n), 256, 0, st>>>(
                                            a.state + size_t(off) * D, a.moe_acc + size_t(off) * H,
                                            a.inject + size_t(off) * C, d.hc_ffn_norm, a.low, C, H, D, desc.rms_eps);
                                    } else {
                                        runtime::k_group_rmsnorm_bf16<<<dim3(C, n), 256, 0, st>>>(
                                            a.state + size_t(off) * D, d.hc_ffn_norm, a.low, C, H, D, desc.rms_eps);
                                    }
                                    if (fused_down_inj && n >= 64) {
                                        runtime::k_gemm_bf16_128x32_hc_down_inj<<<dim3(R / 32, (n + 127) / 128), 256, 0, st>>>(
                                            a.low, static_cast<const __nv_bfloat16 *>(hc_ffn_tiles[0].data),
                                            static_cast<const __nv_bfloat16 *>(hc_ffn_tiles[2].data),
                                            a.down, a.inject + size_t(off) * C, n, R, D);
                                    } else {
                                        runtime::k_prefill_hc_inject_bf16<<<n, 256, 0, st>>>(
                                            a.low, static_cast<const __nv_bfloat16 *>(hc_ffn_tiles[2].data),
                                            a.inject + size_t(off) * C, n, D);
                                        hc_ffn_tiles[0].run(a.low, a.down, a.weights, n, st);
                                    }
                                    runtime::k_prefill_hc_up_read_mix_bf16<<<dim3(H / 64, (n + 63) / 64), 256, 0, st>>>(
                                        a.down, static_cast<const __nv_bfloat16 *>(hc_ffn_tiles[1].data),
                                        a.low, a.read + size_t(off) * H, n, H, R);
                                } else {
                                    geometry::norm(kernel_shape, n, st, a.state + size_t(off) * D, d.hc_ffn_norm, a.hn, C, H, D, desc.rms_eps);
                                    runtime::k_prefill_hc_inject<<<dim3(C, n), 256, 0, st>>>(
                                        d.ty_hc_ffn_inject, static_cast<const uint8_t *>(d.hc_ffn_inject), inj_rb,
                                        a.hn, a.inject + size_t(off) * C, n, C, D, inj_be, inj_bb);
                                    runtime::convert_bf16<<<((n * D + 3) / 4 + 255) / 256, 256, 0, st>>>(a.hn, a.low, n * D);
                                    hc_ffn_tiles[0].run(a.low, a.down, a.weights, n, st);
                                    k_scale_silu<<<dim3((R + 255) / 256, n), 256, 0, st>>>(a.down, R, R, 1.0f / float(C));
                                    hc_ffn_tiles[1].run_float(a.down, a.up, a.low, a.weights, n, st);
                                    k_hc_read_mix<<<dim3((H + 255) / 256, n), 256, 0, st>>>(a.hn, a.up, a.read + size_t(off) * H, H, C, D, H);
                                }
                            }
                        }

                        // (F) Router + 94.5-TFLOPS FP16 TC Shared Expert + Group/Gather MoE Routes on GPU
                        const bool use_f16_sh = sm80 && m >= 64 && ((H & 31) == 0) && ((Sh & 31) == 0) && ((E & 31) == 0);
                        if (use_f16_sh) {
                            runtime::k_f32_to_f16<<<unsigned(((size_t(m) * H + 3u) / 4u + 255u) / 256u), 256, 0, st>>>(
                                a.read, reinterpret_cast<__half *>(a.low), size_t(m) * H);
                            runtime::LayerMatrix rt_m[] = {{d.ty_ffn_gate_inp, d.ffn_gate_inp, E, H}};
                            rt_m[0].run_f16(reinterpret_cast<const __half *>(a.low), a.router_logits, a.weights, m, st);
                        } else {
                            runtime::convert_bf16<<<((m * H + 3) / 4 + 255) / 256, 256, 0, st>>>(a.read, a.low, m * H);
                            runtime::tiled_projection_bf16(d.ty_ffn_gate_inp, d.ffn_gate_inp, a.low, a.router_logits, a.weights, m, E, H, st);
                        }
                        geometry::route(kernel_shape, m, st, a.router_logits, E, U, E, a.router_ids, a.router_wts);

                        {
                            runtime::LayerMatrix sh_tiles[] = {
                                {d.ty_ffn_gate_shexp, d.ffn_gate_shexp, Sh, H},
                                {d.ty_ffn_up_shexp,   d.ffn_up_shexp,   Sh, H},
                                {d.ty_ffn_down_shexp, d.ffn_down_shexp, H,  Sh},
                            };
                            if (cache_tiles && m > mt) {
                                if (use_f16_sh) runtime::stage_layer_f16(sh_tiles, a.weights, a.weight_cap_elems, st);
                                else            runtime::stage_layer(sh_tiles, a.weights, a.weight_cap_elems, st);
                            }
                            for (int off = 0; off < m; off += mt) {
                                int n = std::min(mt, m - off);
                                if (use_f16_sh) {
                                    const __half *x_tile = reinterpret_cast<const __half *>(a.low) + size_t(off) * H;
                                    sh_tiles[0].run_f16(x_tile, a.sh_gate, a.weights, n, st);
                                    sh_tiles[1].run_f16(x_tile, a.sh_up,   a.weights, n, st);
                                    runtime::k_swiglu_to_f16<<<unsigned(((size_t(n) * Sh + 3u) / 4u + 255u) / 256u), 256, 0, st>>>(
                                        a.sh_gate, a.sh_up, reinterpret_cast<__half *>(a.g_mid), size_t(n) * Sh);
                                    sh_tiles[2].run_f16(reinterpret_cast<const __half *>(a.g_mid), a.sh_out, a.weights, n, st);
                                } else {
                                    const __nv_bfloat16 *x_tile = a.low + size_t(off) * H;
                                    sh_tiles[0].run(x_tile, a.sh_gate, a.weights, n, st);
                                    sh_tiles[1].run(x_tile, a.sh_up,   a.weights, n, st);
                                    k_swiglu_mul<<<dim3((Sh + 255) / 256, n), 256, 0, st>>>(a.sh_gate, a.sh_up, a.sh_gate, Sh, Sh);
                                    sh_tiles[2].run_float(a.sh_gate, a.sh_out, a.g_mid, a.weights, n, st);
                                }
                                k_compute_shexp_gate_scalar<<<n, 256, 0, st>>>(
                                    a.read + size_t(off) * H, d.ffn_gate_inp_shexp, a.sh_gate_s, H, H, d.ty_ffn_gate_inp_shexp);
                                runtime::k_init_moe_acc_shexp<<<dim3((H + 255) / 256, n), 256, 0, st>>>(
                                    a.sh_out, a.sh_gate_s, a.moe_acc + size_t(off) * H, n, H);
                            }
                        }

                        cudaMemsetAsync(a.exp_cnt, 0, size_t(E) * sizeof(int), st);
                        runtime::k_moe_count_and_hist<<<(tot_r + 255) / 256, 256, 0, st>>>(a.router_ids, tot_r, a.exp_cnt, a.hist + size_t(l) * E);
                        runtime::k_moe_prefix_sum<<<1, 1, 0, st>>>(a.exp_cnt, a.exp_off, a.exp_cur, E);
                        if(ordered) runtime::index_routes<<<(tot_r+255)/256,256,0,st>>>(
                                a.router_ids,a.exp_cur,a.sorted_tok,tot_r,U);
                        else runtime::k_moe_scatter_routes<<<(tot_r + 255) / 256, 256, 0, st>>>(
                            a.router_ids, a.router_wts, a.exp_cur, a.sorted_tok, a.sorted_wt, tot_r, U);
                        const bool layer_i8_moe = sm80 && (d.gate_ty == d.up_ty) &&
                                                  core_v4::supports_int8_moe_ty(d.gate_ty) &&
                                                  core_v4::supports_int8_moe_ty(d.down_ty) &&
                                                  ((Fm & 63) == 0) && ((H & 63) == 0) &&
                                                  (!getenv("WIZZA_Q4_PREFILL_INT8_MOE") || atoi(getenv("WIZZA_Q4_PREFILL_INT8_MOE")) != 0);
                        auto *act_q8 = reinterpret_cast<core_v4::QAct64 *>(a.low);
                        auto *mid_q8 = reinterpret_cast<core_v4::QAct64 *>(a.g_gate);
                        if (layer_i8_moe) {
                            const size_t n_act_blk = size_t(m) * size_t(H >> 6);
                            core_v4::k_quantize_qact64<<<unsigned((n_act_blk + 7u) / 8u), 256, 0, st>>>(a.read, act_q8, n_act_blk);
                        } else if (use_f16_sh) {
                            runtime::convert_bf16<<<((m * H + 3) / 4 + 255) / 256, 256, 0, st>>>(a.read, a.low, m * H);
                        }
                        const auto *gate_input=indexed ? a.low : a.gx;
                        const int *source_row=indexed ? a.sorted_tok : nullptr;
                        if(!layer_i8_moe && !indexed) runtime::k_gather_bf16_rows<<<dim3(tot_r, (H / 8 + 255) / 256), 256, 0, st>>>(a.low, a.sorted_tok, a.gx, tot_r, H);

                        if (pf_prof && l < 64) cudaEventRecord(pe[l][3], st);

                        // (H) Universal Grouped Tensor-Core MoE across ALL `E` experts in wave-level ping-pong!
                        for (int e0 = 0; e0 < E; e0 += a.batch_e, ++wseq) {
                            const int slot = int(wseq % S);
                            const int be_cnt = std::min(a.batch_e, E - e0);
                            auto t_hw0 = pf_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                            while (ready_seq.load(std::memory_order_acquire) < wseq) {
                                if (dma_abort.load(std::memory_order_acquire)) return false;
                                std::this_thread::yield();
                            }
                            if (pf_prof) {
                                prof_host_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hw0).count();
                            }
                            if (cudaStreamWaitEvent(st, wave_ready_ev[slot], 0) != cudaSuccess) return false;
                            if (e0 == 0 && pf_prof && l < 64) cudaEventRecord(pe[l][4], st);

                            const uint8_t *wbuf = a.wave_buf[slot];
                            const size_t gb = size_t(be_cnt) * d.gate_exp_bytes;
                            const size_t ub = size_t(be_cnt) * d.up_exp_bytes;
                            const size_t off_u = mem::align_up(gb, 256);
                            const size_t off_d = mem::align_up(off_u + ub, 256);

                            const int segment=ordered?std::min(m,a.mid_cap):a.mid_cap;
                            const int max_sub = (tot_r + segment - 1) / segment;
                            // Wave C hybrid MoE: `GU T128 REG_PF` (cuts weight loads & codebook decodes 2x,
                            // STACK:0 on IQ4_XS AND IQ2_XS!) paired with `DN T64 REG_PF (grid.z=2)` (beats DN T128 on BOTH models!).
                            // Only Q6_K (14) stays on pure TN=64 pending register check.
                            const char *t128_env = getenv("WIZZA_Q4_MOE_T128");
                            const bool use_t128 = layer_i8_moe && !ordered && (a.mid_cap >= 128) &&
                                                  (t128_env ? (atoi(t128_env) != 0) : (d.gate_ty != 14));
                            const int active_max_tiles = use_t128 ? std::min(a.max_tiles, int(a.mid_cap / 128) + a.batch_e + 8) : a.max_tiles;
                            for (int sub = 0; sub < max_sub; ++sub) {
                                if(ordered) runtime::plan_segment<<<1,1,0,st>>>(
                                    a.exp_off,e0,be_cnt,sub*segment,segment,a.tiles,a.n_tiles);
                                else runtime::k_plan_moe_tiles<<<1, 1, 0, st>>>(
                                    a.exp_cnt, a.exp_off, e0, be_cnt, sub * a.mid_cap, a.mid_cap, a.tiles, a.n_tiles,
                                    use_t128 ? 128 : 64);
                                if (layer_i8_moe) {
                                    // Fused On-The-Fly Dequant + INT8 Tensor-Core Gate+Up+SwiGLU -> QAct64 (ZERO BF16 weight writes!)
                                    if (pf_detail) cudaEventRecord(ev_d[0], st);
                                    if (use_t128) {
                                        core_v4::launch_moe_int8_gate_up_swiglu_t128(
                                            d.gate_ty, act_q8, wbuf, wbuf + off_u, d.gate_exp_bytes,
                                            a.tiles, a.n_tiles, active_max_tiles, Fm, H, a.sorted_tok, mid_q8, st);
                                    } else {
                                        core_v4::launch_moe_int8_gate_up_swiglu(
                                            d.gate_ty, act_q8, wbuf, wbuf + off_u, d.gate_exp_bytes,
                                            a.tiles, a.n_tiles, a.max_tiles, Fm, H, a.sorted_tok, mid_q8, st);
                                    }
                                    if (pf_detail) cudaEventRecord(ev_d[1], st);
                                    if (ordered) {
                                        core_v4::launch_moe_int8_down_add<1>(
                                            d.down_ty, mid_q8, wbuf + off_d, d.down_exp_bytes,
                                            a.tiles, a.n_tiles, a.max_tiles, H, Fm, nullptr, nullptr, a.read, st);
                                        runtime::fold_segment<<<(m+3)/4,128,0,st>>>(
                                            a.exp_off,e0,be_cnt,sub*segment,segment,a.router_ids,
                                            a.router_wts,U,m,H,a.read,a.moe_acc);
                                    } else if (use_t128) {
                                        // Hybrid: `DN T64 REG_PF` with `grid.z=2` splits each 128-row tile cleanly across 2 CTAs!
                                        core_v4::launch_moe_int8_down_add<0>(
                                            d.down_ty, mid_q8, wbuf + off_d, d.down_exp_bytes,
                                            a.tiles, a.n_tiles, active_max_tiles, H, Fm, a.sorted_tok, a.sorted_wt, a.moe_acc, st, true);
                                    } else {
                                        core_v4::launch_moe_int8_down_add<0>(
                                            d.down_ty, mid_q8, wbuf + off_d, d.down_exp_bytes,
                                            a.tiles, a.n_tiles, a.max_tiles, H, Fm, a.sorted_tok, a.sorted_wt, a.moe_acc, st);
                                    }
                                    if (pf_detail) {
                                        cudaEventRecord(ev_d[2], st); cudaEventSynchronize(ev_d[2]);
                                        dtime(ev_d[0], ev_d[1], dt_moe_gu);
                                        dtime(ev_d[1], ev_d[2], dt_moe_dn);
                                    }
                                    continue;
                                }
                                const int *act = a.n_tiles;
                                const auto *plan=span_convert ? a.tiles : nullptr;
                                // Gate
                                const __nv_bfloat16 *wg_ptr = (d.gate_ty == 30) ? reinterpret_cast<const __nv_bfloat16 *>(wbuf) : a.weights;
                                if (d.gate_ty != 30) runtime::dequant_to_bf16(d.gate_ty, wbuf, a.weights, size_t(be_cnt) * size_t(Fm) * size_t(H), st, act, plan, size_t(Fm)*H);
                                runtime::k_grouped_moe_gemm_bf16<0><<<grid_up, 256, 0, st>>>(
                                    gate_input, wg_ptr, a.tiles, a.n_tiles, Fm, H, a.g_gate, nullptr, nullptr, source_row, nullptr);
                                // Up + Fused SwiGLU -> BF16 `a.g_mid`
                                const __nv_bfloat16 *wu_ptr = (d.up_ty == 30) ? reinterpret_cast<const __nv_bfloat16 *>(wbuf + off_u) : a.weights;
                                if (d.up_ty != 30) runtime::dequant_to_bf16(d.up_ty, wbuf + off_u, a.weights, size_t(be_cnt) * size_t(Fm) * size_t(H), st, act, plan, size_t(Fm)*H);
                                runtime::k_grouped_moe_gemm_bf16<1><<<grid_up, 256, 0, st>>>(
                                    gate_input, wu_ptr, a.tiles, a.n_tiles, Fm, H, nullptr, a.g_gate, a.g_mid, source_row, nullptr);
                                // Down + Fused Weighted Scatter-Add -> `a.moe_acc`
                                const __nv_bfloat16 *wd_ptr = (d.down_ty == 30) ? reinterpret_cast<const __nv_bfloat16 *>(wbuf + off_d) : a.weights;
                                if (d.down_ty != 30) runtime::dequant_to_bf16(d.down_ty, wbuf + off_d, a.weights, size_t(be_cnt) * size_t(H) * size_t(Fm), st, act, plan, size_t(Fm)*H);
                                if(ordered) {
                                    runtime::k_grouped_moe_gemm_bf16<3><<<grid_dn,256,0,st>>>(
                                        a.g_mid,wd_ptr,a.tiles,a.n_tiles,H,Fm,a.read,nullptr,nullptr,nullptr,nullptr);
                                    runtime::fold_segment<<<(m+3)/4,128,0,st>>>(
                                        a.exp_off,e0,be_cnt,sub*segment,segment,a.router_ids,
                                        a.router_wts,U,m,H,a.read,a.moe_acc);
                                } else runtime::k_grouped_moe_gemm_bf16<2><<<grid_dn, 256, 0, st>>>(
                                    a.g_mid, wd_ptr, a.tiles, a.n_tiles, H, Fm, a.moe_acc, nullptr, nullptr, a.sorted_tok, a.sorted_wt);
                            }

                            if (cudaEventRecord(wave_done_ev[slot], st) != cudaSuccess) return false;
                            done_seq.store(wseq, std::memory_order_release);
                        }

                        // (I) Final FFN HC Write-Inject + PostMean Tap (Core v5: defer write-inject into layer l+1's fused write+norm!)
                        const bool need_post_tap = (T && taps.kind == DraftTaps::PostMean && l < 64 && taps.slot[l] >= 0);
                        if (l + 1 < desc.n_layers && !need_post_tap && C == 4 && ((H & 63) == 0)) {
                            pending_ffn_write = true;
                        } else {
                            k_hc_write_inject<<<dim3((D + 255) / 256, m), 256, 0, st>>>(a.state, a.moe_acc, a.inject, H, C, D, H, C);
                            pending_ffn_write = false;
                            if (need_post_tap) {
                                runtime::k_hc_mean_streams_bf16<<<dim3((H + 255) / 256, m), 256, 0, st>>>(
                                    a.state, a.features_bf16 + size_t(taps.slot[l]) * H, H, C, D, T * H);
                            }
                        }
                        if (pf_prof && l < 64) cudaEventRecord(pe[l][5], st);
                        if (cudaPeekAtLastError() != cudaSuccess) return false;
                    }
                    dma_thread.join();
                    if (dma_abort.load(std::memory_order_acquire)) return false;
                    prof_bg_dma_ms += chunk_bg_ms;
                } else {
                    // Legacy SM75 / fallback wide prefill path
                    auto t_emb0 = pf_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (!embed_rows(ids + done, m, ple_tok_hist, x.data(), p.data())) return false;
                    if (pf_prof) {
                        prof_embed_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_emb0).count();
                    }
                    if (cudaMemcpyAsync(a.emb, x.data(), size_t(m) * H * 4, cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
                    if (desc.has_ple && cudaMemcpyAsync(a.ple, p.data(), size_t(m) * H * 4, cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
                    k_expand_streams<<<dim3((D + 255) / 256, m), 256, 0, st>>>(a.emb, a.state, H, C, H, D);
                    for (int l = 0; l < desc.n_layers; ++l) {
                        const auto &d = dev_layers[l];
                        size_t stride = mem::align_up(d.total_exp_bytes, 256);
                        auto plane = [&](size_t offset, const void *src, size_t pitch) {
                            return cudaMemcpy2DAsync(a.scratch + offset, stride, src, pitch, pitch, E, cudaMemcpyHostToDevice, st) == cudaSuccess;
                        };
                        if (!plane(0, d.host_gate_base, d.gate_exp_bytes) || !plane(d.off_u, d.host_up_base, d.up_exp_bytes) ||
                            !plane(d.off_d, d.host_down_base, d.down_exp_bytes)) return false;
                        runtime::make_slots<<<(E + 127) / 128, 128, 0, st>>>(a.scratch, a.slots, E, stride);
                        a.qsa = !d.is_gdn && !d.has_ple && desc.idx_top_k / desc.idx_compress <= 512;
                        if (a.qsa) qsa_prefill(l, m, a, st);
                        const bool tensor = tc && d.is_gdn && !d.has_ple && d.ty_hc_attn_down == 30 && d.ty_hc_attn_up == 30;
                        if (tensor) {
                            geometry::norm(kernel_shape, m, st, a.state, d.hc_attn_norm, a.hn, C, H, D, desc.rms_eps);
                            runtime::prefill_projection(a.hn, d.hc_attn_down, a.down, a.low, m, R, D, st);
                            k_scale_silu<<<dim3((R + 255) / 256, m), 256, 0, st>>>(a.down, R, R, 1.f / C);
                            runtime::prefill_projection(a.down, d.hc_attn_up, a.up, a.low, m, D, R, st);
                            k_hc_read_mix<<<dim3((H + 255) / 256, m), 256, 0, st>>>(a.hn, a.up, a.read, H, C, D, H);
                        }
                        a.gdn = tensor && d.is_gdn && desc.ssm_head_d == 128 && F == 128 * V &&
                            runtime::can_project(d.ty_attn_qkv, B, H) && runtime::can_project(d.ty_attn_gate, F, H) &&
                            runtime::can_project(d.ty_ssm_out, H, F);
                        if (a.gdn) {
                            const int gi = desc.layer_to_gdn[l];
                            auto map = [&](int ty, const void *w, const float *in, float *out, int n, int k) {
                                runtime::tiled_projection(ty, w, in, out, a.low, a.weights, m, n, k, st);
                            };
                            map(d.ty_attn_qkv, d.attn_qkv, a.read, a.qkv, B, H);
                            map(d.ty_attn_gate, d.attn_gate, a.read, a.z, F, H);
                            for (int r = 0; r < m; r += PREFILL_B) {
                                auto in = a.read + size_t(r) * H;
                                quant::k_quantize_acts<<<dim3((H + 255) / 256, PREFILL_B), 256, 0, st>>>(in, d_act, H, H, act_stride);
                                quant::launch_gemv(d.ty_ssm_alpha, d.ssm_alpha, V, H, PREFILL_B, in, H, d_act, act_stride, a.alpha + r * V, V, false, 1.f, st);
                                quant::launch_gemv(d.ty_ssm_beta, d.ssm_beta, V, H, PREFILL_B, in, H, d_act, act_stride, a.beta + r * V, V, false, 1.f, st);
                            }
                            float *state_s = d_gdn_S + size_t(gi) * V * 128 * 128;
                            for (int r = 0; r < m; r += 128) {
                                int n = std::min(m - r, 128);
                                k_gdn_conv1d_silu<<<(B + 255) / 256, 256, 0, st>>>(a.qkv + r * B, d.ssm_conv1d, d_gdn_conv + size_t(gi) * 3 * B, B, n, B);
                                gdn_columns<<<dim3(V, 4), 32, 0, st>>>(a.qkv + r * B, a.alpha + r * V, a.beta + r * V, d.ssm_a, d.ssm_dt_bias, state_s, state_s, a.gout + r * F, K, V, n, B);
                            }
                            gdn_gate<<<m * V, 128, 0, st>>>(a.gout, a.z, d.ssm_norm, desc.rms_eps);
                            map(d.ty_ssm_out, d.ssm_out, a.gout, a.qkv, H, F);
                            cudaMemcpyAsync(a.gout, a.qkv, size_t(m) * H * sizeof(float), cudaMemcpyDeviceToDevice, st);
                        }
                        const bool bulk = grouped && (d.down_ty == 12 || d.down_ty == 13);
                        for (int row = 0; row < m; row += PREFILL_B) {
                            int at = pos + row;
                            int groups = (at + PREFILL_B) / desc.idx_compress;
                            int bucket = at + PREFILL_B <= desc.idx_top_k ? 0 :
                                std::min(max_ctx / desc.idx_compress, ((groups + 255) / 256) * 256);
                            auto state_r = a.state + size_t(row) * D;
                            auto features_r = T ? a.features + size_t(row) * T * H : nullptr;
                            project_layer(l, PREFILL_B, false, bucket, groups, QsaPosition(at, nullptr), st, state_r,
                                          a.ple + size_t(row) * H, features_r, a.slots, at, (tensor || a.qsa) ? &a : nullptr, row);
                            runtime::count_routes<<<1, 96, 0, st>>>(d_router_ids, PREFILL_B * U, a.hist + size_t(l) * E);
                            if (bulk) {
                                int r = row % PromptBins::tile;
                                shared_expert(l, PREFILL_B, H, st);
                                k_compute_shexp_gate_scalar<<<PREFILL_B, 256, 0, st>>>(d_h_in, d.ffn_gate_inp_shexp,
                                    d_sh_gate_s, H, H, d.ty_ffn_gate_inp_shexp);
                                save_packet<<<dim3((H + 255) / 256, PREFILL_B), 256, 0, st>>>(bins, r, H, C, 8, d_router_ids,
                                    d_router_wts, d_act, act_stride, d_sh_out, d_sh_gate_s, d_hc_inj);
                                int n = r + PREFILL_B;
                                if (n != PromptBins::tile && row + PREFILL_B < m) continue;
                                int cnt_g = n + E, start = row - r;
                                cudaMemsetAsync(bins.groups, 0, cnt_g * sizeof(GpuHitDesc), st);
                                bucket_packet<<<1, 512, 0, st>>>(bins, n * 8, E, a.slots);
                                if (!launch_moe_batch_hits_gate_up_swiglu(d.gate_ty, bins.groups, cnt_g, d.off_u,
                                    bins.input, H / 32, bins.mid, Fm, H, st)) return false;
                                k_moe_batch_hits_quant_mid<<<dim3(Fm / 256, n * 8), 256, 0, st>>>(bins.mid, bins.hidden,
                                    Fm, Fm / 32, n * 8, bins.groups);
                                dim3 grid(H / 8, cnt_g);
                                if (d.down_ty == 12) project_packet<12><<<grid, 128, 0, st>>>(bins, d.off_d, d.down_row_b, Fm, H);
                                else project_packet<13><<<grid, 128, 0, st>>>(bins, d.off_d, d.down_row_b, Fm, H);
                                merge_packet<<<dim3((H + 255) / 256, n), 256, 0, st>>>(bins, a.state + size_t(start) * D, H, C);
                                if (T && taps.kind == DraftTaps::PostMean && l < 64 && taps.slot[l] >= 0)
                                    k_hc_mean_streams<<<dim3((H + 255) / 256, n), 256, 0, st>>>(a.state + size_t(start) * D,
                                        a.features + size_t(start) * T * H + taps.slot[l] * H, H, C, D, T * H);
                                continue;
                            }
                            routed_hits(l, PREFILL_B, H, st, a.slots);
                            k_hc_write_inject<<<dim3((D + 255) / 256, PREFILL_B), 256, 0, st>>>(state_r, d_sub_out, d_hc_inj, H, C, D, H, C);
                            if (T && taps.kind == DraftTaps::PostMean && l < 64 && taps.slot[l] >= 0)
                                k_hc_mean_streams<<<dim3((H + 255) / 256, PREFILL_B), 256, 0, st>>>(state_r, features_r + taps.slot[l] * H, H, C, D, T * H);
                        }
                        if (cudaPeekAtLastError() != cudaSuccess) return false;
                    }
                }

                if (T) {
                    // Core v5: DFlash2 KV cache is a circular ring buffer of `drafter.window` (2048) tokens!
                    // Tokens strictly older than `total_end - drafter.window` are overwritten before any
                    // draft_propose() can ever read them — advance `ctx_len` and project ONLY the live tail!
                    const int tail_after = count - (done + m);
                    const int keep_from = std::max(0, m - std::max(0, drafter.window - tail_after));
                    if (keep_from > 0) {
                        drafter.ctx_len += keep_from;
                    }
                    for (int row = keep_from; row < m; row += drafter.context_span) {
                        const int span = std::min(m - row, drafter.context_span);
                        const size_t n_feat = size_t(span) * T * H;
                        if (use_full_tc) {
                            runtime::k_bf16_to_f32<<<unsigned((n_feat + 255) / 256), 256, 0, st>>>(
                                a.features_bf16 + size_t(row) * T * H, drafter.d_ctx_feat, n_feat);
                        } else if (cudaMemcpyAsync(drafter.d_ctx_feat, a.features + size_t(row) * T * H, n_feat * 4,
                                                   cudaMemcpyDeviceToDevice, st) != cudaSuccess) return false;
                        drafter.append_context(span, st);
                    }
                }
                if (cudaStreamSynchronize(st) != cudaSuccess) return false;
                if (cudaStreamSynchronize(tx) != cudaSuccess) return false;
                if (pf_prof && use_full_tc) {
                    for (int l = 0; l < desc.n_layers && l < 64; ++l) {
                        float d01 = 0, d12 = 0, d23 = 0, d34 = 0, d45 = 0;
                        cudaEventElapsedTime(&d01, pe[l][0], pe[l][1]);
                        cudaEventElapsedTime(&d12, pe[l][1], pe[l][2]);
                        cudaEventElapsedTime(&d23, pe[l][2], pe[l][3]);
                        cudaEventElapsedTime(&d34, pe[l][3], pe[l][4]);
                        cudaEventElapsedTime(&d45, pe[l][4], pe[l][5]);
                        prof_hc_ms += d01;
                        if (dev_layers[l].is_gdn) prof_gdn_ms += d12; else prof_qsa_ms += d12;
                        prof_shexp_ms += d23; prof_dma_ms += d34; prof_moe_ms += d45;
                    }
                }
                pos += m;
                done += m;
                ctrl.context_used = pos;
            }
            return cudaMemcpy(hist.data(), a.hist, hist_size * sizeof(unsigned), cudaMemcpyDeviceToHost) == cudaSuccess;
        };

        bool ok = run();
        if (cudaStreamSynchronize(st) != cudaSuccess) ok = false;
        if (cudaStreamSynchronize(tx) != cudaSuccess) ok = false;
        for (int i = 0; i < runtime::WideRows::MAX_WAVE_SLOTS; ++i) {
            if (wave_ready_ev[i]) cudaEventDestroy(wave_ready_ev[i]);
            if (wave_done_ev[i]) cudaEventDestroy(wave_done_ev[i]);
        }

        // 1. Restore every previously occupied slot touched by the scratch region.
        // Core v5: On flat-seed cold start (`!real_profile_loaded`), evict overwritten flat-seed
        // slots and let step 2 immediately fill them with the TOP prompt-hot experts from `hist`!
        int cursor = 0;
        bool evicted_seed = false;
        for (size_t i = 0; i < base_slots && pool_slots[i] < d_exp_pool_base + arena.offset; ++i) {
            int id = h_slot_to_exp[i];
            if (id < 0) continue;
            if (!real_profile_loaded && ok) {
                h_slot_ptr[id] = nullptr;
                h_exp_to_slot[id] = -1;
                h_slot_to_exp[i] = -1;
                if (exp_slots_used > 0) --exp_slots_used;
                evicted_seed = true;
                continue;
            }
            int b = (cursor++) & (N_STAGE - 1);
            if (cudaEventSynchronize(h_stage_done[b]) != cudaSuccess) ok = false;
            stage_expert_async(id / E, id % E, pool_slots[i], b);
            if (cudaEventRecord(h_stage_done[b], tx) != cudaSuccess) ok = false;
        }
        if (evicted_seed) {
            free_scan_small = 0;
            free_scan_large = 0;
        }

        // 2. Record prefill route statistics and IMMEDIATELY warm empty VRAM slots from top-hist experts!
        // Cap per-prefill frequency boost so one repetitive long prompt never dumps 5,000+ raw hits
        // into `h_exp_freq` and causes catastrophic post-prefill PCIe cache thrashing!
        age_cache(done);
        const unsigned pf_freq_cap = real_profile_loaded ? 3u : 8u;
        for (size_t i = 0; i < hist.size(); ++i) {
            routes[i] += std::min(hist[i], UINT32_MAX - routes[i]);
            if (hist[i] > 0) h_exp_freq[i] += std::min(hist[i], pf_freq_cap);
        }
        int warmed = 0;
        auto t_w0 = std::chrono::steady_clock::now();
        const int warm_cap = getenv("WIZZA_Q4_PREFILL_WARM") ? atoi(getenv("WIZZA_Q4_PREFILL_WARM")) : 2048;
        post_prefill_refill.clear();
        post_prefill_cursor = 0;
        if (ok && exp_slots_used < exp_slot_count) {
            std::vector<std::pair<unsigned, int>> hot;
            hot.reserve(hist.size());
            for (size_t i = 0; i < hist.size(); ++i) {
                if (hist[i] > 0 && h_slot_ptr[i] == nullptr) {
                    hot.emplace_back(hist[i], int(i));
                }
            }
            std::sort(hot.begin(), hot.end(), [](const auto &x, const auto &y) { return x.first > y.first; });
            size_t hot_idx = 0;
            for (; hot_idx < hot.size(); ++hot_idx) {
                if (warmed >= warm_cap || exp_slots_used >= exp_slot_count) break;
                int flat = hot[hot_idx].second;
                int l = flat / E, e = flat % E;
                int slot = acquire_slot_for(dev_layers[l].total_exp_bytes, false, 0);
                if (slot < 0) continue;
                uint8_t *dst_gpu = pool_slots[slot];
                int b = (cursor++) & (N_STAGE - 1);
                if (cudaEventSynchronize(h_stage_done[b]) != cudaSuccess) { ok = false; break; }
                stage_expert_async(l, e, dst_gpu, b);
                ++copies; bytes_promoted += dev_layers[l].total_exp_bytes;
                if (cudaEventRecord(h_stage_done[b], tx) != cudaSuccess) { ok = false; break; }
                h_slot_ptr[flat] = dst_gpu;
                h_exp_to_slot[flat] = slot;
                h_slot_to_exp[slot] = flat;
                ++warmed;
            }
            // Queue ALL remaining ranked prefill-hot experts for zero-stall async background refill
            // during early decode commits (eliminates 3,300+ empty VRAM slots after wide prefill!).
            if (ok && exp_slots_used < exp_slot_count && hot_idx < hot.size()) {
                post_prefill_refill.reserve(std::min(hot.size() - hot_idx, exp_slot_count - exp_slots_used + 512));
                for (size_t k = hot_idx; k < hot.size(); ++k) {
                    post_prefill_refill.push_back(hot[k].second);
                }
            }
            if (ok && warmed > 0) {
                if (cudaMemcpyAsync(d_slot_ptr, h_slot_ptr.data(), h_slot_ptr.size() * sizeof(void *),
                                    cudaMemcpyHostToDevice, tx) != cudaSuccess) ok = false;
            }
        }
        if (cudaStreamSynchronize(tx) != cudaSuccess || upload_failed || !ok) {
            upload_failed = true;
            set_q4_err("Wide prefill failed. Reload the model.");
            return -1;
        }
        prof_warm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_w0).count();
        if (pf_prof) {
            fprintf(stderr, "[wizza] prefill profile: embed=%.1fms hc=%.1fms gdn=%.1fms qsa=%.1fms shexp=%.1fms dma_wait=%.1fms moe=%.1fms host_wait=%.1fms bg_dma=%.1fms warm=%.1fms\n",
                    prof_embed_ms, prof_hc_ms, prof_gdn_ms, prof_qsa_ms, prof_shexp_ms, prof_dma_ms, prof_moe_ms, prof_host_wait_ms, prof_bg_dma_ms, prof_warm_ms);
            if (pf_detail) {
                fprintf(stderr, "[wizza] prefill detail: gdn_proj=%.1f conv=%.1f wy+gate=%.1f gdn_out=%.1f | qsa_idx=%.1f topk=%.1f attn=%.1f qsa_out=%.1f | moe_gu=%.1f moe_dn=%.1f\n",
                        dt_gdn_proj, dt_gdn_conv, dt_gdn_wy, dt_gdn_out, dt_qsa_idx, dt_qsa_topk, dt_qsa_attn, dt_qsa_out, dt_moe_gu, dt_moe_dn);
                for (int k = 0; k < 4; ++k) if (ev_d[k]) cudaEventDestroy(ev_d[k]);
            }
            for (int l = 0; l < desc.n_layers && l < 64; ++l)
                for (int k = 0; k < 6; ++k) if (pe[l][k]) cudaEventDestroy(pe[l][k]);
        }
        fprintf(stderr, "[wizza] wide prefill rows=%d chunk=%d mt=%d waves=%d restored=%d warmed=%d full_tc=%d bins=%d\n",
                done, width, a.mt, a.n_wave_slots, cursor - warmed, warmed, int(use_full_tc), int(grouped));
        return done;
    }
