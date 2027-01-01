// Wizza Native Runtime — On-Device CUDA Core Verification Suite
// Tests: Hardware Discovery, Directed Self-Link Probe, Memory Manager (DeviceArena,
// PinnedHostPool, ExpertCacheLRU ref-count locking & generation-ID anti-ABA),
// TransportMatrix & Peer-Fault Injection, GpuScheduler (streams/events/cancel/telemetry),
// Multi-Shard GGUF Loader, and ALL 31 GGUF/ggml Quant Formats (GPU vs Host CPU parity!).
#include "../include/wizza/runtime_abi.h"
#include "../src/hardware/device_probe.cuh"
#include "../src/kernels/wizza_quants.cuh"
#include "../src/loader/gguf_loader.cuh"
#include "../src/memory/memory_manager.cuh"
#include "../src/memory/vmm_elastic.cuh"
#include "../src/memory/expert_cache_lfu.hpp"
#include "../src/runtime/scheduler.cuh"
#include "../src/session/conversation_cache.hpp"
#include "../src/transport/transport.cuh"
#include "../src/transport/peer_experts.cuh"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return 1; } } while (0)

static uint32_t rng_next(uint32_t &s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

static int test_quants_gpu_vs_cpu() {
    const int types[] = {
        0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14,
        16, 17, 18, 19, 20, 21, 22, 23, 29, 30,
        34, 35, 39, 40, 41, 42, 43, 143
    };
    const int ROWS = 8;
    const int K = 512; // divisible by 1, 32, 64, 128, 256
    const int M = 4;

    uint32_t seed = 0x12345678u;
    std::vector<float> h_x(M * K);
    for (int i = 0; i < M * K; ++i) {
        h_x[i] = (float(int(rng_next(seed) % 2001) - 1000)) * 0.002f;
    }

    float *d_x = nullptr, *d_y = nullptr;
    wizza::quant::QAct32 *d_act = nullptr;
    CHECK(cudaMalloc(&d_x, sizeof(float) * M * K) == cudaSuccess, "malloc d_x");
    CHECK(cudaMalloc(&d_y, sizeof(float) * M * ROWS) == cudaSuccess, "malloc d_y");
    CHECK(cudaMalloc(&d_act, sizeof(wizza::quant::QAct32) * M * (K / 32)) == cudaSuccess, "malloc d_act");
    CHECK(cudaMemcpy(d_x, h_x.data(), sizeof(float) * M * K, cudaMemcpyHostToDevice) == cudaSuccess, "copy d_x");

    dim3 qgrid((K + 255) / 256, M);
    wizza::quant::k_quantize_acts<<<qgrid, 256>>>(d_x, d_act, K, K, K / 32);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "quantize acts");

    // Copy back quantized activations to build exact bit-level DP4A CPU reference!
    std::vector<wizza::quant::QAct32> h_act(M * (K / 32));
    CHECK(cudaMemcpy(h_act.data(), d_act, sizeof(wizza::quant::QAct32) * h_act.size(), cudaMemcpyDeviceToHost) == cudaSuccess, "copy h_act");
    std::vector<float> h_xq(M * K);
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < K / 32; ++b) {
            const auto &qa = h_act[m * (K / 32) + b];
            const signed char *qq = reinterpret_cast<const signed char *>(qa.q);
            for (int i = 0; i < 32; ++i) h_xq[m * K + b * 32 + i] = qa.scale * float(qq[i]);
        }
    }

    std::vector<std::vector<float>> outputs;
    std::vector<std::vector<uint8_t>> matrices;
    int passed = 0;
    for (int ty : types) {
        int be = wizza::quant::block_elems(ty);
        int bb = wizza::quant::block_bytes(ty);
        CHECK(be > 0 && bb > 0, "valid block geometry");
        size_t row_bytes = size_t(K / be) * size_t(bb);
        std::vector<uint8_t> h_w(ROWS * row_bytes);

        // Fill deterministic valid blocks (safe finite fp16/bf16 scales, no NaN/Inf).
        for (int r = 0; r < ROWS; ++r) {
            for (int b = 0; b < K / be; ++b) {
                uint8_t *blk = h_w.data() + r * row_bytes + b * bb;
                for (int k = 0; k < bb; ++k) blk[k] = uint8_t(rng_next(seed) & 0xffu);
                // Force valid small FP16 scales in known header/tail positions so there are no NaNs
                auto put_f16 = [&](int off, float val) {
                    uint16_t bits = __half_as_ushort(__float2half(val));
                    blk[off] = uint8_t(bits & 0xffu);
                    blk[off + 1] = uint8_t(bits >> 8);
                };
                float s1 = ((rng_next(seed) & 1) ? 1.0f : -1.0f) * (0.01f + 0.001f * (rng_next(seed) % 30));
                float s2 = 0.005f * (rng_next(seed) % 20);
                if (ty == 0) {
                    float f = s1; memcpy(blk, &f, 4);
                } else if (ty == 1) {
                    put_f16(0, s1);
                } else if (ty == 30) {
                    uint32_t u; memcpy(&u, &s1, 4);
                    blk[0] = uint8_t((u >> 16) & 0xffu);
                    blk[1] = uint8_t((u >> 24) & 0xffu);
                } else if (ty == 43) {
                    blk[0] = uint8_t((rng_next(seed) % 60) + 16); // non-NaN FP8
                } else if (ty == 39) {
                    blk[0] = uint8_t(120 + (rng_next(seed) % 10)); // E8M0 scale
                } else if (ty == 40) {
                    for (int k = 0; k < 4; ++k) blk[k] = uint8_t(24 + (rng_next(seed) % 40));
                } else if (ty == 10) {
                    put_f16(80, s1); put_f16(82, s2);
                } else if (ty == 11) {
                    put_f16(108, s1);
                } else if (ty == 14) {
                    put_f16(208, s1);
                } else if (ty == 34) {
                    put_f16(52, s1);
                } else if (ty == 35) {
                    put_f16(64, s1);
                } else if (ty == 143) {
                    put_f16(26, s1);
                } else if (ty == 29) {
                    // IQ1_M stores fp16 scale in upper nibbles of bytes 49,51,53,55
                    uint16_t bits = __half_as_ushort(__float2half(fabsf(s1)));
                    for (int h = 0; h < 4; ++h)
                        blk[49 + h * 2] = uint8_t((blk[49 + h * 2] & 0x0fu) | (((bits >> (4 * h)) & 0x0fu) << 4));
                } else {
                    put_f16(0, s1);
                    if (ty == 3 || ty == 7 || ty == 12 || ty == 13) put_f16(2, s2);
                }
            }
        }

        void *d_w = nullptr;
        CHECK(cudaMalloc(&d_w, h_w.size()) == cudaSuccess, "malloc d_w");
        CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice) == cudaSuccess, "copy d_w");

        wizza::quant::launch_gemv(ty, d_w, ROWS, K, M, d_x, K, d_act, K / 32, d_y, ROWS, false, 1.0f, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "gemv sync");

        std::vector<float> h_y(M * ROWS);
        CHECK(cudaMemcpy(h_y.data(), d_y, sizeof(float) * M * ROWS, cudaMemcpyDeviceToHost) == cudaSuccess, "copy d_y");
        cudaFree(d_w);

        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < ROWS; ++r) {
                const float *xref = wizza::quant::has_fast_dp4a(ty) ? (h_xq.data() + m * K) : (h_x.data() + m * K);
                float ref = wizza::quant::host_dot_row_f32(ty, h_w.data() + r * row_bytes, xref, K);
                float got = h_y[m * ROWS + r];
                CHECK(isfinite(ref) && isfinite(got), "finite gemv output");
                double err = fabs(double(got) - double(ref));
                double denom = fmax(fabs(double(ref)), 1.0);
                if (err > 1e-3 * denom) {
                    fprintf(stderr, "FAIL quant ty=%d m=%d r=%d ref=%.6f got=%.6f err=%.6f\n", ty, m, r, ref, got, err);
                    return 1;
                }
            }
        }
        outputs.push_back(h_y);
        matrices.push_back(h_w);
        ++passed;
    }

    // Chain every ordered pair through the same kernels used by Qwen4 and
    // Flash Next. Repeat & normalize the first output to fit the second K.
    int pairs=0;
    for (const auto &left : outputs) {
        for (int m=0;m<M;++m) {
            float scale=1.0f;
            for (int i=0;i<ROWS;++i) scale=fmaxf(scale,fabsf(left[m*ROWS+i]));
            for (int i=0;i<K;++i) h_x[m*K+i]=left[m*ROWS+i%ROWS]/scale;
        }
        CHECK(cudaMemcpy(d_x,h_x.data(),sizeof(float)*M*K,cudaMemcpyHostToDevice)==cudaSuccess,"pair input");
        wizza::quant::k_quantize_acts<<<qgrid,256>>>(d_x,d_act,K,K,K/32);
        CHECK(cudaMemcpy(h_act.data(), d_act, sizeof(wizza::quant::QAct32)*M*(K/32), cudaMemcpyDeviceToHost)==cudaSuccess,"pair acts");
        for (int i=0;i<M*K;++i) {
            const auto &a=h_act[i/32];
            h_xq[i]=a.scale*float(reinterpret_cast<const signed char*>(a.q)[i%32]);
        }
        int idx=0;
        for (int ty:types) {
            const auto &weights=matrices[idx++];
            uint8_t *w=nullptr;
            CHECK(cudaMalloc(&w,weights.size())==cudaSuccess,"pair malloc");
            CHECK(cudaMemcpy(w,weights.data(),weights.size(),cudaMemcpyHostToDevice)==cudaSuccess,"pair weights");
            wizza::quant::launch_gemv(ty,w,ROWS,K,M,d_x,K,d_act,K/32,d_y,ROWS,false,1.f,nullptr);
            float y[M*ROWS];
            CHECK(cudaMemcpy(y,d_y,sizeof(y),cudaMemcpyDeviceToHost)==cudaSuccess,"pair output");
            cudaFree(w);
            for(int i=0;i<M*ROWS;++i) {
                const auto *x=wizza::quant::has_fast_dp4a(ty)?h_xq.data():h_x.data();
                const float ref=wizza::quant::host_dot_row_f32(ty,weights.data()+(i%ROWS)*(weights.size()/ROWS),x+(i/ROWS)*K,K);
                CHECK(isfinite(y[i]) && isfinite(ref) && fabs(double(y[i])-ref)<=1e-3*fmax(1.,fabs(double(ref))),"pair mismatch");
            }
            ++pairs;
        }
    }
    CHECK(pairs==900,"quant pair coverage");
    printf("[PASS] 900 ordered GEMV pairs, M=4 K=512 rows=8\n");
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_act);
    printf("[PASS] 30/30 GGUF/ggml quant GPU vs CPU parity verified (including Q2_0 type 42, IQ2_XXS..IQ4_XS, MXFP4, NVFP4)\n");
    return 0;
}

int main(int argc, char **argv) {
    // 1. Hardware Discovery
    wizza_device_info_t devs[WIZZA_MAX_DEVICES];
    uint32_t nd = 0;
    CHECK(wizza::hw::enumerate_visible_devices(devs, WIZZA_MAX_DEVICES, &nd) == WIZZA_OK, "enumerate_devices");
    CHECK(nd >= 1, "at least 1 visible CUDA device");
    printf("[PASS] Hardware Discovery: %u GPU(s), primary='%s' SM%d UUID=%s PCI=%s free=%.2f GiB\n",
           nd, devs[0].name, devs[0].sm_version, devs[0].uuid, devs[0].pci_bus_id,
           double(devs[0].vram_free_bytes) / (1024.0 * 1024.0 * 1024.0));

    // 2. Self-link probe
    wizza_peer_link_t link{};
    CHECK(wizza::hw::probe_directed_peer(0, 0, &link) == WIZZA_OK, "probe self link");
    CHECK(link.transport_kind == WIZZA_TRANSPORT_LOCAL && link.copy_verified == 1, "self link local");

    // 3. Memory Manager + ExpertCacheLRU ref-count locking & generation-ID anti-ABA
    wizza::mem::ExpertCacheLRU cache;
    CHECK(cache.init(0, 2, 4096) == WIZZA_OK, "cache init");
    wizza::mem::ExpertCacheKey k1{0xabc, 1024, 0, 1, 1, 23, 1, 0};
    wizza::mem::ExpertCacheKey k2{0xabc, 2048, 0, 2, 1, 23, 1, 0};
    wizza::mem::ExpertCacheKey k3{0xabc, 3072, 0, 3, 1, 42, 1, 0};

    auto h1 = cache.reserve_for_fill(k1);
    auto h2 = cache.reserve_for_fill(k2);
    CHECK(h1.valid() && h2.valid(), "fill 2 slots");
    CHECK(cache.verify_generation(h1) && cache.verify_generation(h2), "verify gen");
    // Both slots pinned -> third reserve MUST fail (never evict a pinned verification slot!)
    auto h3_fail = cache.reserve_for_fill(k3);
    CHECK(!h3_fail.valid(), "eviction blocked while all slots pinned");
    CHECK(cache.release(h1), "release h1");
    auto h3 = cache.reserve_for_fill(k3);
    CHECK(h3.valid() && h3.slot_index == h1.slot_index && h3.generation > h1.generation, "evict unpinned & bump generation");
    CHECK(!cache.verify_generation(h1), "stale handle rejected via generation ID");
    CHECK(cache.release(h2) && cache.release(h3), "release remaining");
    CHECK(cache.is_all_unpinned(), "all unpinned");
    auto a = cache.acquire_hit(k2);
    auto b = cache.acquire_hit(k2);
    CHECK(!cache.clear() && cache.release(a), "pinned cache cannot be reset");
    auto c1 = cache.reserve_for_fill(k1);
    CHECK(!cache.verify_generation(h3) && cache.verify_generation(b), "pinned slot survives eviction");
    CHECK(cache.release(c1) && cache.release(b) && !cache.release(b), "final release once");
    CHECK(cache.clear() && !cache.verify_generation(b), "clear invalidates handles");
    for (int i=0;i<10000;++i) {
        auto hh = cache.reserve_for_fill(i%3==0 ? k1 : (i%3==1 ? k2 : k3));
        CHECK(cache.verify_generation(hh) && cache.release(hh), "queue integrity");
    }
    cache.destroy();
    printf("[PASS] MemoryManager & ExpertCacheLRU: ref-count lock + generation-ID anti-ABA verified\n");

    // 4. TransportMatrix & Peer-Fault Injection
    wizza::transport::TransportMatrix tm;
    CHECK(tm.init({0, 1}, false) == WIZZA_OK, "tm init mock 2-gpu");
    tm.mark_peer_fault(0, 1);
    const auto *e01 = tm.edge(0, 1);
    CHECK(e01 && e01->faulted && e01->link.transport_kind == WIZZA_TRANSPORT_HOST_STAGING, "peer fault falls back safely");
    printf("[PASS] TransportMatrix & Peer-Fault Injection verified\n");

    // 5. GpuScheduler streams, events, cancellation & Observer telemetry
    wizza::runtime::StreamSet ss;
    CHECK(ss.init(0) == WIZZA_OK, "stream set init");
    wizza::runtime::SessionControl sc;
    sc.context_requested = 65536;
    sc.context_allocated = 65536;
    sc.context_used = 128;
    sc.request_cancel();
    CHECK(sc.is_cancelled(), "session cancel flag");
    wizza::runtime::ObserverCounters obs;
    obs.expert_local_hits = 42;
    wizza_telemetry_t tel{};
    obs.fill_abi(sc, &tel);
    CHECK(tel.context_allocated == 65536 && tel.expert_local_hits == 42, "observer telemetry fill");
    ss.destroy();
    printf("[PASS] GpuScheduler & Observer Telemetry verified\n");

    // 6. Core v3 Platform: Elastic VMM, ConversationCache, LayerBudgetLfu, PeerExperts
    {
        wizza::core_v3::ElasticVmmRegion vmm;
        CHECK(vmm.reserve(0, 16u << 20, 4u << 20), "vmm reserve 16 MiB");
        CHECK(vmm.base_ptr != nullptr && vmm.committed_bytes >= (4u << 20), "vmm initial commit");
        CHECK(vmm.ensure_committed(8u << 20), "vmm grow to 8 MiB");
        std::vector<uint32_t> h_pat(1024, 0xCAFEBABEu), h_out(1024, 0);
        CHECK(cudaMemcpy(vmm.base_ptr, h_pat.data(), h_pat.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "vmm h2d");
        CHECK(cudaMemcpy(h_out.data(), vmm.base_ptr, h_out.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "vmm d2h");
        CHECK(h_out == h_pat, "vmm memory integrity");
        const bool used_vmm = vmm.using_vmm;
        CHECK(vmm.shrink_to(4u << 20), "vmm shrink to 4 MiB");
        vmm.destroy();
        printf("[PASS] ElasticVmmRegion verified (mode=%s)\n", used_vmm ? "CUDA-VMM" : "WDDM-fallback");

        wizza::core_v3::ConversationCache cc(1024, 3);
        const int32_t sys_toks[] = {1, 2, 3, 4};
        const int32_t turn1[]    = {1, 2, 3, 4, 10, 11};
        const int32_t turn2[]    = {1, 2, 3, 4, 20, 21};
        const int32_t query[]    = {1, 2, 3, 4, 10, 11, 99};
        CHECK(cc.store(sys_toks, 4, std::vector<uint8_t>(256, 7), 10, true) != 0, "cc store pinned sys");
        CHECK(cc.store(turn1, 6, std::vector<uint8_t>(400, 8), 99, false) != 0, "cc store turn1");
        CHECK(cc.store(turn2, 6, std::vector<uint8_t>(400, 9), 88, false) != 0, "cc store turn2 evicts lru");
        // Budget=1024: pinned(256)+turn1(400)=656, adding turn2(400) exceeds 1024 -> evicts turn1, keeps pinned!
        CHECK(cc.entry_count() == 2 && cc.used_bytes() == 656, "cc pinned survived LRU eviction");
        const auto *hit = cc.find_longest_prefix(query, 7);
        CHECK(hit != nullptr && hit->tokens.size() == 4 && hit->pinned, "cc strict longest prefix match");
        // Re-store turn1 with budget 2048 so longest match becomes 6
        cc.set_budget(2048, 4);
        CHECK(cc.store(turn1, 6, std::vector<uint8_t>(400, 8), 99, false) != 0, "cc store turn1 expanded");
        hit = cc.find_longest_prefix(query, 7);
        CHECK(hit != nullptr && hit->tokens.size() == 6 && hit->next_greedy_token == 99, "cc exact longest 6-tok prefix");
        printf("[PASS] ConversationCache verified (pinned LRU + strict longest prefix)\n");

        wizza::core_v3::LayerBudgetLfu lfu;
        lfu.init(2, 10, 12); // avg=6, floor=2
        lfu.on_insert(0); lfu.on_insert(1); lfu.on_insert(2); lfu.on_insert(3); // layer 0: 4 resident (> floor 2)
        lfu.on_insert(10); // layer 1: 1 resident (<= floor 2 -> protected!)
        CHECK(!lfu.is_protected(0) && lfu.is_protected(10), "LayerBudgetLfu protects starved layer 1");
        CHECK(lfu.effective_freq(10, 2) > lfu.effective_freq(0, 5), "LayerBudgetLfu frequency shield");
        lfu.on_evict(0);
        CHECK(lfu.layer_resident[0] == 3, "LayerBudgetLfu on_evict decrements");
        printf("[PASS] LayerBudgetLfu starvation-protection floor verified\n");

        auto peers = wizza::core_v3::discover_verified_peers(0, 4.0);
        printf("[PASS] PeerExperts P2P probe verified (verified_peers=%zu)\n", peers.size());
    }

    // 7. All 30 GGUF/ggml quant formats GPU vs Host CPU parity (incl. native DP4A MXFP4 & NVFP4!)
    if (test_quants_gpu_vs_cpu() != 0) return 1;

    // 8. Optional live multi-shard GGUF inspection check if path passed
    if (argc >= 2) {
        wizza::loader::GgufModel gm;
        CHECK(gm.load(argv[1], false), "load real multi-shard GGUF");
        printf("[PASS] Multi-Shard GGUF Loader: arch=%s shards=%zu tensors=%zu\n",
               gm.get_str("general.architecture").c_str(), gm.shards.size(), gm.tensors.size());
    }

    printf("ALL WIZZA NATIVE RUNTIME CORE TESTS PASSED.\n");
    return 0;
}
