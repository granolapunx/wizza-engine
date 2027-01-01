# Native Qwen and Flash Next CUDA pipeline

The target DLL is shared by the 40 and 48 layer Qwen-family models. It uses local GGUF readers, kernels and Wizza's own CPU and CUDA routing. It has no runtime dependency on Strata or llama.cpp. The new headers are included by Qwen only. Muse and Nemo keep their existing model binaries and dispatch functions. The shared host supports cancellation, and the new speculative sequence API is restricted to the two Qwen families.

## Execution

The decoder retains the existing per-width dispatch race, CPU worker calibration and L2 timing. The race selects eager, layer graph or trunk execution for compatible weights. The CPU path can still execute unsupported GPU mixtures. No new architecture name or quant-pair allowlist is required. A successful build for an architecture is separate from machine-level qualification.

| Component | Implementation and control |
| --- | --- |
| Route history | `WIZZA_Q4_LEARN=1` writes an atomic STRP sidecar under the log directory, scoped to the target and pack metadata. The source profile stays intact. Committed routes from prefill and accepted rows are counted. |
| Promotion | `WIZZA_Q4_LFU=1` uses integer decay and separate small and large victim queues. `WIZZA_Q4_SWAP` sets the upper bound for two commits, 0 to 192, default 32. Promotions use the transfer stream. |
| HC | `WIZZA_HC_FUSE=0` disables fused BF16 up projection and stream mixing. The other HC operations remain separate. `WIZZA_HC_Q8=1` is an optional precision change on compatible packed weights. |
| Selector | `WIZZA_Q4_COMPACT_DRAFT=0` disables compact predecessor and successor rows. The current anchor is staged separately, including anchors outside the draft vocabulary. |
| Draft graph | `WIZZA_Q4_DRAFT_GRAPH=0` disables graph capture of the proposal, subset head and selector. Target verification is still required. |
| Handoff | `WIZZA_Q4_MAILBOX=1` enables a mapped single-producer exchange on the full trunk. A watchdog fails the call on timeout. It does not pipeline independent requests. |
| Large pages | `WIZZA_Q4_LARGE_DMA=1` tries direct CUDA registration only after an existing large-page allocation succeeds. Otherwise transfers retain pinned staging. No OS privileges are changed. |
| Hybrid routing | `WIZZA_Q4_SPLIT=3` experimentally stages up to two heavily reused cold experts per layer outside full graph mode. Each task runs exactly once. Transfer speed and CPU bandwidth can contend. |
| Wide prefill | `WIZZA_Q4_PREFILL_ROWS=4096` opts in above 1024 input tokens. A bounded workspace borrows local fixed slots and restores their contents before decode. The final rows use the normal output head. Peer cache mode and incompatible expert types skip this path. |
| GDN | `WIZZA_Q4_COLUMN_GDN=1` tests column-parallel recurrence for 128-wide heads. The tensor prefill path carries state through consecutive chunks up to 128 rows. |
| QSA | Layer-major attention processes up to 128 rows using original causal boundaries, compression order and top-group selection. Tensor prefill (`WIZZA_Q4_PREFILL_TC=1`) uses BF16 inputs and FP32 accumulation for eligible HC and GDN products on SM80+. This may change model output. |
| KV | `WIZZA_Q4_KV=int8` or `auto-int8` opts into reduced precision. FP16 remains the default. |

Do not infer speed gains from the controls. Learned placement can change which backend evaluates a routed expert. Exact equality of a final answer on one task is insufficient to establish identical sampling. Wide staging can increase memory traffic. The aggressive settings require local A/B measurement and remain disabled by default.

## Verification and scheduling

The execution DLL owns request-local speculative history. A lookup requires two matching continuations of the last five token IDs. Every proposal goes through the target. History is cleared on a new request, re-entry from direct mode, and at the 8,192-entry storage boundary. The index never limits generation. A failed lookup pauses reuse. A caller may send cancellation from the pipe thread while the CUDA owner finishes its current round. The existing API and the sampled path stay available.

The layer dispatcher starts verification with a prefix graph for eligible weights. Once the cache has warmed, it alternates three execution paths and compares their medians. It can measure again when a request spends enough time in a longer context band. A graph key includes the QSA bucket, width, tap mode, verification phase, handoff mode and state parity. Graph residency is bounded. Repeated keys can displace cold entries after the cache fills.

| Control | Default | Scope |
| --- | --- | --- |
| `WIZZA_NATIVE_BURST` | 1 | Greedy requests with native lookup. Two rounds at most after calibration when mean latency is below 45 ms. Set to 0 for a single round with the Python lookup index. |
| `WIZZA_Q4_PROBE_BACKOFF` | 1 | Postpone direct and short-width probes during sustained high full-width acceptance. A drop in throughput or acceptance restores the shorter interval. |
| `WIZZA_COMMIT_GRAPH` | 1 | Reuse partial commit graphs by accepted count and recurrent buffer parity. |
| `WIZZA_Q4_ROUTE_GRAPH` | 1 | Combine the previous CPU return, injection and next router copy on eligible prefix graphs. Split transfers, post-mean taps, single-row and mapped signalling retain their own fences. |
| `WIZZA_Q4_TILE_CACHE` | 1 | Unpack dense QSA and GDN matrices into existing BF16 scratch once per layer if space allows. The streamed path handles the rest. |
| `WIZZA_Q4_ORDERED` | 0 | On wide grouped Tensor Core prefill, sort contributions by expert and combine FP32 rows in a fixed order. Use this for repeatability checks. The default grouped scatter uses floating-point atomics and can vary between runs. |
| `WIZZA_Q4_EXPERT_FORK` | 0 | Optional CUDA stream for the shared projection with separate scratch on supported batches. |
| `WIZZA_EXPERT_PANELS` | 0 | Optional parallel expert down projection and ordered sum on supported shapes. |

Set environment variables before model load. The host and plugin must be built from compatible sources. Use the full token sequence, the final structured answer, timing and cache reuse together for qualification. Comparing only the top token of a long prefill can conceal changes in the logits.

## Validation

Use a separate build directory or worktree before running `native-v2/qwen4/build.py --pipeline`. Building directly in the installation replaces the existing optional pipeline binary. Use `tests/qwen_tiles_test.cu` for the GDN reference comparison and WMMA identity test. Use `tests/qualify_qwen.py --reference old.json --candidate new.json` for paired JSON64 results. Both inputs must use the same workload, packs, hardware and protocol. The check rejects changed token sequences, poor scores, cache reuse and speed regressions. It never installs binaries. Outputs and thinking limits remain under the calling client's control.
