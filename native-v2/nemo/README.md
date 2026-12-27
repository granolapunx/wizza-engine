# NemoChonk Nano on Native HyperCore v2

This directory implements the 40-block NemoChonk Nano 95B-A7B decoder for Windows and Linux x64. The server loads `bin/nemo-native-v2/nemo.dll` on Windows or `bin/nemo-native-v2/nemo.so` on Linux in its own process. The standalone path does not spawn a GGUF worker or link to llama.cpp or GGML. Native v2 supplies the MoE reduction and quant format definitions. The model graph, HC3 state, recurrent kernels, indexer, routing, attention, KV and expert cache are specific to Nano. The Qwen and Flash executables are unchanged.

## Run from the Wizza directory

```bat
WIZZA.cmd nemo native
WIZZA.cmd nemo native --target "D:\models\NemoChonk-Nano-95B-A7B-IQ2_XXS.gguf"
WIZZA.cmd nemo native dflash2 pack
WIZZA.cmd nemo native dflash2 --target "D:\models\target.gguf" --draft "D:\models\draft.gguf"
```

Use one command at a time. With the DLL installed and AutoTune and Auto Pack enabled, the regular Nemo profile uses Native. The native command fails explicitly when its requirements are missing. The old workers remain available for regression tests. Restart a running local server to pick up changes. A separately installed desktop distribution needs the updated runtime files.

The server uses the configured context, user sampling parameters and requested output length. No new thinking or output budget is imposed. The target decides every generated token. On a new hardware, target, draft, runtime or context profile, AutoTune measures Direct, three DFlash2 windows and confidence-based verification using the same three local calibration prompts. It compares target IDs and selects a draft window only if pooled decode beats Direct by more than 2.5%. First startup can require two or three model loads. Later starts reuse the rates under `cache/nemo-autotune`. Delete the corresponding profile to remeasure. The 48-token probes are separate from chat. Set `WIZZA_NEMO_DFLASH2=0` or pass `--no-draft` for Direct, or use `WIZZA_NEMO_DFLASH2=1` for DFlash2 with confidence-based verification. In auto mode an incompatible or absent draft falls back to Direct. DFlash2 injects target states from blocks 1, 11, 20, 30 and 40.

## CPU scheduling and DFlash2

CUDA work uses a private blocking event while the host waits for a target pass or draft. Short commits keep their original synchronization. Set `WIZZA_NEMO_WAIT=spin` to compare the previous stream wait. The compact Q4_0 draft projects all five layers' committed keys and values together. The IQ2_S draft kernel shares weight decoding across four rows. Each transformer block still consumes the preceding block's hidden state.

For sampled top-k verification, the caller handles row zero. Up to three CPU workers can prepare later rows with the penalties for their exact accepted prefix. The caller consumes random draws in order and discards unused work after a mismatch. Greedy decoding, Direct mode and unrestricted top-k skip the pool. Set `WIZZA_NEMO_CPU_WORKERS` to 0 to disable or 1 through 3 to lower the maximum. The default uses the smaller of the available future rows and logical CPUs minus one, capped at three. Telemetry reports the configured ceiling in `cpu_sample_workers_max` and the synchronization policy in `gpu_wait_policy`. Worker count is a resource bound. AutoTune measures draft policies separately using greedy decoding.

## Target projection and expert cache

For device-resident target Q8_0 projections with widths divisible by 1,024, loading transposes each 32-block group into contiguous scale and DP4A word stripes in the existing device allocation. The GGUF and pack stay unchanged. There is no re-quantization. The scalar and batched paths use the same accumulation order. Host-mapped weights, embeddings and other formats retain their original layouts.

With up to 128 slots per MoE layer, one block checks the full set of routed IDs before evicting anything. A duplicate within the batch uses the first request's slot and issues no additional transfer. Hits receive a bounded recency bonus. The GPU ranks eviction candidates in parallel, breaking ties by slot number. Larger banks retain the ordered per-row selector to avoid quadratic ranking cost. Both paths protect every active expert until the forward pass is complete. The reported hit count includes reuse within a batch and speculative work on rejected rows.

At startup, small banks can borrow the unwritten ends of device-resident, non-wrapping target and draft KV allocations. The first 4,096 positions, host-mapped KV and sliding rings are excluded. Each slot stores the full original expert pair. The selector retires any slot overlapping the proposed batch, including rows the verifier might reject. Rewinding can make that storage eligible again, with a fresh transfer required after invalidation. The permanent pool still covers the maximum batch when all borrowed slots retire. Banks at or above 128 permanent slots skip borrowing.

Telemetry reports permanent slots in `expert_slots_fixed`, eligible temporary slots for the next scalar step in `expert_slots_extra` and their sum in `expert_slots_active`. A wider batch may have fewer available slots. `expert_spare_mib` is part of the existing KV allocation. `expert_cache_gib` counts permanent weight storage only.

Routed IQ2_XXS matrices with 768 or 4,096 input columns use fixed-length dot loops with the original reduction order. The CUDA test build compares packed sign arithmetic with the original byte subtraction across the full grid and sign table. It also checks fetch destinations, retirement and reuse of temporary slots at each batch width.

## CUDA batches

Prefill groups up to eight prompt tokens in Direct and four with the built-in draft. The final prompt token produces logits. Each layer processes rows together while convolution and recurrent updates keep causal order. An expert cache epoch protects every selected slot until all rows finish. The runtime uses scalar work for the tail, across the sparse attention boundary and when the estimated workspace or cache cannot fit the full batch.

The draft CUDA graph processes the model’s four internal positions together. The target still scores all 262,144 vocabulary entries. For the next proposal, the draft scores 65,536 entries on GPU. The first 32,768 are fixed. The other 32,768 are the four highest target scores per group of 28 remaining tokens. Verification saves one map per row. Only the last committed row supplies the next map. Ranking and the selector translate local indices back to vocabulary IDs before embedding.

The confidence policy estimates the probability of each proposed token from the selector's top 32 scores. Each CUDA graph returns up to three IDs and their scores to the host. When the cumulative product falls below 0.5 the verifier skips that proposal and all later guesses. Skipping every guess triggers a single target step. This threshold controls computation only. No threshold accepts tokens, alters the target distribution or ends a response. The other three modes begin at the measured window and adjust it every 16 full blocks. All modes shrink near boundaries. A target pass evaluates the anchor and its candidates. Sampling consumes the target distributions in order and stops on the first rejection. A fully accepted block supplies an extra target token. The runtime commits the selected convolution and recurrent checkpoint, overwrites any discarded attention positions on the next pass and inserts only committed states in the draft ring.

The telemetry panel shows prompt positions processed plus output tokens for the current or most recent request. KV allocation remains available separately. Expert hits include all physical lookups for that request, including speculative work. Direct mode displays Off. Draft mode displays the ratio of accepted to offered candidates. The native fields include prefill_batch_size, verification_batch_size, prefill_batches, verification_batches, context_used, nemo_tuning, draft_window and draft_window_histogram. The rates in nemo_tuning use key 0 for Direct and keys 1 through 3 for proposal counts. The confidence key describes the per-step policy. The draft_scalar_steps field counts proposals where the target generated the next token on its own. Acceptance counts only guesses submitted for verification. Compare pooled throughput as the number offered can differ.

## Memory and quantization

Auto Pack validates shard ranges and the 56 projection offsets in `experts.ncidx`. Small dense weights come from the existing aligned pool. The model file stays unchanged. One stream fetches cache misses from pinned host memory while another computes attention and shared layers. The cache is sized from actual free VRAM and exact per-expert tensor strides. KV storage is FP16. Model weights are not requantized. Fast quantized dot products use dynamically quantized activations. Other projection formats use the generated dequantization kernels. Results need not be bit-identical to the former backend.

One visible GPU, CUDA SM 75 or newer, enough host RAM for the pinned experts and enough VRAM for the minimum working set are required. For the IQ2_XXS checkpoint the expert weights alone are about 22 GiB. Larger quantizations can need much more. A compatible GPU alone cannot guarantee a model fits. The graph expects the shapes in `layout.json`, FP16 HC mixing and supported floating point norms. The draft must match the tokenizer and TensorFold layout. The 30 projection types are defined in `server/wizza_nemo.py`. This decoder uses one visible GPU. See [Linux source build](../../docs/linux-source.md) for build and test commands.

## Build and test

Use a VS 2022 x64 development shell, CUDA 12.9 and the Wizza Python environment with NumPy and regex. The build uses the current Native v2 source tree. The isolated projection test also uses the old CPU DLL as an independent oracle. Run from the Wizza root.

```bat
python native-v2\nemo\build.py
python native-v2\nemo\build.py --test
python native-v2\nemo\test_pairs.py
python native-v2\nemo\test_sparse.py
python native-v2\nemo\test_target.py
python native-v2\nemo\test_workers.py
python native-v2\nemo\test_batches.py "D:\models\NemoChonk-Nano-95B-A7B-IQ2_XXS.gguf" --long
python -B -m unittest discover -s native-nemo
```

For the live test, start the model, leave the API idle and run `python native-v2\nemo\replay.py results.json --port 8090`. Use a fresh output name. This exercises 12 short prompts with low effort and greedy sampling. It inspects the Python answer as syntax and never executes it. The separate long-input test crosses the 2,048-token indexer threshold. The configured context is not a measured long-context throughput result.


The optional batch test requires the matching built-in draft pack, NumPy and an idle GPU with sufficient memory. It forces all nine verification width and prefix combinations and compares full target logits and the next proposals. The long check also crosses the indexer threshold and wraps the 4,096-token draft ring. Its 48-token comparison window applies only to the test.
