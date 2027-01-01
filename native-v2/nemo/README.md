# Wizza Nano | NemoChonk Nano 95B-A7B

Wizza runs the 40-block model in process through bin/nemo-native-v2/nemo.dll on Windows or nemo.so on Linux. The Nano directory supplies CUDA kernels for the model, recurrent state, attention, routed experts, verification, draft ranking and GGUF weight decoding. The Python layer handles model validation, tokenization, sampling and scheduling. It shares Wizza's Python pack and hardware helpers.

## Scope and provenance

This build requires the NVIDIA CUDA toolchain and driver, C++ standard library, Python, NumPy and regex. It does not require an external inference worker, CUB sort, or native-v2/engine headers. GGUF IQ codebook data retains the upstream notices in GGUF-NOTICE.txt. Test fingerprints come from CPU-decoded deterministic inputs. This is an independent build of the existing Wizza implementation. Prior source access and retained data preclude a formal clean-room provenance claim.

For standalone streaming, run the following from the Wizza root.

    python -X utf8 native-v2/nemo/run_nano.py "D:/models/nano.gguf" "What is 17 times 8?" --context 65536

The CLI defaults to direct greedy decoding. Use --draft pack for the bundled DFlash2 or use the server for AutoTune. The context and model stop tokens determine generation length.

## File-backed experts and verification

For a partially pinned model, the cache can lend slots from pinned layers to the more expensive file-backed layers. On a miss, persistent readers stage only the routed up/down ranges. Windows also gets a best-effort prefetch hint. The GPU still evaluates the selected experts. File readers are separate from CPU math workers.

For comparisons, set WIZZA_NEMO_READERS to 1 through 8 (default one per three logical processors, up to six). Set WIZZA_NEMO_NO_HINT=1 to skip the Windows hint, WIZZA_NEMO_FLAT_CACHE=1 to disable file-weighted placement, or WIZZA_NEMO_CLASSIC_MX=1 to use the older MX path. Unset variables to restore defaults.

Confidence mode uses the actual number of matches, including empty proposals. After six low-yield attempts, it can take 4, 8 or 16 ordinary target steps before retrying. Explicit numeric windows bypass pacing. Calibration leaves the saved placement unchanged, and the selected fixed window stays fixed during chat. CLI --draft pack uses confidence up to three. Decode throughput excludes the first token and its latency.

## Run from the Wizza directory

```bat
WIZZA.cmd nemo native
WIZZA.cmd nemo native --target "D:\models\NemoChonk-Nano-95B-A7B-IQ2_XXS.gguf"
WIZZA.cmd nemo native dflash2 pack
WIZZA.cmd nemo native dflash2 --target "D:\models\target.gguf" --draft "D:\models\draft.gguf"
```

The regular Nemo profile and the native command require Wizza Nano ABI 1. Missing or mismatched binaries fail explicitly. Disabling Auto Pack requires a matching pack on disk. The CLI uses the same Nano library as Desktop. The cuda and hypercore aliases use native AutoTune. The hybrid alias requests native DFlash2 without an N-gram worker. Use --target GGUF to pick a specific quant and --no-draft for Direct. Restart any running server after updating the native library and Python files together.

The server uses the configured context, user sampling parameters and requested output length. No new thinking or output budget is imposed. The target decides every generated token. On a new hardware, target, draft, runtime or context profile, AutoTune measures Direct, DFlash2 windows 1, 2, 3 and 8, and confidence-based verification up to 3 or 8 using the same three local calibration prompts. It compares target IDs and selects a draft window only if pooled decode beats Direct by more than 2.5%. First startup can require two or three model loads. Later starts reuse the rates under `cache/nemo-autotune`. Delete the corresponding profile to remeasure. The 48-token probes are separate from chat. Set `WIZZA_NEMO_DFLASH2=0` or pass `--no-draft` for Direct, or use `WIZZA_NEMO_DFLASH2=1` for DFlash2 with confidence-based verification. In auto mode an incompatible or absent draft falls back to Direct. DFlash2 injects target states from blocks 1, 11, 20, 30 and 40.

## CPU scheduling and DFlash2

AutoTune compares GPU execution with a CPU worker pool for cold MXFP4 up/down pairs on AVX2/FMA hosts. The CPU computes one unique cold expert per eligible layer while CUDA processes attention and the other experts. The activation and final reduction stay on CUDA. AutoTune enables the split only for a matching token sequence and a measured gain above 2.5%. Other quant pairs stay on CUDA. For diagnostics set WIZZA_NEMO_CPU_EXPERTS to 0 for GPU only or 1 to 16 for an explicit worker count. WIZZA_NEMO_DFLASH_WINDOW=8 selects a fixed eight-token proposal when a compatible draft is enabled. Leave both variables unset for normal calibration.

The verified pack supplies expert offsets. Aggregate demand in cache/nemo-layout guides assignment of pinned layers, residual slots and temporary slots on later loads. Projection pairs stay together and every layer retains its original router, top ten experts and residual order. The profile stores 40 counters without prompt text.


CUDA work uses a private blocking event while the host waits for a target pass or draft. Short commits keep their original synchronization. Set `WIZZA_NEMO_WAIT=spin` to compare the previous stream wait. The compact Q4_0 draft projects all five layers' committed keys and values together. The IQ2_S draft kernel shares weight decoding across four rows. Each transformer block still consumes the preceding block's hidden state.

For sampled top-k verification, the caller handles row zero. Up to three CPU workers can prepare later rows with the penalties for their exact accepted prefix. The caller consumes random draws in order and discards unused work after a mismatch. Greedy decoding, Direct mode and unrestricted top-k skip the pool. Set `WIZZA_NEMO_CPU_WORKERS` to 0 to disable or 1 through 3 to lower the maximum. The default uses the smaller of the available future rows and logical CPUs minus one, capped at three. Telemetry reports the configured ceiling in `cpu_sample_workers_max` and the synchronization policy in `gpu_wait_policy`. Worker count is a resource bound. AutoTune measures draft policies separately using greedy decoding.

## Target projection and expert cache

For device-resident target Q8_0 projections with widths divisible by 1,024, loading transposes each 32-block group into contiguous scale and DP4A word stripes in the existing device allocation. The GGUF and pack stay unchanged. There is no re-quantization. The scalar and batched paths use the same accumulation order. Host-mapped weights, embeddings and other formats retain their original layouts.

With up to 128 slots per MoE layer, one block checks the full set of routed IDs before evicting anything. A duplicate within the batch uses the first request's slot and issues no additional transfer. The GPU tracks a reuse deadline per expert within each request. Each batch contributes at most one vote per expert, with a maximum lifetime of 32 cache epochs. Quick reuse earns a bounded retention bonus even if an expert was evicted. For an active MXFP4 CPU split, a unique cold miss is assigned to the CPU before ranking victims. That work consumes no GPU slot and still counts as a cache miss. Shared misses use one GPU transfer. The router, tensor order and target reduction stay unchanged. The GPU ranks eviction candidates in parallel, breaking ties by slot number. Larger banks retain the ordered per-row selector to avoid quadratic ranking cost. Both paths protect every active expert until the forward pass is complete. The reported hit count includes reuse within a batch and speculative work on rejected rows.

At startup, small banks can borrow the unwritten ends of device-resident, non-wrapping target and draft KV allocations. The first 4,096 positions, host-mapped KV and sliding rings are excluded. Each slot stores the full original expert pair. The selector retires any slot overlapping the proposed batch, including rows the verifier might reject. Rewinding can make that storage eligible again, with a fresh transfer required after invalidation. The permanent pool still covers the maximum batch when all borrowed slots retire. Banks at or above 128 permanent slots skip borrowing.

Telemetry reports permanent slots in `expert_slots_fixed`, eligible temporary slots for the next scalar step in `expert_slots_extra` and their sum in `expert_slots_active`. A wider batch may have fewer available slots. `expert_spare_mib` is part of the existing KV allocation. `expert_cache_gib` counts permanent weight storage only.

Routed IQ2_XXS matrices with 768 or 4,096 input columns use fixed-length dot loops with the original reduction order. The CUDA test build compares packed sign arithmetic with the original byte subtraction across the full grid and sign table. It also checks fetch destinations, retirement and reuse of temporary slots at each batch width.

## CUDA batches

Prefill groups up to eight prompt tokens in Direct and four with the built-in draft. The final prompt token produces logits. Each layer processes rows together while convolution and recurrent updates keep causal order. An expert cache epoch protects every selected slot until all rows finish. The runtime uses scalar work for the tail, across the sparse attention boundary and when the estimated workspace or cache cannot fit the full batch.

The original draft graph uses four positions. Window 8 computes the anchor and eight draft positions together, then verifies up to four target rows at a time. A rejected token invalidates the rest of the proposal. The target still scores all 262,144 vocabulary entries. For the next proposal, the draft scores 65,536 entries on GPU. The first 32,768 are fixed. The other 32,768 are the four highest target scores per group of 28 remaining tokens. Verification saves one map per row. Only the last committed row supplies the next map. Ranking and the selector translate local indices back to vocabulary IDs before embedding.

The confidence policy estimates the probability of each proposed token from the selector's top 32 scores. Each CUDA graph returns up to eight IDs and their scores to the host. When the cumulative product falls below 0.5 the verifier skips that proposal and all later guesses. Skipping every guess triggers a single target step. This threshold controls computation only. No threshold accepts tokens, alters the target distribution or ends a response. The three short windows begin at the measured window and adjust it every 16 full blocks. All modes shrink near boundaries. A target pass evaluates the anchor and its candidates. Sampling consumes the target distributions in order and stops on the first rejection. A fully accepted block with a spare target row supplies an extra token. The runtime commits the selected convolution and recurrent checkpoint, overwrites any discarded attention positions on the next pass and inserts only committed states in the draft ring.

The telemetry panel shows prompt positions processed plus output tokens for the current or most recent request. KV allocation remains available separately. Expert hits include all physical lookups for that request, including speculative work. Direct mode displays Off. Draft mode displays the ratio of accepted to offered candidates. The native fields include prefill_batch_size, verification_batch_size, prefill_batches, verification_batches, context_used, nemo_tuning, draft_window and draft_window_histogram. The rates in nemo_tuning use key 0 for Direct and keys 1 through 3 for proposal counts. The confidence key describes the per-step policy. The draft_scalar_steps field counts proposals where the target generated the next token on its own. Acceptance counts only guesses submitted for verification. Compare pooled throughput as the number offered can differ.

## Memory and quantization

Auto Pack validates shard ranges and the 56 projection offsets in `experts.ncidx`. Small dense weights come from the existing aligned pool. The model file stays unchanged. One stream fetches expert cache misses while another computes attention and shared layers. The cache is sized from actual free VRAM and exact per-expert tensor strides. KV storage is FP16. Model weights are not requantized. Fast quantized dot products use dynamically quantized activations. Other projection formats use the local scalar decoder. Results need not be bit-identical to the former backend.

For Unsloth UD-Q3_K_XL, rebuild the library and the Python loader together. The graph reads FP32 HC mixing matrices directly. MXFP4 expert weights, Q6_K projections and the Q5_K output head use dedicated CUDA paths. The regular fallback still handles IQ3_S and IQ3_XXS projections. Auto Pack accepts trailing singleton dimensions on the embedding and output matrices.

With limited free RAM, the loader keeps whole expert pairs in a read-only GGUF mapping for selected layers. It reserves 4 GiB of available host memory in the pinning calculation. Only cache misses for these layers cross the shared staging buffer. The file must remain accessible until the engine stops. Disk faults can slow inference. Telemetry exposes pinned_target_bytes (experts and embeddings), file_expert_layers and file_expert_bytes. These counts exclude CUDA scratch, the OS page cache and VRAM.

One visible GPU, CUDA SM 75 or newer, enough host RAM for the pinned experts and enough VRAM for the minimum working set are required. For the IQ2_XXS checkpoint the expert weights alone are about 22 GiB. Larger quantizations can need much more. A compatible GPU alone cannot guarantee a model fits. The graph expects the shapes in `layout.json`, FP16 or FP32 HC mixing and supported floating point norms. The draft must match the tokenizer and TensorFold layout. The 30 projection types are defined in `server/wizza_nemo.py`. This decoder uses one visible GPU. See [Linux source build](../../docs/linux-source.md) for build and test commands.

## Build and test

Use a VS 2022 x64 development shell, CUDA 12.9 and a Python environment with NumPy and regex. Run from the Wizza root. The production build and probe share the same CUDA source. The probe adds test-only entry points. Run test_pairs.py to check 30 format fingerprints, draft ranking and 900 projection combinations.

```bat
python native-v2\nemo\build.py
python native-v2\nemo\build.py --test
python native-v2\nemo\test_pairs.py
python native-v2\nemo\test_sparse.py
python native-v2\nemo\test_target.py
python native-v2\nemo\check_mixed_cuda.py
python native-v2\nemo\test_ud.py
python native-v2\nemo\test_workers.py
python native-v2\nemo\test_batches.py "D:\models\NemoChonk-Nano-95B-A7B-IQ2_XXS.gguf" --long
python -B -m unittest discover -s native-nemo
```

For the live test, start the model, leave the API idle and run `python native-v2\nemo\replay.py results.json --port 8090`. Use a fresh output name. This exercises 12 short prompts with low effort and greedy sampling. It inspects the Python answer as syntax and never executes it. The separate long-input test crosses the 2,048-token indexer threshold. The configured context is not a measured long-context throughput result.


The optional batch test requires the matching built-in draft pack, NumPy and an idle GPU with sufficient memory. It forces all nine verification width and prefix combinations and compares full target logits and the next proposals. The long check also crosses the indexer threshold and wraps the 4,096-token draft ring. Its 48-token comparison window applies only to the test.
