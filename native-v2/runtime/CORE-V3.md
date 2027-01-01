# Core v3 workbench

This is a development branch of the native Qwen4 and Flash Next pipeline. The host continues to bind v1 lifecycle functions. The v2 proposal and rejection functions are optional C exports. Muse and Nemo use their existing interfaces. The shared numeric tables are in `third_party/ggml`. Retain their license and model-specific notices.

See [Qwen GPU dispatch](QWEN-CUDA.md) for existing controls. Only the explicitly qualified paths should be enabled in a shipping build.

## VRAM qualification

Use `--min-free-mib 512` for a guarded native trial on a 12 GiB card. The runner reads the current CUDA context after the model and drafter load and after generation, outside measured inference time. With a floor set, an unavailable or low first sample skips the workload. A failing final check keeps the model output but marks the measurement ineligible. The default of zero records only. Inspect `headroom.json` in each task folder. These samples do not capture transient minima or establish paging. They never change the cache layout, context or output limit.

## Reproducing a comparison

Run from the Wizza checkout. Use a new output directory per trial. Avoid other inference or compile jobs on the test machine. Save the model name, ordered GGUF shards, driver, power settings and active apps with the report.

```powershell
$evidence = "../qa/wizza-q4-down/candidate/evidence"
$gguf = (Get-ChildItem "models/qwen4-35b-a3b-iq4-xs-atomic/*-00001-*.gguf").FullName
$env:WIZZA_Q4_TIMING = "1"
python native-v2/runtime/tests/bench_core_v3.py --model qwen4 262144 $gguf --prompts "$evidence/prompts.json" --assets "$evidence/baselines.json" --native-root ../qa/core-v3/checked --output ../qa/core-v3/example-native --tasks json64
```

The local fixture files and binaries are external to the source tree. Native mode takes absolute paths to a root containing the runtime and pipeline libraries. It checks the asset digests, prompt text hash and expected formatted token IDs for the seven workload fixtures. A fixed verify window is available with `--fixed` for controlled runs. Normal runs retain the decoder's tuning. The flag does not pin the CPU count or force a CUDA graph.

The default mode boots a dedicated local API process on a free loopback port for each workload. Supply `--model FAMILY CTX FIRST_GGUF` once per family. The accepted families are `qwen4`, `flashnext`, `muse` and `nemo`. Omit `--native-root` for the installed host. The CLI closes only the process it starts. The two turns in `turns` share a server. Independent tasks start cold.

| Workload | Check |
| --- | --- |
| json64 | Ordered 64 records, exact fields and types, duplicate keys rejected, temperature zero |
| coding, math, writing | Original prompt temperature, full visible answer saved for grading |
| reasoning, explanation | Same controls as the other English tasks |
| long | Original long prompt. Qwen4 has 15,901 input tokens. The CLI runs through completion |
| prefill4k | Exact 4096 formatted tokens for native Qwen. Host mode records the actual tokenizer count. A supplied fixture takes precedence |
| turns | New server, two sequential requests and explicit recall check |

A completed run alone does not certify answer quality. Grade the stored answers separately. Never execute generated code without isolation. The benchmark requests 131,072 output tokens and leaves the model context and natural stop in control. The separate first-token diagnostics are for prefill only. Use matching prompt, model, settings, context, draft assets, driver, CPU placement, cache state and input reuse. Compare greedy sequences with `tests/qualify_qwen.py`. Require repeated trials in both orders before deployment. Report a pooled speed only from a complete suite with total generated tokens and elapsed decode time. Exclude failed, truncated, reused or mismatched runs from promotion.

For a controlled rerun, add `--match-layout PATH_TO_CONTROL_OUTPUT` to the second native command. Use the prior directory containing environment.json, not a JSON file. The runner checks the boot log before decoding. It stops if RAM prefetch coverage, KV placement, expert slots or worker layout differ or are unknown. If available it also compares HC and the selected QSA path. This does not measure OS page residency. `WIZZA_Q4_RAM=0` disables proactive expert prefetch on both sides for a diagnostic comparison. It is not a recommended application default.

## Observability

* `WIZZA_Q4_TIMING=1` collects CPU expert and host wait intervals. The wait can contain useful GPU work. It is not an idle-GPU counter. With split overlap enabled, CPU time includes dispatch by the owner.
* `WIZZA_Q4_COLD_TIMING=1` together with `WIZZA_Q4_TIMING=1` adds a `cold_verify` object to native metrics on the layer path. Use `WIZZA_Q4_LAYER_GRAPH=1` for comparisons. The values cover verification only. Gate and down include the worker barriers. In concurrent mode the gate interval contains the owner's split submission. Split and merge times measure host calls. Pending splits count unfinished H2D events when CPU results become available. No extra device synchronization is used. A zero pending count does not measure bandwidth or other GPU work.
* `WIZZA_Q4_HEAD_TIMING=1` measures target activation quantization and LM projection with CUDA events. Measurements are collected after the existing stream fence, before returning to the caller. The selector and D2H copies are outside the interval. Use the same instrumentation on both sides.
* `WIZZA_Q4_PREFILL_PROFILE=1` requests detailed wide-prefill timings and stores them if emitted. GPU and background DMA intervals can overlap. Missing intervals are unknown.
* `verify_resident_routes / verify_routes` counts token and expert assignments, including speculative rows rejected later. The existing hit and miss counters count deduplicated work. Peer assignments are a subset of resident assignments.
* `bytes_uploaded` in a v3 report includes promoted and split transfers. A v1-only plugin exposes the promotion count and bytes. No transfer metric here represents all bus traffic.

## Experimental execution paths

| Setting | Effect |
| --- | --- |
| WIZZA_Q4_CPU_TILES=auto | When automatic CPU sizing runs, compare five schedules on the selected worker pool using actual quantized tensors. Reject any mismatch and retain the current choice unless an alternative reduces the weighted time by over 6%. Fixed thread counts bypass this calibration |
| WIZZA_Q4_CPU_TILES=0, 1, 3, 4 or 7 | Bit 1 distributes 32-element gate/up groups. Bit 2 distributes complete output stripes. Bit 4 prefetches within the current rows at a distance of 2048 bytes. The static path is the default |
| WIZZA_Q4_PREFIX_HITS=1 | Opt into a joined verify graph with a mapped completion word after the route copy and before resident experts. Uses eligible multi-row joined prefix layers on mapped x86 hosts. The separate route signal takes precedence. Disabled by default |
| WIZZA_CPU_IQ_PACK=auto | Opt in. The default keeps the original unpackers. At load, compare gate and up unpackers on ten sets of real experts per eligible quant. Require bit-identical weighted outputs, seven wins and at least a 6% median improvement. IQ2_S and IQ2_XXS require BMI2 and AVX-512 VNNI. IQ4_XS needs VNNI only. No change to model files |
| WIZZA_CPU_IQ_PACK=0..7 | Diagnostic mask. Bit 1 selects IQ2_S bank expansion, bit 2 IQ2_XXS sign expansion, bit 4 IQ4_XS vector scales and lane order. 0 forces the original unpackers. CPU capability gates still apply |
| WIZZA_Q4_OVERLAP_SPLIT=auto | Opt in. The default is serial submission. On eligible verify layers with at least four threads, measure serial and concurrent submissions in alternating order for the same layer, split count and CPU task band. The median must improve by more than 4% with a guard on the upper quartile. The measurements use existing work and include both CPU phases and host submission |
| WIZZA_Q4_OVERLAP_SPLIT=0 or 1 | Force serial or concurrent on eligible splits. Worker threads execute gate groups as the owner stages transfers. Only the owner submits CUDA calls. All threads participate in the down phase after the gate barrier |
| WIZZA_Q4_WAVE_SPAN=1 | Skip work outside the active expert span during supported wide-prefill waves. Disabled by default after the 15,901-token comparison |
| WIZZA_Q4_HIDE_SWAP=1 | Delay eligible promotions until draft launch. A target call without a draft must drain the pending list before using the mapping |
| WIZZA_Q4_INDEXED_PREFILL=1 | Read routed rows through sorted token indices in the wide BF16 gate/up kernel. Removes the gathered activation matrix. The default retains the original gather |
| WIZZA_Q4_ORDERED=1 | Use ordered accumulation for wide MoE prefill on aligned widths. Set for both sides of a parity check |
| WIZZA_Q4_INDEX_LOAN=1 | Qwen4 only. Replace part of the fixed expert arena with unused QSA index pages. Reclaim as context grows. Flash Next ignores this setting because its 16K logits changed with the alternate layout |
| WIZZA_Q4_COMPACT_PREFIX=1 | Reuse compatible QSA prefix graphs across GDN states and avoid captures for one-off widths |
| WIZZA_Q4_TRACE_VRAM=1 | Log headroom after graph barriers for diagnostics. The optional bench flag --min-free-mib 512 checks loaded and finished samples, not a continuous minimum |
| WIZZA_Q4_JOIN_SPLIT=1 | Permit joined prefix execution with split work or post-layer mean taps. Experimental |
| WIZZA_Q4_RESIDUAL_NORM=1 | Test the combined residual and group normalization kernel on supported widths |
| WIZZA_Q4_GROUP_INDEX=0 | Use the serial index compressor instead of the parallel aligned groups of four |
| WIZZA_Q4_SAMPLE_V2=1 | Use the optional Philox proposal and rejection exports for supported sampled windows. The target filter still runs on the host. The random stream differs from NumPy even for the same seed |
| WIZZA_Q4_LEARN=1 | Local committed routing histogram. In native bench mode, pass the calibration run's expert-profiles directory to --learn-from. The bench copies the matching profile to the new output directory before loading |

The CPU path preserves per-row expert order. A CPU versus GPU route change can still change floating-point results. The sampler must preserve the target distribution, including the probability of rejected draft tokens outside the target shortlist. Its statistical test covers a small synthetic law with duplicate draft IDs. Real workloads still require output grading.
