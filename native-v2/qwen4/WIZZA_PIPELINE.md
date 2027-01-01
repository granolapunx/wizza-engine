# Qwen4 and Flash Next native pipeline

Both architectures share the Wizza Qwen4 DLL. Build a separate copy with `python native-v2/qwen4/build.py --pipeline`. Set `WIZZA_Q4_PIPELINE=1` in the launching process before starting a fresh engine. Set it to `0` to force the regular library. When unset, the server checks for a matching local `qwen4-pipeline.dll.qwen4.sha256` (or the corresponding .so marker). A match selects the tested build for Qwen4 with the standard FP16 KV setting. Flash Next retains the regular path. Direct bindings outside server startup require explicit selection. The loader fails if the requested file is absent. The optional build does not invoke Allbits or another inference process.

## Execution

| Area | Behavior | Boundary |
| --- | --- | --- |
| Expert routing | The CUDA router creates a per-row resident mask. One pinned transfer carries route IDs, weights, the mask and activations. | CPU misses and ownership updates still use host code. |
| Generation | `q4_greedy_run` proposes, verifies, handles EOS, rolls back rejected state and commits inside C++. | Streaming, lookup or active tuning uses one window per call. Fixed greedy can run four. Python keeps the seeded sampling and penalty paths. |
| CPU experts | Calibration uses eight banks of actual typed weights, valid single-row jobs and grouped rows. It measures physical cores and SMT with the existing ISA dispatcher. | AVX-512 VNNI requires CPU and OS support. The AVX2 path remains available. |
| Batched verification | Targets validate all proposals, including repeated sequences. Only accepted routes update heat. | Maximum eight target rows per verification. This is independent of output length. |
| L2 | Timed ABBA trials per phase and width decide whether to prefetch the next projection. | Set `WIZZA_Q4_L2=0` or `1` to force a comparison. |
| Prefill | Two pinned banks prepare 64 embedding and PLE rows each when the input has at least 128 tokens and the sources are mapped. | The default target path uses ordered tiles of up to eight rows. |
| KV | The target uses FP16 by default. `WIZZA_Q4_KV=int8` uses a float scale per 32 signed values. `auto-int8` permits it when FP16 target K/V would occupy at least a quarter of free memory at allocation time. | INT8 can change output. The 43.75% saving applies to these two buffers only. No change to GDN, draft precision or model weights. |
| Promotion | Queue committed experts on the transfer stream while updating recurrent state and draft context. Fence before the next consumer. | The active KV range always takes priority over elastic expert slots. |
| DFlash2 | Fuse key normalization, rotation and draft ring writes. The existing target sampler retains final authority. | Direct is available when a compatible draft cannot load or a scheduling trial selects it. |
| Peer cache | AutoTune respects CUDA visibility and explicit placement. Confirmed NVLink candidates require a passing CUDA peer data check and at least 32 GB/s measured peer reads. | The primary GPU computes. One other GPU may store expert weights. This does not distribute compute. `WIZZA_Q4_P2P=0` disables probing, `1` also tests unknown links. |
| Prefix restart | An absolute `WIZZA_Q4_PREFIX_DIR` opts into private prompt-derived state. It includes the exact token-prefix digest, recurrent state, target and draft caches, and expert placement. | Off by default. Local trusted directory only. The digest detects corruption, not tampering. One file per runtime and model identity, up to 256 MiB raw state per file. A smaller expert pool that cannot hold the checkpoint causes a cache miss and normal prefill. Delete old files when the engine is closed. |
| Concurrent requests | The Python SDK accepts `qwen4_batch.Request` through `decoder.continuous()` or `NativeQwen4.token_batches()`. Two slots can switch and refill. Each request starts with the same expert placement. Switching restores per-request placement and frequency counters alongside its neural state. This can require extra weight transfers. Penalized generation gets exclusive access. | Cooperative time slicing with host snapshots. The HTTP worker stays serialized. No cross-sequence kernel fusion. |

## Choosing a build

The native model host and Python binding read the same launch variable. On this checkout the installed regular DLL is the earlier Wizza build. Building without `--pipeline` replaces that library. Keep the original for comparison. The side-by-side setting selects the implementation for the lifetime of the worker. AutoTune then selects hardware, model-specific and kernel settings inside that implementation. It does not run two entire models at startup to choose a DLL.

The runtime uses actual visibility, available memory, the tensor layout and measured trials. A profile can affect both CPU placement and the draft window. Greedy outputs may differ between placements when scores are close. Compare like-for-like placement and check the generated answers separately. No model setting here lowers the output limit.

## Attention and prompt scheduling

On FP16 KV models with 256 channels per head, a 2048-token attention budget
and four tokens per index group, startup compares the existing kernel with
32-key parallel dot products followed by an ordered online softmax. It uses
empty scratch space before user data is loaded. The median of three timed
runs per path decides, with a 7% margin to switch. `WIZZA_Q4_SCAN=0` selects
the earlier path. `WIZZA_Q4_SCAN=1` requests panels for compatible layouts.
The thread pool measures both median latency and slower trials. Explicit
`WIZZA_CPU_THREADS` settings still take precedence.

For wide prompt experiments set `WIZZA_Q4_PREFILL_ROWS=4096`. On compatible
top-8 layouts, Wizza groups expert work for up to 512 rows at once. It keeps
the original per-token accumulation order. This requires 512 intermediate
channels, matching gate and up types, Q4_K or Q5_K down weights, and enough
fixed arena space. Other layers retain their existing path. Set
`WIZZA_Q4_BINS=0` to disable grouping. `WIZZA_Q4_PREFILL_TC=1` separately
opts into BF16 tensor projections on supported hardware. That changes
precision and is excluded from the default path.

Build `test_qsa_scan.cu` with `nvcc -O3 -arch=native -std=c++17`.
The test compares FP32 output bits against the earlier attention kernel
at nine positions spanning the dense and sparse boundary.

## Validation

The CUDA test exercises the 30 weight formats exposed by `quant::block_bytes` in 900 two-projection combinations at M=1 and M=8. This checks geometry and finite results for synthetic tensors. It does not test 900 real models or all possible draft files.

Compare the regular and candidate DLLs with the same packs, tokenizer, prompt, sampling policy, cache state and token budget. Check output and stop reason before interpreting timing. A change in accepted window size, expert placement or generated length can change pooled decode.
