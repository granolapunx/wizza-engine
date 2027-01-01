# Qwen4 and Flash Next native decoder

The Windows host loads `bin/qwen4-native-v2/qwen4.dll`. The Linux build produces `qwen4.so`. Both model families share the native ABI and the Wizza GGUF reader. External inputs include GGUF weights, optional Auto Pack artifacts, CPU expert profiles and a matching DF2P pack. The code uses GGML tensor formats. CUDA requires an NVIDIA driver.

## Build and verify

Run from the engine root with the project Python. To keep the installed binary intact, direct the build to a staging directory.

```powershell
.\python\python.exe -B -c "from pathlib import Path; import sys; sys.path.insert(0,'native-v2/qwen4'); import build; build.OUT_DIR=Path('build/qwen4'); build.build([])"
.\python\python.exe -B -m unittest discover -s tests -p "test_qwen4*.py"
.\python\python.exe -B -m unittest discover -s tests -p "test_wizza*.py"
```

An empty architecture list builds the supported intersection of the local CUDA toolkit and the runtime list. Running build.py directly targets the live bin directory. Each CUDA test is a standalone executable. Compile with C++17, optimization, the local compute architecture and the same host AVX2 flags as build.py.

* test_native.cu checks exact top-k, tied routing, stable union, recurrent state, sparse attention, penalties and revocable KV storage.
* test_selector.cu takes a Qwen4 and a Flash Next DFlash2 pack path. It checks attention and selector chains against host calculations.
* test_iq4.cu checks the packed nonlinear 4-bit lookup against every possible group of four nibble values.
* test_vocab.cu checks both selection paths against a CPU reference, including ties and uneven vocabulary sizes.
* test_cpu_pool.cu and bench_cpu_pool.py exercise AVX2 expert execution.

## Runtime behavior

CPU worker selection times representative projection types on the loaded model. When physical memory permits, the OS can prefetch expert pages and the PLE table. A prefetch request does not guarantee residency. VRAM for future KV rows can hold experts temporarily. Growing the live context reclaims these slots before writes, including snapshot restore. No generation limit is introduced by the cache.

Eligible layers can replay CUDA graphs with the host miss branch overlapped against device hits. AutoTune measures three schedules on each phase and batch width. Prefix replay ends at the router, then runs shared and resident experts concurrently with host work. Partial replay captures the shared and resident expert block. Trunk replay includes the host branch. The first sample warms each schedule. The median of the next five samples selects a winner, retaining prefix replay within 3%. The results are local to a loaded decoder. File faults and foreground CPU load can affect the result.

The host checks the process CPU mask and compares the OS scheduler with one worker per available physical core. Only worker threads request affinity. The dispatcher and the process mask stay unchanged. Host AVX2 expert kernels use a single cache line per activation block. A second stage of CUDA vocabulary reduction merges exact local top-K candidates with token ID as the tie breaker. It falls back to the single-block reduction when scratch is unavailable.

On greedy requests, two matching continuations in the emitted tokens can propose the next window. The target still verifies every candidate. Only accepted tokens update the live state and every committed prefix updates DFlash2 context. The history is local to the request and resets every 8,192 generated tokens. This is an index size, independent of the generation limit. Window stats include lookup_batches, lookup_accepted and lookup_offered. These are included in the totals.

The decoder measures committed tokens per second. It considers a direct target step, fixed widths and confidence-based selection. Sampling can also evaluate proposal probabilities with rejection and residual sampling. Unsupported sampling settings fall back to the target path. Terminal tokens and anything after them are excluded from the committed speculative prefix. A decoder can reuse settled timing within a prompt-length class and sampling configuration. The timing cache has no prompt text, output or RNG state.

## Observability

Read request fields target_verify_ms, draft_propose_ms and verify_commit_ms as per-window wall times at the native ABI boundary. tokens_per_verify includes the anchor and accepted draft tokens, excluding direct windows. Null means the request has no completed verification window. These fields do not include every stage of generation. The ratio of draft_accepted to draft_offered is a separate measure. Cache hits are counted over distinct expert visits within a layer batch.

For controlled comparisons, WIZZA_Q4_LOOKUP=0 disables repetition proposals, WIZZA_Q4_PIN_WORKERS=0 uses OS placement, WIZZA_Q4_LAYER_GRAPH=1 requests prefix replay on supported configurations, WIZZA_Q4_TRUNK=1 requests full trunk replay and WIZZA_Q4_TRUNK=0 forces partial dispatch, WIZZA_Q4_GRAPHS=0 disables target graph replay, WIZZA_Q4_ELASTIC=0 disables borrowing KV capacity, WIZZA_Q4_GDN_LOCAL=0 uses the original state kernel, WIZZA_Q4_RAM=0 disables the host page hint and WIZZA_CPU_THREADS controls the worker count. Leave overrides unset for AutoTune. Compare the same model files, template, sampler, context and prompt hashes, and keep short traces separate from full-task throughput.
