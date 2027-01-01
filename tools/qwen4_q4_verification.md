# Qwen4 Q4 verification experiments

These controls are opt-in. They require a rebuilt native worker. The model, DFlash2 pack, verification rule, router weights, sampling settings and output allowance stay in place.

| Environment variable | Behavior |
| :-- | :-- |
| `WIZZA_VERIFY_DUAL_HITS=1` | A two-block CUDA kernel publishes CPU miss inputs through mapped memory and computes the GPU hit plan in parallel. The GPU uses four 32-bit masks per expert to reproduce the original grouping and token order. |
| `WIZZA_POOL_WEIGHTED=1` | In native CPU dependency scheduling, split work by the number of tokens sharing each expert and align row boundaries to cache lines. No change to the dot products. |
| `WIZZA_DF2_PAIR_SCALE=0.50,0.67,0.66` | In sampled Q4 only, multiply the predecessor score at positions 1, 2 and 3 by the respective factor before sorting and nucleus selection. The sampler and verifier use the same proposal probabilities. |

The two-block path requires CUDA DeviceHits, a single stage and one group, a reset sequence, a vector-aligned buffer, at most eight rows, 128 routed entries and 256 experts. Each block writes separate outputs. CPU publication uses a system fence followed by the known ring value. GPU consumers are ordered after kernel completion. Remote, profiled, split and unsupported plans use the existing path. Explicit early CPU publication takes priority. This kernel does not change cache membership or prune routed experts.

The CPU plan requires equal gate/up and down task counts per expert, dimensions divisible by 16, and at least one 16-float chunk per assigned task. Unsupported layouts use the original partition. The worker phase joins before the temporary plan is released.

The three scale factors are a calibration experiment on Atomic IQ4_XS at temperature 0.6. Use three finite decimal values in [0.5,1]. A missing or invalid list disables scaling. Values of 1 leave the branch unchanged. Greedy selection, BF16 codebooks and later positions retain their previous rule. Leave other rerankers and calibration controls off to isolate the intervention. Sampled text and completion length can differ at the same seed.

## Checks

- Build `tools/check_dual_hits.cpp` and `tools/check_df2_prefix.cpp` against the new CUDA kernel library and its normal dependencies. Run the latter separately with no arguments, `--fit`, `--pair` and `--invalid-pair`. Start with a clean environment.
- Compile `tools/check_dep_rows.cpp` as C++17 with `native-v2/engine/include` on the include path.
- Follow [proposal calibration](df2_proposal_calibration.md) to collect a separate local log. Estimate coefficients with `python tools/fit_df2_pair_scale.py engine.log --skip 1 --fit-count 4 --temperature 0.6`. The offline estimate conditions on the saved shortlist. Validate live acceptance and task correctness independently.
- Compare identical prompts in separate, warm processes. Count accepted DFlash2 proposals across all decode windows, excluding target, lookup and suffix tokens from the numerator. Record pooled decode and end-to-end time separately. Disable an experiment if it harms quality or speed.
