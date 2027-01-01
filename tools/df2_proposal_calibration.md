# Qwen4 DFlash2 calibration experiment

These switches default to off. They require a fresh process when changed. The target distribution and output budget are set by the existing sampler. Different proposals can change the sampled answer for a given seed.

## Collect and fit

1. Use a separate calibration corpus. Keep the final benchmark and its answers out of collection. Start one isolated Qwen4 CUDA process with DFlash2, probabilistic sampling and the normal top-confidence gate.
2. Enable `WIZZA_DF2_PREFIX=1`, `WIZZA_DF2_OVERLAP=1`, `WIZZA_DF2_RANK=1`, `WIZZA_DF2_FIT_LOG=1` and `WIZZA_DECODE_TIMING=1`. Disable joint verification, other calibration modes, local hints and fixed fits. Check for `wizza fit` rows in the engine log. Collection freezes the online rank updates and uses the target feedback after verification. Only eligible sampled rows with at least two candidates contribute.
3. With a warmup followed by four fit and four validation requests, run the following from the engine repository root.

```text
python tools/fit_df2_proposals.py engine.log --skip 1 --fit-count 4
```

The script needs NumPy and SciPy. Use one timing block per request and check that no requests used recovery. It fits three coefficients for each of the first three positions, for log odds, predecessor pair score and a bias on the first candidate. It accepts a position only if both splits improve. The objective is conditional overlap, the sum of the minimum of target and proposed probability on each candidate. It does not measure the number of accepted drafts per round.

## Evaluate

Start a fresh server and leave the data collection, rank and overlap flags unset. Compare `WIZZA_DF2_PREFIX=1` alone against the same setting with the nine comma-separated numbers from `WIZZA_DF2_FIT_Q`. Treat a null result as no fit. The selector updates proposal mass on the existing support before sampling and sends the updated probabilities to verification. Use separate prompts for speed and task quality. Production use requires independent validation.

`WIZZA_DF2_LOCAL_HINT=1` optionally uses unambiguous 3 to 8 token suffix matches in the last 256 committed tokens of the current request. It can affect the first three draws. A mismatched earlier draw stops the hint sequence. Greedy decoding skips proposal reweighting.

`WIZZA_VERIFY_STAGE_HITS=1` enables a separate CUDA experiment on eligible single-group device-hit verification windows of 2 to 8 rows. This combines GPU hit and CPU miss staging after the publish fence. Check for `fused expert row staging active` in the engine log. Compare against the same setup without changing the drafter.

## Checks

Run `check_df2_local_hint.cpp` as a C++17 host test. Link `check_df2_prefix.cpp` and `check_expert_stage.cpp` against the existing CUDA kernels. Run the prefix test once without arguments and once with `--fit` in a separate process. Leave experimental environment variables unset for the default tests. Compare byte-identical visible text and counts on the staging-only path. Check generated answers separately for any run that changes the proposals.

The calibration rows contain probability and score data and no raw IDs. Standard logs may include local paths and model details. Keep logs local.
