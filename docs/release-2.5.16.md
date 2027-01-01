# Wizza Engine v2.5.16

## Muse Glimmer AutoTune

The gateway compares the hardware plan, local DFlash2, built-in Mixed IQ2_S and ngram-mod where they fit on a qualified Muse Dense v2 worker. It keeps the existing hardware plan on insufficient headroom, failed calibration or loss of a previously passed check. Manual drafts, fixed and stock modes remain under user control. Set `WIZZA_MUSE_TUNE=0` before launch to use the previous planner.

The first launch can take longer. Separate disposable workers run five known-answer prompts, three extra checks, three fixed-length decode samples and a prefill sample. A Mixed trial adds a naturally completed Python cache example. The structural check looks for a strict expiry boundary and undefined fields. The server never executes a generated program. The synthetic probes have their own lengths. Serving keeps the requested context, generation settings, model and KV precision. The verifier stays enabled. Different batch shapes can change floating-point results, including greedy text.

For short requests a challenger needs at least 8% higher pooled decode, at least 5% lower combined time and two of three decode wins. It must retain each previous check and pass at least four of five. Mixed additionally needs at least two of three extra checks, the code guard and at least 15% draft acceptance. Against another draft it must retain at least 90% of that draft's acceptance. The planner compares the extra prefill cost of longer inputs with the measured reload and decode cost. A switch rebuilds the worker and primes the native template before dispatch. New chats can switch back at one third of the crossover. Chat history with assistant or tool messages stays on the current worker to preserve cached work.

Measurements in `cache/muse/pair-*.json` expire after seven days. The cache key includes the device and free memory tier, driver, CPU, model and draft file metadata, worker, arguments and tuning environment. The record contains synthetic scores and timings. It cannot supply a model path or launch command.

A plan depends on the supported CUDA worker, tensor formats and draft geometry. The selection tests in `tools/check_muse_tune.py` simulate format pairs on fixed geometry. They do not benchmark physical GPUs. Calibration helps detect regressions but cannot guarantee latency or accuracy on every prompt.

## Built-in Muse draft

The Windows runtime looks for a verified, uncompressed GGUF at `bin/muse-dflash2-v1.gguf`. It loads that file directly. No standalone draft download is needed with the bundle. The model directory only needs a compatible Muse Glimmer 1.5 30B target. Existing local drafts stay eligible and take precedence as comparison controls. Only the 15 feed-forward gate, up and down matrices use IQ2_S. The selector, attention, fusion and all other data retain the original types. The target is unchanged.

The weights live outside Git. Runtime packagers should stage the verified GGUF with the Windows binaries. To recreate it from the supported original in a source checkout, run `python server/wizza_muse_builtin.py models/muse-glimmer-1.5-30b/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` at the project root with the Dense v2 libraries installed. The adaptive selector can also do this once if the bundle is missing and the exact Q4_0 is present. Unknown input, failed digest or build, incompatible geometry and insufficient memory leave the original path available. Set `WIZZA_MUSE_MIXED=0` to exclude this candidate.

The shared Windows worker targets SM75, SM86, SM89 and SM120. Target quantization and the active GPUs enter qualification through tensor type inspection and per-device checks. Capacity, the requested window and observed probe timings determine whether Mixed can run. A separate trial record is kept per configuration. A changed context or hardware can require a new calibration. No user prompt is replayed for comparison.
