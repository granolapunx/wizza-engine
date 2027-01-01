# NemoChonk routed expert fusion

The Native CUDA path covers the 30 tensor formats listed in server/wizza_nemo.py. A mixed GGUF may have several different up/down pairs. The selector uses each layer's tensor types and shape. It does not infer the pair from the model filename.

The fused operation reads the 768-wide latent, computes the 4,096-wide expert up projection and applies the original squared positive tanh activation. Consumers that require Act receive the same 32-value quantization as the separate kernel. Other consumers receive FP32. The down projection continues to use its existing specialized kernel. Router scores, target weights, sampling and generation limits are unchanged.

A CUDA block owns 32 output values. Warps accumulate up to four routed tokens per register tile and preserve their top-k output slots. The normal split-fetch path starts the up projection when the up weights arrive and waits for the down transfer just before consumption. File-backed, hit-first and fully resident banks keep their event dependencies. CPU split, wide prefill and unsupported geometries retain the existing paths.

## AutoTune

Leave WIZZA_NEMO_FUSION unset for automatic selection. The normal Direct versus DFlash2 race runs first. On the GPU winner the engine measures unfused/fused/fused/unfused on temporary inputs using resident expert banks. Each of the 40 layer entries is a bit mask. Bit zero denotes one token and bit seven denotes eight tokens. Non-MoE entries are zero. A bit needs matching activations and a throughput win above 2.5% in both orders. Direct can use bit zero only.

The candidate plan also has to pass the end-to-end probe in both orders with identical outputs and more than 2.5% higher throughput. This includes a separate correctness prompt for streaming prefill. AutoTune may leave all fusion off. The model log records the tuning decision. The cache is scoped by the hardware profile, model, draft, context, memory band, relevant options and runtime file stamps. Explicit draft-window overrides bypass the normal tuning race.

For diagnostics set WIZZA_NEMO_FUSION to 0 for standard kernels or 1 to force compatible GPU layers. The older WIZZA_NEMO_FUSE_XXS variable is read only if the new variable is absent. Forced settings skip the performance guard. Reset the variable to return to automatic selection.

## Validation

From the engine root with CUDA and a supported host compiler, build the runtime and the optional test library. The build selects architectures available in the installed toolkit.

~~~text
python native-v2/nemo/build.py --arches rtx
python native-v2/nemo/build.py --arches rtx --test
python native-v2/nemo/test_fusion.py bin/nemo-native-v2/probe.dll --all-widths
~~~

On Linux use probe.so. The matrix checks bitwise agreement after activation and after the down projection for 900 pairs at widths 1 through 8, using synthetic weights with production dimensions. Full-model quality and throughput require separate measurement per GPU and GGUF.
