# NemoChonk on HyperCore v2

This backend shares the Native v2 CUDA MoE reducer used by the Qwen4 and Flash Next verification paths. The pinned llama.cpp worker still builds the Nemo graph, runs GDP, MQA, routing, expert matrix products and TensorFold verification, and serves the API. Nemo has two expert matrices and a 768-wide latent projection. Qwen and Flash use different geometries. Their standalone executables cannot load this pack.

## Run from the Wizza folder

- WIZZA.cmd nemo selects a qualified HyperCore worker when AutoTune and Auto Pack are enabled on one supported visible GPU. The normal profile uses N-Gram.
- WIZZA.cmd nemo hypercore requests this worker explicitly.
- WIZZA.cmd nemo hypercore pack requests TensorFold DFlash2 and the compact indexed draft. The existing DFlash2 profile requires 131072 context.
- WIZZA.cmd nemo hypercore dflash2 --target "path/to/target.gguf" --draft "path/to/draft.gguf" selects compatible local files.
- WIZZA.cmd nemo cuda and WIZZA.cmd nemo cuda pack select the previous worker.

Automatic selection checks the manifest, file hashes and the selected device. It falls back to the existing path if qualification fails. Explicit HyperCore requests report qualification failures. A qualified device alone cannot guarantee sufficient RAM, VRAM or a speedup. Verify the launch log for [wizza-hc2] messages. The engine uses the existing checked expert index and dense pool. It keeps quantized matrices in the original GGUF.

## Execution

For contiguous FP32 results, the 10 selected experts are reduced in router order with native_moe_combine_multi. For half precision HC3 skip weights, keep the original GEMM and fuse gain multiplication and residual addition with separate FP32 roundings. The new paths require GPU layer placement, the expected tensor geometry and 1 to 8 rows. Other shapes, partial layer placements and larger prefill batches keep the previous graph. These limits apply to individual kernels. They do not constrain completion length. The reference multi-column matrix-vector code is retained in the HyperCore build. No sampling or token budget is changed.

## Build and verify

Run python native-nemo/build_cuda.py WORK --archive PINNED_SOURCE.tar.gz --hypercore --arches rtx in a CUDA build shell with CMake and Ninja. Choose a fresh WORK directory. Copy the resulting nemo-hypercore-v2 folder into bin. The source archive and patches are checked by the existing builder. Keep the same variant when resuming a build.

Build native-v2/check_nemo.cpp as C++17 against the staged ggml headers, ggml-base and ggml-cuda. Load the candidate libraries first. The test exercises both operators on CUDA at each width from 1 through 8 against ordered FP32 arithmetic. Use wizza-nc-pairs with and without --experts for the separate 30 by 30 projection tests. Those tests cover storage combinations and cannot establish full-model compatibility, quality or speed across devices.

