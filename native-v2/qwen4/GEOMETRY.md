# Native Qwen geometry dispatch

The Qwen plugin reads GGUF metadata at open and chooses CUDA template instantiations in the same library. The selector runs once per model before graph capture. It never reads a model filename or GPU brand. The binding starts after ModelDesc::parse subtracts the separate next-token layers from the trunk count.

| Profile | Trunk | Hidden width | HC streams | Experts | Per token |
|---|---:|---:|---:|---:|---:|
| Qwen40 | 40 | 2048 | 4 | 256 | 8 |
| Flash48 | 48 | 2560 | 4 | 512 | 10 |

Other shapes use the existing dynamic kernels within their supported limits. An unsupported GGUF can still fail at load. This dispatch does not extend the list of supported tensor types. Existing weight readers, quantized GEMV, sampler, context and generation limits are unchanged. The plugin does not require a separate engine per target.

## What the code does

* The normalization kernel holds 8 or 10 FP32 values per thread across the reduction. It preserves the generic kernel's reduction tree and supports in-place PLE. The launcher checks group and stride before dispatch.
* The router computes probabilities in the same order as the dynamic implementation. After normalization each warp lane keeps a fixed number of candidates. The winning probability and then the smallest tied ID are reduced separately. SM 7.x uses shuffles. SM 8.0 and later use integer warp reductions. Softmax and final renormalization remain FP32.
* For 1 to 8 rows, expert grouping builds a bitset of participating rows per resident expert. The router must supply unique IDs within a row. A packed prefix sum of leader count and live rows assigns each descriptor its stable first-use order and the correct intermediate offset. At most 80 rows participate in this sum so the low byte cannot carry. Rejected rows and sampling are handled outside this kernel.
* Grouping is used in decode and verification. Normalization and routing also dispatch in wide prefill. Other operations, including the BF16 prefill normalization path, retain their existing dispatch.

## Comparison and rollback

Check the model log for Wizza geometry=Qwen40, Flash48 or dynamic. Set WIZZA_Q4_GEOMETRY=0 before opening a fresh engine to use the generic path. Unset the variable for automatic selection in a build containing this change. The launcher still chooses the actual DLL by its existing qualification rules. Only trust a log from the loaded DLL.

Build the standalone test in a scratch directory with the CUDA toolkit and host compiler. Use the device SM in place of sm_89 where needed.

```text
nvcc -std=c++17 -O3 -arch=sm_89 path/to/test_geometry.cu -o test_geometry
```

Run the executable with zero or more paths to the first shard of supported GGUFs. Supplied files are parsed to check model selection, then synthetic inputs test the GPU kernels against the dynamic path. This test does not generate model answers. The timing section reports median CUDA graph replay times for isolated launches. Qualify full inference independently for each family before changing any desktop pipeline marker.
