# Qwen4 DFlash2 precision experiments

These are optional, local comparisons for Qwen4 35B A3B with its original native GGUF target. No new profile is enabled by default. Keep the experimental packs in a separate folder outside automatic model discovery. An older worker can read the DF2P container but misinterpret a raw BF16 matrix as Q8. Use the BF16 pack only with a worker rebuilt from the BF16-capable sources and tested on that GPU.

## Source and conversion

Use [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/e2d573467f835d61d460885e34eb2b0fdd52f187) at the pinned revision. The expected SHA-256 of `model.safetensors` is `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`. Obtain the checkpoint separately. Retain the original license and attribution when distributing any weights.

The converter requires Python, NumPy, the verified stock Qwen4 configuration and Q4 pack. It reads each new projection directly from the BF16 checkpoint. The Q4 selector in q8q4 is copied byte-for-byte from the stock pack. The source label in the legacy header is shared with another family, so the converter checks the file fingerprint, all 81 tensors and the Qwen4 geometry. No Flash Next weights are used.

From the Wizza engine root, with the stock files in `models/_shared/qwen4-35b-a3b/dflash2`, run the following using a fresh output directory.

```text
python -B tools/wizza_qwen4_draft_pack.py path/to/model.safetensors path/to/experiment
python -B tools/check_qwen4_draft_pack.py path/to/experiment --source path/to/model.safetensors
```

## Five configurations

| ID | Pack | Projections | Selector | Candidate vocabulary |
|---|---|---|---|---|
| old | stock dflash2-q4.pack | Q4_0 | Q4_0 | 72,058 listed + 1,024 context rows |
| full | stock dflash2-q4.pack | Q4_0 | Q4_0 | 248,320 |
| q8q4 | q8q4.pack | Q8_0 | Q4_0 | 248,320 |
| q8bf | q8bf.pack | Q8_0 | BF16 | 248,320 |
| bfbf | bfbf.pack | BF16 | BF16 | 248,320 |

Set `--draft dflash2 --draft-model <pack> --draft-tap block-input --draft-fallback none` in an isolated worker. Preserve the target's native output head on the same device. For the four full-vocabulary runs set the following process-local variables.

```text
WIZZA_DF2_HEAD=native
WIZZA_DF2_INDEXED_HEAD=0
WIZZA_DF2_HEAD_Q4=0
WIZZA_DF2_CB_HOST=0
WIZZA_DF2_CB_PRUNED_VRAM=0
```

Check the startup log for a 248320-token native draft head, the expected matrix type, and a matching selector. The full vocabulary expands the logits searched before shortlist selection. The selector still scores a shortlist. The target's existing head and native embedding are shared. The BF16 drafter uses all 47 BF16 projections with BF16 inputs and FP32 accumulation, two BF16 codebooks, and 32 losslessly widened FP32 normalization and convolution tensors. It does not convert the target GGUF, target output head or KV cache to BF16.

## Testing

Build `tools/check_df2_bf16.cpp` against the same CUDA kernel library as the worker. It checks fused transforms, graph capture, single and multiple projections, tails, and exact dot products for representable inputs. An eight-token window includes the target token, leaving at most seven DFlash2 draft positions. `WIZZA_SPEC_DEPTH=1` reports accepted/tested counts for each of the seven positions. Sum the seven accepted counts and divide by all decode windows to isolate DFlash2 throughput in tokens per round. Exclude suffix lookups, appended chains and the target token. Count the fraction of all windows reaching five and six accepted positions separately.

Keep cache placement, target sampling, prompt history, and output allowance fixed for a comparison. Measure whole-request time alongside tokens per second. Changes to proposal probabilities can change the sampled answers for the same seed.
