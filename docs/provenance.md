# Build and release verification

## Verify a native binary

Verify downloaded parts against SHA256SUMS.txt before extraction. The Windows archive includes Desktop. The Linux archive includes Studio and the API. Both include a native host, Qwen4 and Flash Next HyperCore libraries, Muse, NemoChonk and DFlash2 drafts.

Run `bin/wizza-runtime-v2/wizza-runtime verify-all` (add .exe on Windows) from the extracted folder. The probe command reports your local hardware. A source checkout needs a build first. See [Linux instructions](linux-source.md).

Release binaries are packaged from local CUDA 12.9 builds. GitHub Actions produces independent native builds. Attestations for CI artifacts apply only to their own digests. Use `gh attestation verify FILE --repo siriwiz/wizza-engine` to verify a matching artifact.

## Built-in draft weights

Wizza loads existing draft weights. This repository contains inference and conversion code. We have not verified a complete training corpus or training recipe for any of the four upstream drafts. We cannot infer data sources, languages or licensing of training examples from the weights. The entries below document the conversion inputs we can identify. The user supplies the target GGUF separately.

| Target | Draft input and processing |
| --- | --- |
| Qwen4 35B A3B | The [Qwen4 pack](qwen4-builtin.md) identifies RadixArk DFlash2 Q4. Wizza bundles the existing pack, configuration, draft vocabulary and expert profile unchanged. [Member hashes](../tools/wizza_builtin.py) pin these files. The precise upstream training revision and original quantization recipe are unconfirmed. |
| Qwen3.8 Flash Next | [incoai revision a22a1744](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6) supplied the BF16 draft for the [Q4 conversion](flashnext-builtin.md). [Mixed draft tool](../tools/wizza_mixed_draft.py) can promote selected groups from the original BF16 with a Q4 baseline. It is not a training script. |
| Muse Glimmer 1.5 30B | [AtomicChat](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) supplied `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf`. [The converter](../server/wizza_muse_builtin.py) verifies the source hash and changes 15 feed-forward matrices to IQ2_S. The other tensors keep their input encoding. |
| NemoChonk Nano 95B A7B | [TensorFold revision 58774b4a](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2/tree/58774b4a72a121a0ed1dfdb33de1504649b11a3f) supplied the draft. Conversion and packing use the original weights, a compatible target and the Q4 template. The compact preset uses `--mixed --q4-selector` and writes a separate verified tensor index. |

[Draft manifest](../tools/linux_drafts.py) · [Draft notices](licenses/DFlash2-notices.txt) · [Mistral license](licenses/TensorFold-LICENSE.md) · [Apache 2.0](licenses/Apache-2.0.txt)

Use `python tools/linux_drafts.py --check` with Python 3.11+ to check the packaged draft hashes without network access.
