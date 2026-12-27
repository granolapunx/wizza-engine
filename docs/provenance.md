# Native binaries and DFlash2 sources

## v2.5.19

The Windows runtimes, Linux Allbits workers and Linux vision helper are carried forward from v2.5.18. The two Linux Direct workers were built locally from this release with WIZZA_DIRECT_WORKER=ON. They have archive checksums and no GitHub build attestation. Use the v2.5.18 references below only for unchanged files covered by that build.

## Verify a native binary

The [native workflow](../.github/workflows/native-provenance.yml) builds the Linux vision helper from the upstream revision pinned in [build-linux-vision.sh](../native-v2/build-linux-vision.sh). Full runs also compile Qwen4 and Flash Next from this repository for Windows and Linux. A separate job attests the individual executable files. GitHub-hosted builders compile the CUDA test executable without running GPU inference.

Download the workflow artifact for your OS and extract it. Verify the actual file before running it. For example, in the directory containing the Linux Qwen4 worker, run

~~~bash
gh attestation verify ./wizza-engine --repo siriwiz/wizza-engine --signer-workflow siriwiz/wizza-engine/.github/workflows/native-provenance.yml
~~~

In v2.5.18, use these paths from the extracted directory. GitHub verifies file contents, so a Windows worker may have the Allbits suffix in the package.

| Platform | Qwen4 | Flash Next | Vision |
| --- | --- | --- | --- |
| Windows | `bin/wizza-engine-allbits.exe` | `bin/wizza-flashnext-allbits.exe` | Not covered |
| Linux | `bin/wizza-engine` | `bin/wizza-flashnext` | `bin/strata-vision` |

To require this release, add `--source-ref refs/tags/v2.5.18` to the command above. The Windows package also retains earlier Direct and compatibility workers for AutoTune. Their hashes are outside this attestation.

Use the exact executable path for other targets. Check the reported source revision against the commit you intend to run. A main-branch test run has a different source ref. If verification fails, treat the binary as unverified. Locally built files may have different hashes even when their sources match.

The workflow does not upload to Releases. When preparing a release, use the untouched, verified workflow binaries and verify them again after extraction from the final package. The attestation covers only the specified files. It excludes local builds, converted weights, Desktop, runtime dependencies and the surrounding archives. The archive SHA-256 files are integrity checks. They cannot establish which workflow built a binary. Earlier releases have no retroactive attestations.

## Built-in draft weights

Wizza loads existing draft weights. This repository contains inference and conversion code. We have not verified a complete training corpus or training recipe for any of the four upstream drafts. We cannot infer data sources, languages or licensing of training examples from the weights. The entries below document the conversion inputs we can identify. The user supplies the target GGUF separately.

| Target | Draft input and processing |
| --- | --- |
| Qwen4 35B A3B | The [Qwen4 pack](qwen4-builtin.md) identifies RadixArk DFlash2 Q4. Wizza bundles the existing pack, configuration, draft vocabulary and expert profile unchanged. [Member hashes](../tools/wizza_builtin.py) pin these files. The precise upstream training revision and original quantization recipe are unconfirmed. |
| Qwen3.8 Flash Next | [incoai revision a22a1744](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6) supplied the BF16 draft for the [Q4 conversion](flashnext-builtin.md). [Mixed draft tool](../tools/wizza_mixed_draft.py) can promote selected groups from the original BF16 with a Q4 baseline. It is not a training script. |
| Muse Glimmer 1.5 30B | [AtomicChat](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) supplied `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf`. [The converter](../server/wizza_muse_builtin.py) verifies the source hash and changes 15 feed-forward matrices to IQ2_S. The other tensors keep their input encoding. |
| NemoChonk Nano 95B A7B | [TensorFold revision 58774b4a](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2/tree/58774b4a72a121a0ed1dfdb33de1504649b11a3f) supplied the draft. [Conversion](../native-nemo/convert_dflash2.py) and [packing](../native-nemo/pack_dflash2.py) use the original weights, a compatible target and the Q4 template. The compact preset uses `--mixed --q4-selector` and writes a separate verified tensor index. |

[The asset manifest](../tools/linux_drafts.py) lists SHA-256 hashes for the four bundled drafts and the NemoChonk index. Run `python3 tools/linux_drafts.py --check` from the project root using Python 3.11 or later. This reads the files in `bin/` without downloading them. See the packaged `bin/licenses/` folder for notices, including the Mistral license for the TensorFold draft. An upstream name or a hash alone cannot establish training provenance.
