# Linux source build for Wizza Engine

From an extracted source directory on the target Linux machine, run

~~~bash
bash build-linux.sh
~~~

To build and test the four backends on the visible GPU in one command, run

~~~bash
bash build-linux.sh --verify
~~~

## Prerequisites

Use a native Linux filesystem with executable files, hard links and symlinks. WSL2 users can extract under their Linux home. Use CMake 3.24 or newer. Install the NVIDIA driver and a compatible CUDA toolkit, with nvcc, nvidia-smi and CUDA libraries available. A driver alone is insufficient. The driver must expose a GPU with compute capability 7.5 or newer that the installed nvcc can compile for. The local test used Ubuntu 24.04 on WSL2, CUDA 12.9 and an RTX 4070 SUPER.

For Ubuntu, install the host build tools and Python venv support first.

~~~bash
sudo apt install build-essential git curl cmake ninja-build util-linux python3-venv 7zip
~~~

The script creates a local .venv using Python 3.11+ and builds for the first visible CUDA GPU. Use the same CUDA_VISIBLE_DEVICES selection at build and launch. Use a separate checkout for different GPU architectures. Set JOBS=2 before the build on a memory-constrained host. The first compile includes a CUDA build of the pinned Muse dependency and 220 qualification cases. An installed, qualified Muse worker can be reused. Use a fresh directory when changing toolchains or patch revisions.

## Weights and downloads

The full source bundle includes five DFlash2 files, the pinned Dense source archive and local Python wheels for Linux x86-64 CPython 3.12 and 3.14. Set WIZZA_PYTHON=python3.12 when needed before the first build. The driver, toolkit, build tools and target GGUF weights are separate.

The small source archive downloads Python dependencies, the pinned llama.cpp source, and, if the drafts are missing, both Windows v2.5.16 release volumes (about 3.6 GB total). Only the five specified draft data files are extracted. The installer checks SHA-256 hashes before installation. To reuse an existing set, point WIZZA_DRAFT_DIR at the extracted bin directory or a directory containing both volumes. A conflicting draft stops installation. Keep the inner ZIP files intact.

## Prebuilt server

Save both Linux server parts in one directory. Check each download against SHA256SUMS.txt, then extract them together.

~~~bash
cat wizza-engine-v2.5.19-linux-x64.tar.gz.00{1,2} | tar -xz
cd wizza-engine-v2.5.19
~~~

The offline source bundle is a separate, single archive.

## AutoTune on Linux

The prebuilt server and the default source build include Direct and Allbits for both Qwen4 and Flash Next. The standard worker name runs Allbits. The second executable ends in `-direct`. Each must support the actual model layout before AutoTune compares them. Mixed gate/up pairs requiring Allbits stay on that worker.

AutoTune checks the RAM available to the process, including visible cgroup v2 limits. A separate PLE shard can be tested in RAM when there is room for the expert arena, the shard and safety margins. Linux also checks the hard memory lock limit (`ulimit -Hl` in KiB). A low limit skips the RAM trial. An unsuccessful lock cannot win. Use `WIZZA_PLE_AUTO_RAM=0` to skip the optional RAM trial.

WSL2 shares the host GPU and may expose a different CPU cache topology. A slow mounted drive can lengthen the first comparison. AutoTune reuses a successful result for up to seven days on the same plan.

## Launch

Place all GGUF shards for one target together in their own folder. Replace the example paths below with your actual folders and start one server at a time.

~~~bash
bash start-wizza-linux.sh models/qwen4-35b-a3b-iq4-xs-atomic --mode focus --context-cap 65536
bash start-wizza-linux.sh models/qwen38-flashnext-iq2-xs --mode focus --context-cap 65536
bash start-wizza-linux.sh models/muse-glimmer-1.5-30b-iq2_s --mode focus --context-cap 65536
bash start-wizza-linux.sh models/nemochonk-iq2_xxs --mode focus --context-cap 65536
~~~

Open http://127.0.0.1:8090/ for Studio or use /v1/chat/completions. Check /api/wizza/telemetry and startup logs for the active worker and drafter. AutoTune considers available memory, compatible assets and model-specific checks. A built-in draft may stay inactive. These commands build the local server and Studio. Electron packaging is separate.

| Target | Runtime | Pair tests |
| --- | --- | --- |
| Qwen4 | HyperCore CUDA, Auto Pack, DFlash2 Q4 | 29 × 29 ordered raw gate/up pairs |
| Flash Next | HyperCore CUDA, Auto Pack, DFlash2 Q4 | 29 × 29 ordered raw gate/up pairs |
| Muse Glimmer | Dense v2, eligible GPU projections packed, Mixed IQ2_S DFlash2 or ngram-mod | 30 × 30 ordinary vs packed, 1 and 32 columns |
| NemoChonk | Native HyperCore v2, indexed Auto Pack, compact DFlash2 | 30 × 30 plus cache, sparse and KV checks |

Pair tests exercise supported tensor layouts and kernels. Actual GGUF files still need compatible shapes, alignment, model geometry, tokenizer and enough memory. Muse uses CPU paths for types 34, 35 and 143 in this test. NemoChonk uses one visible GPU. The verification command requires no target weights. It cannot establish answer quality, speed or memory fit for every GPU or target file.

## Remote Cache regression test

Starting with v2.5.18, the verification step also runs `check_remote_routing` for Qwen4 and Flash Next. It checks production CUDA reduction and masked copies on one device. See [v2.5.18](release-2.5.18.md) for scope.

## Local validation

The four HTTP smoke tests used a 65,536-token allocation, short prompts, High, greedy decoding and the normal output limits. The numeric result and the JSON array values matched for each target after removing one Markdown code fence on Qwen4. Qwen4 IQ4_XS and Flash Next IQ2_XS accepted DFlash2 tokens. The NemoChonk IQ2_XXS test explicitly enabled DFlash2. Muse IQ2_S probed both draft methods and kept ngram-mod because DFlash2 reached only 3 of 5 probe checks. Repeated calibration was disabled during these smoke tests. No long-context throughput or cross-GPU guarantee follows from them.

The mixed CUDA numerical test reported two warnings on unnormalized synthetic values above the FP16 range. Their normalized relative L2 errors were 0.000208 and 0.004023, below the existing 0.02 threshold.
