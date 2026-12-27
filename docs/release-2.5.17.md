# Wizza Engine v2.5.17 · Qwen4 and Linux CUDA

- [Build all four Linux backends from source](linux-source.md) with `bash build-linux.sh`. Add `--verify` for on-device pair tests. The runtime checks the built-in DFlash2 data and lets AutoTune select a compatible mode.

- Windows and Linux now recheck Qwen4 draft compatibility and recover generated launcher recipes that previously selected MTP. Reordered or reformatted vocabulary files work only when every token ID matches.
- The console and telemetry report the worker's startup messages. Missing helpers and incompatible tokenizers have explicit fallback reasons.
- On small RTX cards with 14–20 GiB of host RAM, AutoTune can reserve more room for frequently used experts when enough RAM is available. Linux also schedules speculative file reads by bandwidth. The target, sampling settings, output budget and context policy are unchanged.

## Installation

Download both Windows parts and extract .001 with 7-Zip. The prebuilt Linux server includes Qwen4 and Flash Next. For Muse Glimmer and NemoChonk on Linux, use the [offline source build](linux-source.md). Each package needs separate target GGUF weights.

## Verification scope

The RTX configuration tests cover planning only. CUDA inference was tested on a single RTX 4070 SUPER on Windows and WSL2 with AtomicChat IQ4_XS. The 8 GiB VRAM / 16 GiB host runs use simulated hardware inputs and constrained cache budgets. They do not establish throughput on a physical RTX 3060 Ti. The tests use four short, greedy prompts and a 128K context allocation. An additional High arithmetic check exercises MTP fallback and DFlash2 recovery. Results depend on available memory, storage and caching.
