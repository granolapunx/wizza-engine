# Wizza Engine v2.5.17 · Qwen4 and Linux CUDA

- [Build all four Linux backends from source](linux-source.md) with `bash build-linux.sh`. Add `--verify` for on-device pair tests. The runtime checks the built-in DFlash2 data and lets AutoTune select a compatible mode.

- Windows and Linux now recheck Qwen4 draft compatibility and recover generated launcher recipes that previously selected MTP. Reordered or reformatted vocabulary files work only when every token ID matches.
- The console and telemetry report the worker's startup messages. Missing helpers and incompatible tokenizers have explicit fallback reasons.
- On small RTX cards with 14–20 GiB of host RAM, AutoTune can reserve more room for frequently used experts when enough RAM is available. Linux also schedules speculative file reads by bandwidth. The target, sampling settings, output budget and context policy are unchanged.

## Installing the update ZIP

Use a complete Wizza Engine v2.5.16 Windows or Linux installation, or the v2.5.15 Linux server. Stop Wizza and back up any local changes to the server, tools or web files. Extract the ZIP into the Wizza folder, allowing replacement of the listed runtime files. Keep the existing executables, model files, settings and chat history. No desktop rebuild or separate Qwen4 draft download is needed. Restart Wizza and select the Qwen4 target.

The ZIP includes bin/qwen4-dflash2-v1.zip. Leave this inner archive intact. The router restores the built-in draft and vocabulary at first use. An incompatible vocabulary will still fall back. Check the startup warning and the active drafter under hypercore.drafter in /api/wizza/telemetry. The offline updater does not fetch weights or overwrite model files.

## Verification scope

The RTX configuration tests cover planning only. CUDA inference was tested on a single RTX 4070 SUPER on Windows and WSL2 with AtomicChat IQ4_XS. The 8 GiB VRAM / 16 GiB host runs use simulated hardware inputs and constrained cache budgets. They do not establish throughput on a physical RTX 3060 Ti. The tests use four short, greedy prompts and a 128K context allocation. An additional High arithmetic check exercises MTP fallback and DFlash2 recovery. Results depend on available memory, storage and caching.
