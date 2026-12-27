# Wizza Engine v2.5.19

## What's new

- Qwen4 and Flash Next time Direct and Allbits on code, JSON, reasoning and a long prompt. AutoTune checks both run orders before switching. A faster worker must also pass per-question accuracy and total-time checks.
- Qwen4 can reserve a core for the host in the same L3 cache group. Timing probes now use the API's prompt and reasoning state.
- Eligible Windows IQ4_XS Focus plans can try a fixed DFlash2 cost table and GPU prefill. With enough free RAM, AutoTune can lock a separate PLE shard in memory. Set `WIZZA_PLE_AUTO_RAM=0` to skip automatic locking.
- AutoTune reuses fresh results on WSL even when Windows file timestamps run up to five seconds ahead of the Linux clock.
- Windows now reports large-page usage correctly for single-allocation expert arenas.

The first comparison can take several minutes. Wizza caches a completed decision for up to seven days on the same hardware and plan. Calibration uses synthetic prompts. Chat token limits and sampling settings are unchanged.

## Linux

The standard Linux build ships one combined CUDA worker for Qwen4 and one for Flash Next. Auto Pack, AutoTune and DFlash2 work with those workers. A Direct versus Allbits comparison requires two compatible workers for the same model. Single-worker, manual, multi-GPU and low-memory plans skip the comparison.

See the [Linux build guide](linux-source.md) for setup and platform differences.
