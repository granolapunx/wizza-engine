# Wizza Engine v2.5.19

- Qwen4 and Flash Next compare verified Direct and Allbits workers on code, JSON, reasoning and a long prompt. AutoTune favors pooled decode speed with checks for accuracy and total time.
- Qwen4 can also test an Allbits schedule that reserves a core for the host in the same L3 group. Timed Qwen4 probes now receive reasoning and prompt context like API requests.
- On eligible Windows Qwen4 IQ4_XS Focus plans, AutoTune also tests a fixed DFlash2 cost table and GPU prefill. With enough spare memory it can lock the separate PLE table in RAM to avoid repeated row prefetch. This can increase startup time and RAM use. Set `WIZZA_PLE_AUTO_RAM=0` to skip automatic locking.
- Windows now reports the correct large-page percentage for single-allocation expert arenas.

The first comparison can take several minutes. A completed decision is cached for up to seven days on the same hardware and plan. A single available worker, manual settings, multi-GPU and low-memory plans keep their safe route. The comparison uses synthetic prompts only. Serving token limits and sampling settings are unchanged.
