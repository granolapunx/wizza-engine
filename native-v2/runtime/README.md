# Wizza Native Runtime

[RTX lab build, dependency map, provenance and test results](../../docs/RTX-CORE.md)

The worker loads one CUDA plugin per model session. A single owner thread runs each request. The Core checks the plugin contract, dispatches target operations and accounts for speculative state. The model retains its own weights, CUDA streams and KV storage.

```text
Desktop / CLI / API
  server/wizza_runtime_client.py            Pipe, cancellation, runtime.log
    bin/wizza-runtime-v2/wizza-runtime.exe  Worker and ABI checks
      server/wizza_host_worker.py           Embedded CPython, one CUDA owner
        python/wizza_execution.py           Bind the loaded module once
          wizza_runtime.dll / .so
            src/inference/plugin_binding.cpp     Resolve model exports
            src/inference/execution.cpp          Request and batch lifecycle
            src/inference/greedy.cpp             Qwen exact-prefix rounds
            src/telemetry/stage_timer.hpp         Host call timing
              qwen4.dll / qwen4-pipeline.dll     Qwen4, Flash Next
              muse.dll                            Muse Glimmer
              nemo.dll                            NemoChonk Nano
```

## Shared components

| Area | Implementation | Boundary |
| --- | --- | --- |
| Hardware | `src/hardware` | Device discovery, worker placement |
| Model and memory | `src/loader`, `src/memory` | GGUF metadata, allocation planning, reusable cache primitives |
| GPU scheduling | `src/runtime`, `src/transport` | Stream and event scheduling, layer graphs, peer access and route exchange |
| CUDA kernels | `src/kernels` | Quantized projections, HC mixing, prefill workspace |
| Model ABI | `include/wizza/runtime_abi.h`, `src/models` | Model inspection, execution plan and host executable |
| Execution ABI | `include/wizza/execution.h` | Versioned dispatch table, lifecycle, measurements |
| Inference | `src/inference` | Native operations across four families, direct and speculative decoding |
| Python integration | `python`, `../../server` | Model setup, tokenizer, request adapter, sampling, streaming |

Some components compile into model DLLs. Each model selects the CUDA and cache implementations appropriate to its architecture. Qwen4 and Flash Next share a family backend. The Host does not reimplement model math. Muse and Nemo retain their own acceptance policies and AutoTune routines. Their startup trials run before execution attachment.

## Request contract

1. The Host validates the core and selected model ABI before CPython loads model weights. The binding checks the actual loaded DLL handle. Every function pointer is valid only for the lifetime of that module.
2. The CUDA owner calls `wz_begin`. Another request, thread or outstanding verification cannot take this lane. A request can use direct steps, speculative batches or both. No extra output limit is applied.
3. A successful verify creates one pending batch. Only a positive prefix up to the verified row count can be committed. The greedy policy accepts an exact target match up to the first mismatch or stop token. The anchor is included in the commit. An input lookup bypasses draft computation only.
4. `wz_end` reports any unconsumed rows as abandoned. This clears the scheduler's pending state. The model decoder owns KV reset and snapshot restoration for the next prompt. Backend failures block further dispatch within the failed request. Cancellation occurs at the existing decoder boundaries.
5. The worker detaches on the CUDA owner before closing the decoder. A separate worker handles another loaded model.

## Finding a bottleneck

Inspect `hypercore.host_plan.execution` and `hypercore.host_performance.execution` in telemetry, or the `native_execution` event in `logs/runtime.log`. Each completed request gets one report. It contains no prompt, token IDs or generated text.

* Prefill rows measure fresh input. The final prompt row producing the first logit belongs to prefill. Draft rows measure requested candidates. Lookup rounds can have zero draft calls.
* Verify rows count target inputs. Committed rows include anchors. Discarded rows are rejected suffixes. Neither is a count of visible tokens.
* Stage times measure host calls and existing device waits. They exclude Python sampling and IPC. No extra CUDA synchronization is inserted. Never add overlapping routing and execution times.
* On supported Qwen plugins the routing delta reports cache hits and misses, promoted bytes and graph replays. Set `WIZZA_Q4_TIMING=1` before startup for CPU expert time and host route wait. Host wait includes upstream GPU work.
* For an A/B comparison use `WIZZA_HOST_EXECUTION=0` with the same Host, plugin and request settings. Restore the default by unsetting it. See [Host operation](HOST.md) for worker selection.

## Verification

Run from the repository root on a CUDA development machine.

```powershell
.\python\python.exe native-v2/runtime/build.py --test
.\bin\wizza-runtime-v2\wizza-runtime.exe verify-all --json
```

The first command builds the Core and worker in place. Shut down the worker first. The execution test uses deterministic model fixtures. The CUDA suite checks quant pairs using synthetic tensors. The second command validates the installed bindings. Full model performance requires separate runs with real weights.
