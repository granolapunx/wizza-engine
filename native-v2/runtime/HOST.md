# Wizza Native Runtime host

The Desktop launcher, CLI server and HTTP adapters share one process boundary. For a native model the Python HTTP server starts one persistent wizza-runtime worker and owns its input pipe. The executable checks the Core and model ABI, loads the model library and embeds the launching CPython interpreter. The Python model bridge and the native CUDA model live together in that worker. Tokenization, sampling, verification and KV state stay there. HTTP clients never select a library path.

| Family | Worker | Model library |
| --- | --- | --- |
| Qwen4 | qwen4_native | qwen4-native-v2/qwen4 |
| Flash Next | qwen4_native | qwen4-native-v2/qwen4 |
| Muse Glimmer | muse_native | muse-native-v2/muse |
| NemoChonk | nemo_native | nemo-native-v2/nemo |

See [Native execution](README.md) for the execution contract and stage counters.

## Control and diagnostics

* The server serializes generation per loaded model. A persistent executor thread keeps model initialization, inference and teardown on one thread. Control messages can cancel a running request. A disconnected consumer drains its terminal frame before the next request. Non-streaming calls coalesce adjacent text of the same kind.
* The worker reads GGUF metadata across shards through the Core and checks the requested context, draft container and KV lower bound before load. Model loaders make final allocation decisions. Requested output limits are respected. If omitted, output can use the remaining context, subject to decoder boundary tokens and stop conditions.
* The Core LRU keeps an intrusive queue of evictable slots. A generation and a pin count protect each handle. Model-specific expert stores still own hot placement and CUDA copies. Qwen cache allocation reduces optional slot count under memory pressure. It never halves the selected context.
* Explicit CUDA visibility order takes priority. Qwen can report peer storage when the plugin actually allocates peer slots. Check host_plan.peer_slots and host_plan.transport. A peer capability probe on its own does not establish active peer storage or distributed compute.
* The Qwen family tests a shorter proposal window only for eligible greedy requests with middling acceptance. It retains the shorter window only after a measured gain of at least 8 percent. Sampling requests retain their prior verification behavior. Muse and Nano keep their existing adaptive mechanisms. Use WIZZA_VERIFY_TUNE=0 to disable the new trial.
* A dead worker produces an error for the active request. Recovery runs on the next request with a cooldown. The server never automatically replays a generation. A live but hung CUDA call may require a manual stop. No time-based generation cap is imposed.

Inspect /api/wizza/telemetry under hypercore for runtime_host_pid, host_plan, host_performance, run_id and plan_id. GPU budget is a pre-load estimate. Confirm actual mode and slots after load. Logs are in logs/runtime.log, logs/autotune.log and the individual qwen4, flashnext, muse and nemo log files.

## Build and checks

Use Python with a shared CPython library matching the interpreter and the existing Wizza Python packages. Build the Core and all model libraries before deployment. Windows uses DLLs. Linux requires the corresponding shared objects and an executable host.

~~~text
python native-v2/runtime/build.py --test
python native-v2/qwen4/build.py
python -B -m unittest discover -s tests
python -B native-v2/muse/test_pairs.py
python -B native-v2/nemo/test_pairs.py
~~~

The pair tests use small synthetic tensors and the model probe libraries. Full-model quality and performance require separate A/B runs. The app uses the server launcher as before. For diagnosis only, set WIZZA_RUNTIME_HOST=0 before launch to run the Wizza native model bridge directly in the server. Restart the engine after switching modes.

## Local speed guard

With WIZZA_RUNTIME_HOST unset, the separate host is the default. A measured local regression in both run orders can select the previous in-process Wizza binding for a matching device, target, draft, backend and context. The local records live in cache/host-ab. Set WIZZA_RUNTIME_HOST=1 before launch to force the separate host. An explicit CUDA visibility mask always bypasses the local in-process calibration.
