"""Adapter inside the native host. Model objects and CUDA state never cross the pipe."""
import os
import sys
from pathlib import Path
import json
import time
import threading
import traceback

ROOT = Path(__file__).resolve().parents[1]
ADAPTERS = {
    "nemo_native": ("nemo", "NativeNemo"),
    "muse_native": ("muse", "NativeMuse"),
    "qwen4_native": ("qwen4", "NativeQwen4"),
}


def live_counters(engine, state):
    """Sample host memory only. Keep CUDA calls on the model thread."""
    d = engine.decoder
    context = d.prefilled + (state.get("generated") or 0)
    accepted, offered = d.accepted, d.offered
    hits = lookups = 0
    if getattr(d, "_hc_active", False):
        # The poller publishes an immutable copy for the current generation.
        progress = d._hc_progress or d._hc_last_done
        if progress is not None:
            hits, lookups = progress.expert_hits, progress.expert_lookups
            accepted, offered = progress.draft_accepted, progress.draft_offered
        else:
            accepted = offered = 0
    elif hasattr(d, "lookups"):
        hits, lookups = d.hits, d.lookups
    else:
        hits, lookups = getattr(d, "_live_experts", (0, 0))
    return dict(context_used=min(engine.max_context, context),
                expert_cache_hits=hits, expert_cache_lookups=lookups,
                expert_hit_rate_pct=round(100.0 * hits / lookups, 2) if lookups else 0.0,
                draft_accepted=accepted, draft_offered=offered)


def run():
    import importlib
    # Keep native diagnostics and accidental print() calls out of the wire protocol.
    wire = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    kind = sys.argv[1]
    module, cls = ADAPTERS[kind]
    sys.path[:0] = [str(ROOT / "server"), str(ROOT / "tools"), str(ROOT / "native-v2" / module)]
    adapter = getattr(importlib.import_module(module + "_native_bridge"), cls)
    cfg = json.loads(sys.stdin.buffer.readline())
    if cfg["engine_kind"] != kind:
        raise ValueError("Native adapter mismatch")
    path = Path(cfg.pop("_host_log"))
    from wizza_host_policy import inspect_session, Throughput
    plan = inspect_session(cfg)
    engine = adapter(cfg, path)
    metrics = Throughput()
    stats = {}
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wizza-model")
    send_lock = threading.Lock()
    progress_lock = threading.Lock()
    cancel = threading.Event()
    active = None
    execution = None

    def send(tag, payload):
        frame = (json.dumps([tag, payload], ensure_ascii=True, separators=(",", ":"),
                            default=str, allow_nan=False) + "\n").encode()
        with send_lock:
            view = memoryview(frame)
            while view:
                n = wire.write(view)
                if not n:
                    os._exit(3)
                view = view[n:]

    def snapshot():
        tuner = getattr(engine.decoder, "verify_tuner", None)
        if tuner:
            stats["verify_width"] = tuner.width
            stats["verify_stage"] = tuner.stage
        else:
            stats.pop("verify_width", None)
            stats.pop("verify_stage", None)
        return [engine.model_state_snapshot(), dict(engine.telemetry_overlay(),
                host_plan=plan, host_performance=stats), engine.last_done]

    def generate(req):
        # Batch only when the HTTP consumer already waits for the full response.
        # Bound each IPC frame and preserve channel changes, tools and stop IDs.
        buffered = req.pop("_host_buffered", False)
        channel, parts, size = None, [], 0
        started = False
        try:
            if execution:
                execution.begin()
                started = True
            for name, value in engine.chat_stream(cancel_ev=cancel, **req):
                if parts and (channel != name or size >= 16384):
                    send(channel, "".join(parts))
                    parts.clear()
                    size = 0
                if buffered and name in ("content", "reasoning") and isinstance(value, str):
                    channel = name
                    parts.append(value)
                    size += len(value)
                    continue
                if name == "done":
                    stats.update(metrics.observe(engine.telemetry_overlay()))
                send(name, value)
            if parts:
                send(channel, "".join(parts))
        except Exception as exc:
            traceback.print_exc()
            send("error", dict(message=str(exc), status=getattr(exc, "status_code", 503),
                               type=getattr(exc, "error_type", "server_error"),
                               code=getattr(exc, "error_code", None)))
        finally:
            try:
                if started:
                    stats["execution"] = execution.end()
                with progress_lock:
                    send("state", snapshot())
            finally:
                send("end", None)

    shutdown = threading.Event()

    def progress():
        # Do not call CUDA from the observer. During prefill there may not
        # be output tokens for several seconds.
        while not shutdown.wait(.20):
            job = active
            if job and not job.done():
                with progress_lock:
                    if job is not active or job.done():
                        continue
                    state = engine.model_state_snapshot()
                    state.pop("requests", None)
                    if state.get("state") in ("reading", "generating"):
                        state["_counters"] = live_counters(engine, state)
                        send("live", state)

    try:
        pool.submit(engine.start).result()
        if engine.max_context < plan["context"]:
            raise ValueError("Model allocated less than requested context")
        plan["allocated_context"] = engine.max_context
        d = engine.decoder
        plan["execution"] = "plugin"
        if os.getenv("WIZZA_HOST_EXECUTION", "1") != "0":
            sys.path.insert(0, str(ROOT / "native-v2/runtime/python"))
            from wizza_execution import Execution
            execution = pool.submit(Execution, d, plan["family_id"]).result()
            plan["execution"] = "native-v1"
        if kind == "qwen4_native":
            plan["target_kv"] = getattr(d,"kv_mode","f16")
            plan["peer_slots"] = getattr(d,"peer_slots",0)
            plan["transport"] = "peer-storage" if plan["peer_slots"] else "local"
            d.tune_verify = (cfg.get("auto_tune", True) is not False
                             and os.getenv("WIZZA_AUTOTUNE", "1").lower() not in ("off", "false", "0", "no")
                             and os.getenv("WIZZA_VERIFY_TUNE", "1") == "1")
        attrs = {k: getattr(d, k, None) for k in ("width", "max_batch", "has_draft")}
        attrs["draft"] = bool(getattr(d, "draft", None))
        send("ready", dict(pid=os.getpid(), kind=kind, context=engine.max_context,
                           label=cfg.get("drafter_label"), decoder=attrs,
                           tuning=getattr(engine, "tuning", {}), state=snapshot()))
        threading.Thread(target=progress, daemon=True).start()
        for line in sys.stdin.buffer:
            op, body = json.loads(line)
            if op == "stop":
                break
            if op == "cancel":
                cancel.set()
                if execution:
                    execution.cancel()
            elif op == "generate":
                if active:
                    active.result()
                cancel.clear()
                active = pool.submit(generate, body)
            else:
                raise ValueError("Unexpected host operation")
    finally:
        shutdown.set()
        cancel.set()
        if execution:
            execution.cancel()
        if active:
            from concurrent.futures import TimeoutError
            try:
                active.result(timeout=5)
            except TimeoutError:
                os._exit(4)
        try:
            if execution:
                pool.submit(execution.close).result()
        finally:
            try:
                pool.submit(engine.stop).result()
            finally:
                pool.shutdown()


if __name__ == "__main__":
    run()

