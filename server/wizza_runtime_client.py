"""Bounded local IPC to wizza-runtime. One model process per server."""
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import sysconfig
import threading
import time
import uuid
from types import SimpleNamespace

from wizza_native_display import forward_worker
from wizza_engine import EngineError
from wizza_model_logger import WizzaModelLogger

ROOT = Path(__file__).resolve().parents[1]


def python_library():
    if os.name == "nt":
        import ctypes
        name = ctypes.create_unicode_buffer(32768)
        if not ctypes.windll.kernel32.GetModuleFileNameW(ctypes.c_void_p(sys.dllhandle), name, len(name)):
            raise RuntimeError("No shared Python library")
        return name.value
    lib = sysconfig.get_config_var("LDLIBRARY")
    for key in ("LIBDIR", "LIBPL"):
        path = Path(sysconfig.get_config_var(key) or ".") / lib
        if path.is_file() and ".so" in lib:
            return str(path.resolve())
    raise RuntimeError("The host needs CPython with shared libpython")


class RuntimeClient:
    supports_buffered = True

    def __init__(self, cfg, log_path):
        self.cfg = cfg
        self.kind = cfg["engine_kind"]
        self.max_context = int(cfg["max_context"])
        self.args = cfg.get("args", [])
        self.cwd = ROOT
        self.loaded = False
        self.proc = None
        self.stopping = False
        self.log_path = Path(log_path)
        self.logger = WizzaModelLogger("runtime", log_dir=self.log_path.parent)
        self.tuner = WizzaModelLogger("autotune", log_dir=self.log_path.parent)
        self.lock = threading.Lock()
        self.write_lock = threading.Lock()
        self.state = {"state": "loading"}
        self.overlay = {}
        self.last_done = {}
        self.run_id = None
        self.restart_after = 0
        self.plan_id = None

    def _send(self, msg):
        data = (json.dumps(msg, default=str, ensure_ascii=True) + "\n").encode()
        with self.write_lock:
            if not self.proc or self.proc.poll() is not None:
                raise EngineError("Native host offline")
            self.proc.stdin.write(data)
            self.proc.stdin.flush()

    def _reader(self, p, events, run):
        try:
            for frame in p.stdout:
                obj = json.loads(frame)
                if not isinstance(obj, list) or len(obj) != 2:
                    raise ValueError("Invalid host packet")
                events.put(obj)
        except Exception:
            self.logger.error("protocol_error", run_id=run)
            if p.poll() is None:
                p.kill()
        finally:
            if self.proc is p:
                self.loaded = False
                self.state = {"state": "offline"}
            p.stdout.close()
            events.put(("exit", p.poll()))

    def _snapshot(self, packet):
        self.state, self.overlay, self.last_done = packet
        trace = self.overlay.get("host_performance", {}).get("execution")
        if trace:
            self.logger.info("native_execution", run_id=self.run_id,
                             family=self.cfg.get("family"), **trace)

    def start(self, ready_timeout_s=300):
        if self.loaded:
            return
        self.run_id = uuid.uuid4().hex
        self.plan_id = uuid.uuid4().hex
        self.events = queue.Queue(maxsize=512)
        exe = ROOT / "bin/wizza-runtime-v2" / ("wizza-runtime.exe" if os.name == "nt" else "wizza-runtime")
        cfg_env = {str(k): str(v) for k, v in (self.cfg.get("env") or {}).items()}
        env = {**cfg_env, **os.environ, "WIZZA_EMBED_EXE": sys.executable, "WIZZA_EMBED_LIB": python_library(),
               "WIZZA_RUN_ID": self.run_id, "WIZZA_PLAN_ID": self.plan_id}
        if self.kind == "qwen4_native":
            env["WIZZA_Q4_P2P"] = "auto" if self.cfg.get("host_peer_probe") else "0"
        if self.cfg.get("host_gpu_uuid"):
            env["CUDA_VISIBLE_DEVICES"] = self.cfg["host_gpu_uuid"]
        elif "host_gpu_mask" in self.cfg:
            env["CUDA_VISIBLE_DEVICES"] = self.cfg["host_gpu_mask"]
        self.proc = p = subprocess.Popen([str(exe), "worker", self.kind], stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=ROOT, env=env,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=forward_worker, args=(p.stderr,), daemon=True, name="wizza-native-log").start()
        self.logger.info("host_started", pid=p.pid, run_id=self.run_id, kind=self.kind)
        threading.Thread(target=self._reader, args=(p, self.events, self.run_id), daemon=True).start()
        try:
            safe = {k: v for k, v in self.cfg.items() if k not in ("api_key", "env")}
            self._send(dict(safe, _host_log=str(self.log_path)))
            tag, data = self.events.get(timeout=ready_timeout_s)
            if tag != "ready" or data["pid"] != p.pid or data["kind"] != self.kind:
                raise EngineError(f"Native host failed during startup ({tag}). Check server stderr.")
            self.max_context = data["context"]
            self.decoder = SimpleNamespace(**data["decoder"])
            self.cfg["drafter_label"] = data["label"]
            self.tuning = data["tuning"]
            self._snapshot(data["state"])
            self.loaded = p.poll() is None
            if not self.loaded:
                raise EngineError("Host exited at startup")
            self.tuner.info("plan_selected", run_id=self.run_id, plan_id=self.plan_id,
                            family=self.cfg.get("family"), active=data["label"],
                            context=self.max_context, plan=self.overlay.get("host_plan"), source=self.tuning.get("source", "native"))
        except BaseException:
            self._close()
            raise

    def _close(self):
        p = self.proc
        if not p:
            return
        self.loaded = False
        try:
            if p.poll() is None:
                self._send(["stop", None])
                p.wait(12)
        except (OSError, EngineError, subprocess.TimeoutExpired):
            if p.poll() is None:
                p.kill()
                p.wait()
        finally:
            try:
                p.stdin.close()
            except OSError:
                pass
            self.logger.info("host_exit", run_id=self.run_id, code=p.poll())
            self.proc = None

    def stop(self):
        self.stopping = True
        self._close()

    def telemetry_overlay(self):
        return dict(self.overlay, runtime_host_pid=self.proc.pid if self.loaded and self.proc else None,
                    run_id=self.run_id, plan_id=self.plan_id)

    def model_state_snapshot(self):
        return dict(self.state)

    def chat_stream(self, messages, *, cancel_ev=None, **kwargs):
        with self.lock:
            if self.stopping:
                raise EngineError("Server shutting down")
            if not self.loaded:
                if time.monotonic() < self.restart_after:
                    raise EngineError("Host restart cooling down")
                self.restart_after = time.monotonic() + 20
                self._close()
                self.start()
            cancelled = False
            completed = False
            error = None
            try:
                self._send(["generate", dict(kwargs, messages=messages)])
                while True:
                    if cancel_ev and cancel_ev.is_set() and not cancelled:
                        self._send(["cancel", None])
                        cancelled = True
                    try:
                        tag, value = self.events.get(timeout=.1)
                    except queue.Empty:
                        continue
                    if tag == "end":
                        completed = True
                        break
                    if tag == "exit":
                        raise EngineError("Native host exited during inference. Request was not replayed.")
                    if tag == "state":
                        self._snapshot(value)
                    elif tag == "live":
                        counters = value.pop("_counters", None)
                        if counters is not None:
                            self.overlay = {**self.overlay, **counters}
                        self.state = value
                    elif tag == "error":
                        error = value
                    else:
                        yield tag, value
                if error:
                    raise EngineError(error["message"], status_code=error["status"],
                                      error_type=error["type"], error_code=error["code"])
            finally:
                if not completed:
                    # Early generator close, e.g. browser disconnect. Drain the
                    # terminal event before admitting another request.
                    try:
                        self._send(["cancel", None])
                        until = time.monotonic() + 10
                        while time.monotonic() < until:
                            tag, value = self.events.get(timeout=max(.01, until - time.monotonic()))
                            if tag == "state":
                                self._snapshot(value)
                            if tag == "end":
                                break
                            if tag == "exit":
                                self._close()
                                break
                        else:
                            self._close()
                    except (OSError, EngineError, queue.Empty):
                        self._close()

