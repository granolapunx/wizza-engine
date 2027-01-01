"""Wizza Native Runtime — Separated Per-Model Structured Logging.

Routes runtime, telemetry, lifecycle, and error events into isolated per-model log files:
  - logs/qwen4.log      (Qwen4 35B A3B)
  - logs/flashnext.log  (Qwen3.8 Flash Next 48L)
  - logs/muse.log       (Muse Glimmer 1.5 30B)
  - logs/nemo.log       (NemoChonk Nano 95B A7B)
  - logs/runtime.log    (Central Runtime Core / Multi-GPU AutoTune / CLI Host)

Privacy & Safety Guarantee:
  - NEVER logs raw user prompts, message contents, API keys, tokens, or credentials.
  - Strictly separates requested / planned / active telemetry states.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG_DIR = ROOT / "logs"

CANONICAL_CHANNELS = ("qwen4", "flashnext", "muse", "nemo", "runtime", "autotune")

_REDACTED_KEYS = frozenset({
    "prompt", "prompts", "messages", "message", "content", "text", "input",
    "output_text", "completion", "reasoning", "api_key", "apikey", "authorization",
    "token", "bearer", "secret", "password", "cookie", "credentials",
})

_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
_MAX_LOG_BYTES = 20 * 1024 * 1024


def _channel_lock(key: str) -> threading.Lock:
    with _LOCKS_GUARD:
        lk = _LOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            _LOCKS[key] = lk
        return lk


def resolve_log_channel(
    family: str | None = None,
    *,
    arch: str | None = None,
    model_name: str | None = None,
    block_count: int | None = None,
) -> str:
    """Map any model descriptor / config fields to one of the 5 canonical log channels."""
    f = str(family or "").strip().lower()
    a = str(arch or "").strip().lower()
    m = str(model_name or "").strip().lower()

    if f in ("nemo", "nemochonk", "mistral5", "nano") or a == "nemochonk" or "nemo" in m:
        return "nemo"
    if f in ("muse", "muse-glimmer", "glimmer") or a == "muse-glimmer" or "muse" in m or "glimmer" in m:
        return "muse"
    if (
        f in ("flashnext", "flash-next", "qwen38")
        or (block_count is not None and int(block_count) >= 48 and (f in ("qwen4", "qwen4exp") or a == "qwen4exp" or "qwen" in m or "flash" in m))
        or "flashnext" in m
        or "flash-next" in m
        or "qwen3.8" in m
        or "qwen38" in m
    ):
        return "flashnext"
    if f in ("qwen4", "qwen4exp") or a in ("qwen4exp", "qwen4exp_q4_lite") or "qwen4" in m:
        return "qwen4"
    return "runtime"


def model_log_path(channel: str, log_dir: Path | str | None = None) -> Path:
    ch = channel if channel in CANONICAL_CHANNELS else resolve_log_channel(channel)
    base = Path(log_dir) if log_dir else DEFAULT_LOG_DIR
    return base / f"{ch}.log"


def _sanitize_value(key: str, val: Any) -> Any:
    lk = str(key).strip().lower()
    if lk in _REDACTED_KEYS or any(bad in lk for bad in ("secret", "password", "api_key", "authorization", "token_text")):
        return "[REDACTED]"
    if isinstance(val, dict):
        return {k: _sanitize_value(str(k), v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_value(key, v) for v in val[:32]]
    if isinstance(val, str) and len(val) > 256:
        return val[:253] + "..."
    return val


class WizzaModelLogger:
    """Thread-safe structured file logger bound to one canonical Wizza channel."""

    def __init__(self, channel: str, log_dir: Path | str | None = None):
        self.channel = channel if channel in CANONICAL_CHANNELS else resolve_log_channel(channel)
        self.log_dir = Path(log_dir) if log_dir else DEFAULT_LOG_DIR
        self.path = self.log_dir / f"{self.channel}.log"
        self._lock = _channel_lock(str(self.path.resolve()))

    def _rotate_if_needed(self) -> None:
        try:
            if self.path.is_file() and self.path.stat().st_size >= _MAX_LOG_BYTES:
                backup = self.path.with_suffix(".log.1")
                if backup.exists():
                    backup.unlink(missing_ok=True)
                self.path.replace(backup)
        except OSError:
            pass

    def log(self, level: str, message: str, **fields: Any) -> None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        lvl = str(level or "INFO").upper()
        safe_msg = str(message).replace("\r", " ").replace("\n", " ")
        if len(safe_msg) > 512:
            safe_msg = safe_msg[:509] + "..."
        extra_str = ""
        if fields:
            safe_fields = {str(k): _sanitize_value(str(k), v) for k, v in fields.items()}
            extra_str = " " + json.dumps(safe_fields, ensure_ascii=False, separators=(",", ":"))
        line = f"[{ts}] [{self.channel}] [{lvl}] {safe_msg}{extra_str}\n"
        with self._lock:
            try:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                self._rotate_if_needed()
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(line)
            except OSError:
                pass

    def info(self, message: str, **fields: Any) -> None:
        self.log("INFO", message, **fields)

    def warn(self, message: str, **fields: Any) -> None:
        self.log("WARN", message, **fields)

    def error(self, message: str, **fields: Any) -> None:
        self.log("ERROR", message, **fields)

    def request_summary(
        self,
        *,
        gen: int,
        finish: str | None,
        prompt_tokens: int,
        reused_tokens: int,
        output_tokens: int,
        decode_tok_s: float,
        prefill_tok_s: float,
        ttft_ms: float,
        duration_s: float,
        draft_accepted: int = 0,
        draft_offered: int = 0,
        extra: dict[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "gen": int(gen),
            "finish": finish or "stop",
            "prompt_tokens": int(prompt_tokens),
            "reused_tokens": int(reused_tokens),
            "output_tokens": int(output_tokens),
            "decode_tok_s": round(float(decode_tok_s), 2),
            "prefill_tok_s": round(float(prefill_tok_s), 2),
            "ttft_ms": round(float(ttft_ms), 2),
            "duration_s": round(float(duration_s), 3),
            "draft_accepted": int(draft_accepted),
            "draft_offered": int(draft_offered),
        }
        if extra:
            payload.update(extra)
        self.info("request_done", **payload)
        from wizza_native_display import request_end
        request_end(payload)


def get_model_logger(
    family: str | None = None,
    *,
    arch: str | None = None,
    model_name: str | None = None,
    block_count: int | None = None,
    log_dir: Path | str | None = None,
) -> WizzaModelLogger:
    ch = resolve_log_channel(family, arch=arch, model_name=model_name, block_count=block_count)
    return WizzaModelLogger(ch, log_dir=log_dir)
