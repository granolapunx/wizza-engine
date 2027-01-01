"""Native console events shared by all model bridges and Studio."""
from collections import deque
from contextlib import contextmanager
import os
import re
import sys
import statistics
import tempfile
import threading
import time

# Only known structured events are forwarded to Studio. Never echo arbitrary
# stderr, raw request fields, user paths or tracebacks to a connected browser.
_EVENTS = deque(maxlen=96)
_LOCK = threading.Lock()
_LINE = re.compile(r"^\[wizza\] (\d\d:\d\d:\d\d)  (BOOT|CACHE|READY|TUNE|REQ|DONE|DRAFT|WARN|ERROR|LOAD) +(.+)$")


def event(tag, message):
    # A closed console must not fail a generation. Write each event atomically.
    try:
        sys.stdout.write(f"[wizza] {time.strftime('%H:%M:%S')}  {tag:<7} {message}\n")
        sys.stdout.flush()
    except (OSError, ValueError):
        pass


def observe(line):
    match = _LINE.match(line.rstrip("\r\n"))
    if match:
        stamp, tag, message = match.groups()
        with _LOCK:
            _EVENTS.append(dict(time=stamp, tag=tag, message=message[:480]))


def recent():
    with _LOCK:
        return list(_EVENTS)


def native_line(line):
    """Translate the existing DLL's startup messages without changing its ABI."""
    if line.startswith("[nemo-native] "):
        text = line[14:].strip()
        event("CACHE" if "slot" in text or "expert" in text else "BOOT", text)
    else:
        sys.stderr.write(line)
        sys.stderr.flush()


def forward_worker(stream):
    # The host's stdout is reserved for framed IPC. Only stderr is display text.
    with stream:
        for line in stream:
            native_line(line.decode("utf-8", "replace").replace("\r\n", "\n"))


@contextmanager
def capture_nano_boot():
    # nc_init writes to C stderr. In-process only, during startup before the
    # HTTP server listens. A worker already has its own dedicated stderr pipe.
    if os.environ.get("WIZZA_RUN_ID") or not hasattr(sys.stderr, "_style_line"):
        yield
        return
    try:
        sys.stderr.flush()
        sink = tempfile.TemporaryFile()
    except (OSError, ValueError):
        yield
        return
    with sink:
        try:
            saved = os.dup(2)
        except OSError:
            yield
            return
        try:
            os.dup2(sink.fileno(), 2)
        except OSError:
            os.close(saved)
            yield
            return
        try:
            yield
        finally:
            try:
                os.dup2(saved, 2)
            finally:
                os.close(saved)
            sink.seek(0)
            for line in sink:
                native_line(line.decode("utf-8", "replace"))


def record_request(data, history, record, prefill):
    """Session peaks and median of retained requests, independent of file log rotation."""
    history.appendleft(record)
    samples = [r["decode_tok_s"] for r in history if r.get("decode_tok_s", 0) > 0]
    data.update(peak_prefill_tok_s=max(data.get("peak_prefill_tok_s", 0), prefill),
                peak_decode_tok_s=max(data.get("peak_decode_tok_s", 0), record["decode_tok_s"]),
                median_decode_tok_s=statistics.median(samples) if samples else 0)


def request_start(live, thinking):
    event("REQ", f"#{live['gen']}  prompt={live['prompt_total']:,} tok  max_new={live['max_tokens']:,}  "
                 f"thinking={'on' if thinking else 'off'}")


def request_end(p):
    detail = (f"#{p['gen']}  gen={p['output_tokens']:,} tok  decode={p['decode_tok_s']:.1f} tok/s  "
              f"prefill={p['prefill_tok_s']:.1f} tok/s  TTFT={p['ttft_ms']:.0f} ms  "
              f"time={p['duration_s']:.2f} s  ({p['finish']})")
    event("DONE", detail)
    parts = []
    if p["draft_offered"]:
        a, b = p["draft_accepted"], p["draft_offered"]
        parts.append(f"draft={a:,}/{b:,} ({100*a/b:.1f}%)")
    if p.get("expert_cache_lookups"):
        parts.append(f"cache={100*p['expert_cache_hits']/p['expert_cache_lookups']:.1f}% hit")
    if p.get("reused_tokens"):
        parts.append(f"reused={p['reused_tokens']:,} tok")
    if parts:
        event("DRAFT" if p["draft_offered"] else "CACHE", f"#{p['gen']}  " + "  ".join(parts))


def tune_summary(label, tuning):
    rates = tuning.get("rates") or {}
    key = str(tuning.get("window", 0))
    if tuning.get("confidence"):
        key = "confidence8" if key == "8" else "confidence"
    parts = [label, str(tuning.get("source", "auto"))]
    if rates.get("0"):
        parts.append(f"Direct {rates['0']:.1f} tok/s")
    if key != "0" and rates.get(key):
        parts.append(f"DFlash2 {rates[key]:.1f} tok/s")
    trial = (tuning.get("cpu") or {}).get(key, {})
    if trial.get("selected"):
        parts.append(f"CPU overlap {trial['workers']} workers")
    event("TUNE", " · ".join(parts))
