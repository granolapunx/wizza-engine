"""Native session admission. Keep target quantization and token budgets immutable."""
import ctypes as c
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = {"nemochonk": 1, "muse-glimmer": 2, "qwen4": 3, "flashnext": 4}


def select_device(gpus, masked, preferred=None):
    """Respect the first logical device of an explicit mask, including UUID order."""
    if not gpus:
        return None
    if masked:
        return gpus[0]
    eligible = [g for g in gpus if g.cc >= 75]
    if preferred is not None:
        return next((g for g in eligible if g.index == int(preferred)), None)
    def score(g):
        free = g.vram_free_mib if g.vram_free_mib >= 0 else g.vram_total_mib
        return (min(free, g.vram_total_mib), g.cc, g.pcie_width, -g.index)
    return max(eligible, key=score, default=None)


def inspect_session(cfg):
    family = cfg["family"]
    ctx = int(cfg["max_context"])
    if not 0 < ctx <= 0xffffffff:
        raise ValueError("Invalid requested context")
    stem = {1: "nemo", 2: "muse"}.get(FAMILIES[family], "qwen4")
    target = cfg.get(stem + "_target") or cfg["target_gguf"]
    draft = cfg.get("dflash2_pack" if stem == "qwen4" else stem + "_draft")
    if stem == "qwen4" and (cfg.get("disable_qwen_draft") or
            os.getenv("WIZZA_QWEN4_DFLASH2", "").lower() in ("0", "false", "off", "no")):
        draft = None
    # Mirror the Nano loader. Its pack verifier also checks target identity.
    if stem == "nemo" and draft == "pack":
        from wizza_nemo import COMPACT, BUILTIN
        draft = COMPACT if (ROOT / COMPACT).is_file() else BUILTIN
    lib = c.CDLL(str(ROOT / "bin/wizza-runtime-v2" / ("wizza_runtime.dll" if os.name == "nt" else "wizza_runtime.so")))
    lib.wizza_prepare_session.argtypes = (c.c_char_p, c.c_char_p, c.c_uint32)
    lib.wizza_prepare_session.restype = c.c_char_p
    lib.wizza_last_error.restype = c.c_char_p
    def path(value):
        return str((ROOT / str(value)).resolve()).encode("utf8") if value else None
    raw = lib.wizza_prepare_session(path(target), path(draft), ctx)
    if not raw:
        raise RuntimeError(lib.wizza_last_error().decode("utf8", "replace"))
    plan = json.loads(raw)
    if plan["family_id"] != FAMILIES[family] or plan["context"] != ctx:
        raise ValueError("Host plan and requested model do not match")
    plan["target_types"] = [i for i in range(64) if plan["quant_mask"] & (1 << i)]
    plan["transport"] = "local"
    plan["visible_candidates"] = cfg.get("host_visible_candidates")
    plan["physical_gpu"] = cfg.get("host_physical_gpu")
    return plan


class Throughput:
    """Accumulate per-session decode time separately from prompt processing."""
    def __init__(self):
        self.tokens = self.seconds = self.requests = 0
        self.accepted = self.offered = 0

    def observe(self, data):
        rate = data.get("last_decode_tok_s") or 0
        count = max(0, (data.get("last_decode_tokens") or 0) - 1)
        if count and rate > 0:
            self.seconds += count / rate
            self.tokens += count
        self.requests += 1
        self.accepted += data.get("last_draft_accepted") or 0
        self.offered += data.get("last_draft_offered") or 0
        return dict(requests=self.requests, decode_tokens=self.tokens,
                    pooled_decode=round(self.tokens / self.seconds, 3) if self.seconds else None,
                    acceptance=round(self.accepted / self.offered, 4) if self.offered else None)


class VerifyTuner:
    """Compare actual target-approved tokens per second on a single greedy request.

    The decoder still verifies every proposed ID. This only selects how many
    candidates are proposed, never how many tokens may be returned.
    """
    def __init__(self, width):
        self.full = self.width = width
        self.short = min(3, width)
        self.rounds = self.commits = 0
        self.elapsed = 0.0
        self.reference = None
        self.stage = "full"

    def record(self, accepted, elapsed):
        if self.stage == "settled" or elapsed <= 0 or self.full <= self.short:
            return
        self.commits += accepted + 1
        self.elapsed += elapsed
        self.rounds += 1
        if self.stage == "full" and self.rounds == 10:
            # Keep the baseline direct-mode guard for consistently poor drafts.
            if self.commits < 22 or self.commits >= 30:
                self.stage = "settled"
                return
            self.reference = self.commits / self.elapsed
            self.stage = "trial"
            self.width = self.short
            self.rounds = self.commits = 0
            self.elapsed = 0.0
        elif self.stage == "trial" and self.rounds == 6:
            if self.commits / self.elapsed < self.reference * 1.08:
                self.width = self.full
            self.stage = "settled"


def calibration_key(cfg, root=ROOT):
    """Scope local A/B results to the full hardware, model and binary identity."""
    import hashlib
    from wizza_native_runtime import short_sha256
    family = cfg["family"]
    stem = {1: "nemo", 2: "muse"}.get(FAMILIES[family], "qwen4")
    target = root / cfg[stem + "_target"]
    draft = cfg.get("dflash2_pack" if stem == "qwen4" else stem + "_draft")
    if stem == "nemo" and draft == "pack":
        from wizza_nemo import COMPACT, BUILTIN
        draft = COMPACT if (root / COMPACT).is_file() else BUILTIN
    paths = [target, root / "bin" / (stem+"-native-v2") / (stem+(".dll" if os.name=="nt" else ".so")),
             root / "bin/wizza-runtime-v2" / ("wizza-runtime.exe" if os.name=="nt" else "wizza-runtime"),
             root / "server/wizza_host_worker.py", root / "server/wizza_runtime_client.py",
             root / "native-v2" / stem / (stem+"_native_decoder.py")]
    if stem=="qwen4" and os.getenv("WIZZA_Q4_PIPELINE")=="1":
        paths[1]=paths[1].with_name("qwen4-pipeline"+paths[1].suffix)
    if stem=="qwen4":
        # Pre-v3 distributions can lack the optional execution bridge.
        for p in (root / "native-v2/runtime/python/wizza_execution.py",
                  root / "bin/wizza-runtime-v2" / ("wizza_runtime.dll" if os.name=="nt" else "wizza_runtime.so")):
            if p.is_file():
                paths.append(p)
    if draft and not (stem == "qwen4" and cfg.get("disable_qwen_draft")):
        paths.append(root / draft)
    ids = [short_sha256(p) for p in paths]
    if not all(ids):
        raise ValueError("Incomplete runtime identity")
    key = [family, cfg["max_context"], cfg["host_device_id"], cfg.get("nemo_race"), ids]
    if stem=="qwen4":
        key.append(sorted((k, v) for k, v in os.environ.items()
                          if k.startswith(("WIZZA_Q4_", "WIZZA_CPU_"))))
    return hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()


def use_host(cfg, root=ROOT):
    mode = os.getenv("WIZZA_RUNTIME_HOST", "auto").strip().lower()
    if mode != "auto":
        return mode not in ("0", "off", "false")
    # An in-process binding must never change device placement.
    if (cfg.get("host_visible_candidates") != 1 or not cfg.get("host_device_id")
            or "host_gpu_mask" in cfg or cfg.get("host_gpu_uuid")):
        return True
    cache = root / "cache" / "host-ab"
    if not cache.is_dir():
        return True
    try:
        record = json.loads((cache / (calibration_key(cfg,root)+".json")).read_text("utf8"))
        trials = record["trials"]
        # Both orders must agree. Never train from dissimilar user prompts.
        return not (len(trials) == 2 and all(
            t["equal"] is True and t["count"] >= 16 and
            0 < t["host_decode"] < t["base_decode"] and
            t["host_seconds"] > t["base_seconds"] > 0 for t in trials))
    except (ValueError, KeyError, OSError, TypeError):
        return True
