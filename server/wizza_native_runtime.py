"""Wizza Native Runtime — Unified 4-Model Descriptor, Planner, Zero-llama.cpp Policy,
and Structured Observer Telemetry (Sections 1, 3, 5, 7, 9 of Wizza Native Runtime Spec).

Covers all four Wizza Native models (Windows x64 & Linux x86-64) under the central host:
  0. Central Host     -> native-v2/runtime -> bin/wizza-runtime-v2/wizza_runtime.{dll,so} + wizza-runtime{.exe,}
  1. NemoChonk Nano   -> native-v2/nemo    -> bin/nemo-native-v2/nemo.{dll,so}
  2. Muse Glimmer 30B -> native-v2/muse    -> bin/muse-native-v2/muse.{dll,so}
  3. Qwen4 35B A3B    -> native-v2/qwen4   -> bin/qwen4-native-v2/qwen4.{dll,so}
  4. Flash Next 48L   -> native-v2/qwen4   -> bin/qwen4-native-v2/qwen4.{dll,so}

Policy:
  - Retain upstream ggml headers/tables/notices only; NEVER build, link, or fall back to Strata
    or llama.cpp (libllama, llama.dll, llama-server, wizza-gguf, strata-vision) for any model.
  - Telemetry strictly separates `requested`, `planned`, and `active` states and emits `None`
    ("unavailable") rather than fabricated 0% or unverified NVLink/DFlash2 badges.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

WIZZA_NATIVE_MODELS = ("nemochonk", "muse-glimmer", "qwen4exp", "flash-next")
FORBIDDEN_LLAMACPP_TOKENS = (
    "llama-server", "llama.dll", "libllama", "llama-common",
    "llama-server-impl", "wizza-gguf", "strata-vision",
    "wizza-engine.exe", "wizza-flashnext.exe",
)


def short_sha256(path: Path, sample_bytes: int = 1 << 20) -> str:
    """Fast deterministic fingerprint (size + head + tail SHA-256 prefix) for multi-GB GGUFs,
    or full SHA-256 for binaries <= 64 MiB."""
    p = Path(path)
    if not p.is_file():
        return ""
    sz = p.stat().st_size
    h = hashlib.sha256()
    if sz <= (64 << 20):
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(4 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
    h.update(struct.pack("<Q", sz))
    with p.open("rb") as f:
        h.update(f.read(min(sample_bytes, sz)))
        if sz > sample_bytes:
            f.seek(max(0, sz - sample_bytes))
            h.update(f.read(min(sample_bytes, sz)))
    return h.hexdigest()[:16]


def assert_no_llamacpp_plan(cfg: dict[str, Any], *, strict: bool = True) -> list[str]:
    """Audit a resolved config/plan to guarantee zero llama.cpp runtime or fallback usage.
    Returns a list of violations; raises ValueError when strict=True and violations exist."""
    violations: list[str] = []
    fam = str(cfg.get("family") or cfg.get("arch") or "").lower()
    is_core_four = fam in ("nemochonk", "muse-glimmer", "qwen4", "qwen4exp", "flash-next", "flashnext")
    if not is_core_four:
        return violations

    ek = str(cfg.get("engine_kind") or "").lower()
    if ek == "llamacpp":
        violations.append(f"Forbidden engine_kind='llamacpp' for Wizza Native model family={fam!r}")

    exe = str(cfg.get("exe") or "").lower()
    for bad in FORBIDDEN_LLAMACPP_TOKENS:
        if bad in exe:
            violations.append(f"Forbidden llama.cpp executable {cfg.get('exe')!r} matched {bad!r}")

    for arg in (cfg.get("args") or []):
        low = str(arg).lower()
        for bad in FORBIDDEN_LLAMACPP_TOKENS:
            if bad in low:
                violations.append(f"Forbidden llama.cpp arg {arg!r} matched {bad!r}")

    if strict and violations:
        raise ValueError(
            "Wizza Native Runtime prohibits llama.cpp for all 4 core models: " + "; ".join(violations)
        )
    return violations


@dataclass
class ModelDescriptor:
    family: str
    arch: str
    target_path: str
    target_sha16: str
    draft_path: str | None
    draft_sha16: str | None
    n_layer: int
    n_embd: int
    n_experts: int
    max_context: int
    target_bytes: int
    draft_bytes: int
    quant_summary: dict[str, int] = field(default_factory=dict)
    runtime_binary: str = ""
    uses_llamacpp: bool = False
    ggml_notice: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_model_descriptor(
    target_path: Path,
    *,
    draft_path: Path | None = None,
    wizza_root: Path = ROOT,
) -> ModelDescriptor:
    """Inspect a GGUF file (without allocating GPU memory) and produce a verified ModelDescriptor."""
    from wizza_autotune import inspect_gguf_spec

    tp = Path(target_path).resolve()
    if not tp.is_file():
        raise FileNotFoundError(f"Model GGUF not found: {tp}")
    spec = inspect_gguf_spec(tp)
    dp = Path(draft_path).resolve() if (draft_path and Path(draft_path).is_file()) else None
    dspec = inspect_gguf_spec(dp) if dp else None

    ext = ".dll" if os.name == "nt" else ".so"
    exe_ext = ".exe" if os.name == "nt" else ""
    if spec.arch == "nemochonk":
        fam = "nemochonk"
        rt_bin = f"bin/nemo-native-v2/nemo{ext}"
        notice = "native-v2/nemo/GGUF-NOTICE.txt"
    elif spec.arch == "muse-glimmer":
        fam = "muse-glimmer"
        rt_bin = f"bin/muse-native-v2/muse{ext}"
        notice = "native-v2/muse/GGUF-NOTICE.txt"
    elif spec.arch == "qwen4exp" and spec.block_count == 48:
        fam = "flash-next"
        rt_bin = f"bin/qwen4-native-v2/qwen4{ext}"
        notice = "native-v2/runtime/third_party/ggml/LICENSE"
    elif spec.arch == "qwen4exp":
        fam = "qwen4exp"
        rt_bin = f"bin/qwen4-native-v2/qwen4{ext}"
        notice = "native-v2/runtime/third_party/ggml/LICENSE"
    else:
        fam = spec.arch or "unknown"
        rt_bin = ""
        notice = "LICENSE"

    q_sum: dict[str, int] = {}
    for k, v in (getattr(spec, "tensor_type_counts", None) or {}).items():
        q_sum[str(k)] = int(v)

    return ModelDescriptor(
        family=fam,
        arch=spec.arch,
        target_path=str(tp),
        target_sha16=short_sha256(tp),
        draft_path=str(dp) if dp else None,
        draft_sha16=short_sha256(dp) if dp else None,
        n_layer=int(spec.block_count or 0),
        n_embd=int(spec.embedding_length or 0),
        n_experts=int(spec.expert_count or 0),
        max_context=int(spec.context_length or 0),
        target_bytes=int(round((spec.total_gib or 0.0) * (1 << 30))),
        draft_bytes=int(round((dspec.total_gib or 0.0) * (1 << 30))) if dspec else 0,
        quant_summary=q_sum,
        runtime_binary=rt_bin,
        uses_llamacpp=False,
        ggml_notice=notice,
    )


def format_observer_telemetry(
    *,
    backend: str,
    abi_version: int,
    target_sha16: str,
    draft_sha16: str | None,
    requested_context: int,
    allocated_context: int,
    used_context: int,
    draft_requested: bool,
    draft_active: bool,
    verify_rows: int | None,
    prefix_reused: int | None,
    gpu_uuids: list[str] | None = None,
    transport: str = "local",
    nvlink_confirmed: bool | None = None,
    fallback_reason: str = "",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Section 9 Observer telemetry: strictly separates requested/planned/active,
    uses None ('unavailable') when unmeasured, and never fabricates NVLink or DFlash2 badges."""
    doc: dict[str, Any] = {
        "wizza_native_runtime": True,
        "uses_llamacpp": False,
        "backend": backend,
        "abi_version": abi_version,
        "target_sha16": target_sha16 or None,
        "draft_sha16": draft_sha16 or None,
        "requested": {
            "context": requested_context,
            "draft": draft_requested,
        },
        "planned": {
            "context": allocated_context,
            "draft": draft_active,
            "transport": transport,
            "nvlink_confirmed": nvlink_confirmed,
            "fallback_reason": fallback_reason or None,
        },
        "active": {
            "context_used": used_context,
            "draft_active": draft_active,
            "verify_rows": verify_rows,
            "prefix_reused_tokens": prefix_reused,
            "gpu_uuids": gpu_uuids if gpu_uuids is not None else None,
        },
    }
    if extra:
        doc.update(extra)
    return doc


def audit_four_model_binaries(wizza_root: Path = ROOT) -> dict[str, Any]:
    """Verify central runtime host and all four Wizza Native binaries exist with zero llama.cpp/Strata imports."""
    ext = ".dll" if os.name == "nt" else ".so"
    exe_ext = ".exe" if os.name == "nt" else ""
    targets = {
        "runtime_core": wizza_root / f"bin/wizza-runtime-v2/wizza_runtime{ext}",
        "runtime_host": wizza_root / f"bin/wizza-runtime-v2/wizza-runtime{exe_ext}",
        "nemochonk": wizza_root / f"bin/nemo-native-v2/nemo{ext}",
        "muse-glimmer": wizza_root / f"bin/muse-native-v2/muse{ext}",
        "qwen4exp": wizza_root / f"bin/qwen4-native-v2/qwen4{ext}",
        "flash-next": wizza_root / f"bin/qwen4-native-v2/qwen4{ext}",
        "qwen4_pipeline": wizza_root / f"bin/qwen4-native-v2/qwen4-pipeline{ext}",
        "qwen4_hc": wizza_root / f"bin/qwen4-native-v2/qwen4_hc_q4lite{ext}",
        "flash_next_hc": wizza_root / f"bin/qwen4-native-v2/qwen4_hc_flashnext{ext}",
    }
    report: dict[str, Any] = {}
    for name, path in targets.items():
        if not path.is_file():
            report[name] = dict(present=False, path=str(path), llamacpp_free=None)
            continue
        imports = _read_pe_imports(path) if os.name == "nt" else _read_elf_imports(path)
        if not imports:
            raise ValueError(f"Cannot verify native dependencies for {path}")
        bad = [imp for imp in imports if any(tok in imp.lower() for tok in FORBIDDEN_LLAMACPP_TOKENS)]
        report[name] = dict(
            present=True,
            path=str(path),
            size_bytes=path.stat().st_size,
            sha256_16=short_sha256(path),
            imports=imports,
            llamacpp_free=(len(bad) == 0),
            forbidden_imports=bad,
        )
    return report


def _read_elf_imports(path: Path) -> list[str]:
    """Inspect direct DT_NEEDED entries without loading the binary. Requires binutils."""
    result = subprocess.run(
        ["readelf", "-dW", str(path.resolve())], env={**os.environ, "LC_ALL": "C"},
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30, check=True,
    )
    names = []
    for line in result.stdout.splitlines():
        if "(NEEDED)" in line:
            _, sep, value = line.partition("[")
            if not sep or not value.rstrip().endswith("]") or not value.rstrip()[:-1]:
                raise ValueError(f"Invalid ELF dependency in {path}")
            names.append(value.rstrip()[:-1])
    return names


def _read_pe_imports(path: Path) -> list[str]:
    try:
        b = path.read_bytes()
        if b[:2] != b"MZ":
            return []
        pe = struct.unpack_from("<I", b, 0x3C)[0]
        if b[pe:pe + 4] != b"PE\0\0":
            return []
        n_sec = struct.unpack_from("<H", b, pe + 6)[0]
        opt_sz = struct.unpack_from("<H", b, pe + 20)[0]
        opt = pe + 24
        magic = struct.unpack_from("<H", b, opt)[0]
        dd_off = opt + (112 if magic == 0x20B else 96)
        imp_rva, _ = struct.unpack_from("<II", b, dd_off + 8)
        sec_off = opt + opt_sz
        secs = []
        for i in range(n_sec):
            s = sec_off + i * 40
            vsz, vrva, rsz, rptr = struct.unpack_from("<IIII", b, s + 8)
            secs.append((vrva, max(vsz, rsz), rptr))
        def rva2off(r: int) -> int | None:
            for vrva, sz, rptr in secs:
                if vrva <= r < vrva + sz:
                    return rptr + (r - vrva)
            return None
        dlls: list[str] = []
        off = rva2off(imp_rva)
        while off is not None:
            _, _, _, name_rva, _ = struct.unpack_from("<IIIII", b, off)
            if not name_rva:
                break
            no = rva2off(name_rva)
            if no is None:
                break
            dlls.append(b[no:b.index(b"\0", no)].decode("ascii", "replace"))
            off += 20
        return dlls
    except Exception:
        return []
