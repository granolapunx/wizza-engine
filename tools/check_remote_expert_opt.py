#!/usr/bin/env python3
"""Guard the remote expert optimization's routing-width geometry.

RemoteExpertOpt and RemoteExperts size and index their per-window tables with
the compiled model's top-k.  Qwen4 (q4_lite) routes 8 experts while Flash-Next
routes 10; a hardcoded top-10 shifts every token's rows in multi-token windows
and can write past the verifier's parts buffer.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "native-v2/runtime/src/core"


def main() -> int:
    opt = (CORE / "remote_expert_opt.cu").read_text(encoding="utf-8")
    exp = (CORE / "remote_experts.cpp").read_text(encoding="utf-8")

    checks = [
        (
            "remote_expert_opt.cu derives K from kCompiledGeometry.n_expert_used",
            r"constexpr\s+int\s+K\s*=\s*\(int\)\s*wizza::core::kCompiledGeometry\.n_expert_used\s*;",
            opt,
        ),
        (
            "remote_expert_opt.cu includes geometry.hpp",
            r'#include\s+"wizza/core/geometry\.hpp"',
            opt,
        ),
        (
            "remote_experts.cpp sizes CAP from kCompiledGeometry.n_expert_used",
            r"CAP\s*=\s*wizza::kernels::kWindowMaxT\s*\*\s*wizza::core::kCompiledGeometry\.n_expert_used",
            exp,
        ),
    ]
    failed = []
    for label, pattern, text in checks:
        if re.search(pattern, text) is None:
            failed.append(label)
    if re.search(r"\bK\s*=\s*10\b", opt):
        failed.append("remote_expert_opt.cu must not hardcode K = 10")
    if re.search(r"kWindowMaxT\s*\*\s*10\b", exp):
        failed.append("remote_experts.cpp must not hardcode a top-10 CAP")
    import sys
    sys.path.insert(0, str(ROOT / "server"))
    from wizza_engine import safe_remote_args
    for extra in ([], ["--draft-model", "test.pack"]):
        base = ["--expert-cache-device1", "auto", *extra]
        requested = [*base, "--remote-expert-opt"]
        if safe_remote_args(requested, set()) != base:
            failed.append("legacy workers must retain cache and draft only")
        if safe_remote_args(requested, {"remote-topk-v1"}) != requested:
            failed.append("new workers must retain optimized remote routing")
    import wizza_router as router
    from unittest.mock import patch
    for stem in ("wizza-engine", "wizza-engine-direct", "wizza-flashnext"):
        alt = "bin/" + ("wizza-flashnext" if stem == "wizza-flashnext" else "wizza-engine") + "-allbits.exe"
        cfg = dict(exe="bin/" + stem + ".exe", args=["--native", "model.gguf", *requested])
        with patch.object(router, "verified_allbits", return_value=alt) as verify, patch.object(
                router.q4, "pack_features", side_effect=lambda p: {"remote-topk-v1"} if p == ROOT / alt else set()):
            assert router.choose_remote_worker(cfg, ROOT) is cfg
            cfg["_auto_remote"] = True
            assert router.choose_remote_worker(cfg, ROOT)["exe"] == alt
            verify.assert_called_once_with(ROOT, ROOT / "model.gguf", stem == "wizza-flashnext")
            verify.return_value = None
            assert router.choose_remote_worker(cfg, ROOT) is cfg
    if failed:
        for item in failed:
            print(f"FAIL: {item}")
        return 1
    print("OK: remote expert tables follow the compiled top-k geometry")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
