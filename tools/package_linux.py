"""Stage 100% Wizza Native Linux x86-64 release package (zero Strata, zero llama.cpp)."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def install(out: Path, source: Path, name: str, executable: bool = False) -> None:
    path = out / name
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, path)
    if path.suffix in {".py", ".sh"}:
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    path.chmod(0o755 if (executable or path.suffix == ".sh") else 0o644)


def stage(out: Path, bin_dir: Path | None = None, wheels: Path | None = None) -> None:
    out.mkdir(parents=True, exist_ok=False)
    (out / "models").mkdir()
    (out / "logs").mkdir()
    src_bin = bin_dir or (ROOT / "bin")

    # 1. Server, Web UI, Configs, Bridges, License & Upstream GGML Notices
    patterns = (
        "LICENSE", "README.md", "start-wizza-linux.sh",
        "native-v2/runtime/third_party/ggml/LICENSE",
        "native-v2/runtime/third_party/ggml/GGML-NOTICE.txt",
        "native-v2/muse/GGUF-NOTICE.txt",
        "native-v2/nemo/GGUF-NOTICE.txt",
        "native-v2/qwen4/*.py",
        "native-v2/muse/*.py",
        "native-v2/nemo/*.py",
        "config/*.json", "config/*.jinja",
        "native-v2/runtime/python/*.py", "tools/linux_drafts.py",
        "docs/licenses/*", "docs/assets/*", "docs/*.md", "requirements.txt",
        "models/README.md",
        "server/*.py",
        "tools/build_linux.py",
        "tools/wizza_*.py",
        "native-v2/nemo/*.json",
        "native-v2/muse/*.json",
        "native-v2/qwen4/*.json",
        "web/*",
    )
    for pat in patterns:
        for f in sorted(ROOT.glob(pat)):
            if f.is_file():
                install(out, f, f.relative_to(ROOT).as_posix())

    # 2. Four-Model Wizza Native Binaries + Unified Central Host (ZERO Strata / llama.cpp!)
    native_bins = [
        ("wizza-runtime-v2/wizza_runtime.so", False),
        ("wizza-runtime-v2/wizza-runtime", True),
        ("qwen4-native-v2/qwen4.so", False),
        ("qwen4-native-v2/qwen4-pipeline.so", False),
        ("qwen4-native-v2/qwen4_hc_q4lite.so", False),
        ("qwen4-native-v2/qwen4_hc_flashnext.so", False),
        ("muse-native-v2/muse.so", False),
        ("nemo-native-v2/nemo.so", False),
    ]
    for rel, is_exe in native_bins:
        src = src_bin / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing Wizza Native Linux binary: {src}")
        install(out, src, "bin/" + rel, executable=is_exe)

    for pat in ("*-dflash2-*.zip", "*-dflash2-*.gguf", "*-dflash2-*.gguf.index.json"):
        for src in sorted(src_bin.glob(pat)):
            install(out, src, "bin/" + src.name)
    # Verify via unified central host
    host = (out / "bin/wizza-runtime-v2/wizza-runtime").resolve()
    subprocess.run([str(host), "verify-all"], check=True, timeout=30)

    if wheels and wheels.is_dir():
        for whl in sorted(wheels.glob("*.whl")):
            install(out, whl, "bin/wheels/" + whl.name)

    entries = []
    for path in sorted(out.rglob("*")):
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            h = digest.hexdigest()
            entries.append(f"{h}  {path.relative_to(out).as_posix()}")
    (out / "SHA256SUMS").write_text("\n".join(entries) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--bin-dir", type=Path, default=None)
    p.add_argument("--wheels", type=Path, default=None)
    args = p.parse_args()
    stage(args.out, args.bin_dir, args.wheels)
