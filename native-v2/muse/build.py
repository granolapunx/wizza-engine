"""Build the standalone 100% Wizza Muse Glimmer CUDA library using the system NVCC.
Build targets: RTX 20/30/40/50
across Windows and Linux, with all 30 GGUF quantization formats & all 900 ordered pairs.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ALL_SMS = (75, 86, 89, 120)
RTX_SMS = (75, 86, 89, 120)


def _supported_sms():
    try:
        out = subprocess.check_output(["nvcc", "--list-gpu-code"], text=True)
        return {tok.strip() for tok in out.split() if tok.strip().startswith("sm_")}
    except Exception:
        return {f"sm_{sm}" for sm in (75, 86, 89, 120)}


def _native_sms():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True,
    )
    return sorted({int(cap.strip().replace(".", "")) for cap in out.splitlines() if cap.strip()})


def _select_targets():
    supported = _supported_sms()
    if "--local-test" in sys.argv:
        targets = _native_sms()
    else:
        requested = None
        for i, arg in enumerate(sys.argv[1:], 1):
            if arg == "--arches" and i + 1 < len(sys.argv):
                requested = sys.argv[i + 1]
            elif arg.startswith("--arches="):
                requested = arg.split("=", 1)[1]
        if requested is None:
            requested = os.environ.get("CUDA_ARCHS", "all" if os.name == "nt" else "native")
        req = requested.strip().lower()
        if req == "all":
            targets = [sm for sm in ALL_SMS if f"sm_{sm}" in supported]
        elif req == "rtx":
            targets = [sm for sm in RTX_SMS if f"sm_{sm}" in supported]
        elif req == "native":
            targets = _native_sms()
        else:
            targets = sorted({int(tok.split("-")[0].replace("sm_", "").replace("a", ""))
                              for tok in req.replace(",", ";").split(";") if tok.strip()})
    if not targets or any(sm < 75 or f"sm_{sm}" not in supported for sm in targets):
        sys.exit(f"Select a CUDA toolkit supporting requested SMs (>= 75): {targets}")
    return targets


def main():
    d = Path(__file__).resolve().parent
    dest = Path(os.environ.get("WIZZA_MUSE_OUTPUT", d.parents[1] / "bin/muse-native-v2")).resolve()
    dest.mkdir(exist_ok=True, parents=True)

    targets = _select_targets()
    threads = os.environ.get("NVCC_THREADS", "4" if os.name == "nt" else "0")
    flags = ["nvcc", "-std=c++17", "-O3", "--use_fast_math", f"--threads={threads}"]
    if os.name == "nt":
        flags.append("-Xcompiler=/MT,/EHsc,/utf-8,/O2")
    else:
        flags.append("-Xcompiler=-fPIC,-pthread,-O3")

    for sm in targets:
        flags.append(f"-gencode=arch=compute_{sm},code=sm_{sm}")
    ptx_sm = max(targets)
    flags.append(f"-gencode=arch=compute_{ptx_sm},code=compute_{ptx_sm}")

    probe = "--test" in sys.argv
    if probe:
        flags.append("-DWIZZA_MUSE_TEST")

    print(f"[wizza-muse] Building {'probe' if probe else 'muse'} | SMs={targets} (+PTX {ptx_sm}) -> {dest}", flush=True)
    with tempfile.TemporaryDirectory(prefix="wizza-muse-") as td:
        temp = Path(td)
        name = ("probe" if probe else "muse") + (".dll" if os.name == "nt" else ".so")
        obj = ("probe" if probe else "muse") + (".obj" if os.name == "nt" else ".o")
        build_env = dict(os.environ, TMP=td, TEMP=td)
        # 2-step compile (-c with parallel threads) then link (--threads=1) avoids Windows nvlink _dlink.reg.c race.
        subprocess.run(flags + ["-c", str(d / "muse.cu"), "-o", obj], cwd=td, env=build_env, check=True)
        link_flags = [f for f in flags if not f.startswith("--threads=")] + ["--threads=1", "--shared", obj, "-o", name]
        subprocess.run(link_flags, cwd=td, env=build_env, check=True)
        subprocess.run(
            [sys.executable, "-c",
             "import ctypes,sys; d=ctypes.CDLL(sys.argv[1]); assert d.ms_abi()==1 and d.ms_max_draft()==15",
             str(temp / name)],
            check=True,
        )
        shutil.copyfile(d / "GGUF-NOTICE.txt", dest / "GGUF-NOTICE.txt")
        staged = dest / (name + ".new")
        shutil.copyfile(temp / name, staged)
        os.replace(staged, dest / name)
        print(f"[wizza-muse] Installed {dest / name} ({(dest / name).stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
