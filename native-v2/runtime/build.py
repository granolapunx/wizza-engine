"""Build Wizza Native Runtime Core (`bin/wizza-runtime-v2/wizza_runtime.{dll,so}`) and run GPU core tests.
RTX builds for Windows x64 and Linux x86-64.
Uses 2-step compile+link to prevent Windows CUDA 12.9/13 nvlink temp-file races on multi-architecture binaries.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT_DIR = ROOT / "bin" / "wizza-runtime-v2"
ALL_ARCHES = (75, 86, 89, 120)


def find_nvcc() -> str:
    nvcc = shutil.which("nvcc")
    if nvcc:
        return nvcc
    for cand in (
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\nvcc.exe",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\nvcc.exe",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe",
        "/usr/local/cuda/bin/nvcc",
    ):
        if Path(cand).is_file():
            return cand
    raise RuntimeError("nvcc not found in PATH or standard CUDA toolkit directories")


def supported_arches(nvcc: str, requested: list[int] | None) -> list[int]:
    out = subprocess.check_output([nvcc, "--list-gpu-code"], text=True)
    avail = {int(tok.split("_")[1]) for tok in out.split() if tok.startswith("sm_") and tok[3:].isdigit()}
    wanted = requested if requested else list(ALL_ARCHES)
    chosen = [a for a in wanted if a in avail]
    if not chosen:
        raise RuntimeError(f"No requested SM arches {wanted} supported by {nvcc}")
    return chosen


def msvc_env() -> dict[str, str]:
    env = os.environ.copy()
    if os.name != "nt" or (shutil.which("cl.exe") and env.get("INCLUDE") and env.get("LIB")):
        return env
    for vcvars in (
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
    ):
        if Path(vcvars).is_file():
            cmd = f'cmd /s /c ""{vcvars}" >nul && set"'
            raw = subprocess.check_output(cmd, shell=True, text=True)
            for line in raw.splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    env[k] = v
            return env
    return env


def gencode_flags(arches: list[int]) -> list[str]:
    flags = []
    for a in arches:
        flags += ["-gencode", f"arch=compute_{a},code=sm_{a}"]
    hi = max(arches)
    flags += ["-gencode", f"arch=compute_{hi},code=compute_{hi}"]
    return flags


def build_runtime(arches: list[int], run_test: bool, gguf_path: str | None) -> Path:
    nvcc = find_nvcc()
    arches = supported_arches(nvcc, arches)
    env = msvc_env()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ext = ".dll" if os.name == "nt" else ".so"
    out_lib = OUT_DIR / f"wizza_runtime{ext}"
    src = HERE / "src" / "models" / "runtime_adapter.cu"
    gc = gencode_flags(arches)

    with tempfile.TemporaryDirectory(prefix="wizza-rt-") as tmp:
        tmp_p = Path(tmp)
        env["TMP"] = str(tmp_p)
        env["TEMP"] = str(tmp_p)
        obj = tmp_p / ("runtime_adapter.obj" if os.name == "nt" else "runtime_adapter.o")
        cc_flags = ["-O2", "/MT"] if os.name == "nt" else ["-O3", "-fPIC"]
        cmd_c = [
            nvcc, "-std=c++17", "-O3", "--threads=4", "-c", str(src), "-o", str(obj),
            *gc, "-Xcompiler", ",".join(cc_flags),
        ]
        print(f"[wizza-runtime] Compiling universal core for SM {arches}...", flush=True)
        subprocess.run(cmd_c, env=env, check=True)

        native_objects = []
        host_tus = [
            HERE / "src" / "inference" / "execution.cpp",
            HERE / "src" / "inference" / "greedy.cpp",
            HERE / "src" / "inference" / "sampled.cpp",
            HERE / "src" / "inference" / "plugin_binding.cpp",
            HERE / "src" / "platform" / "direct_file.cpp",
        ]
        for path in host_tus:
            dst = tmp_p / (path.stem + (".obj" if os.name == "nt" else ".o"))
            command = (["cl.exe", "/nologo", "/std:c++17", "/O2", "/MT", "/EHsc", "/I" + str(HERE / "include"), "/c",
                        str(path), "/Fo:" + str(dst)] if os.name == "nt" else
                       ["c++", "-std=c++17", "-O3", "-fPIC", "-I" + str(HERE / "include"), "-c", str(path), "-o", str(dst)])
            subprocess.run(command, env=env, check=True)
            native_objects.append(str(dst))
        cmd_l = [
            nvcc, "--shared", "--threads=1", str(obj), *native_objects, "-o", str(out_lib),
            *gc, "-lcudart_static",
        ]
        if os.name == "nt":
            cmd_l += ["-Xcompiler", "/MT"]
        else:
            cmd_l += ["-ldl", "-lpthread", "-lrt"]
        subprocess.run(cmd_l, env=env, check=True)
        print(f"[wizza-runtime] Built {out_lib} ({out_lib.stat().st_size / 1e6:.2f} MB)", flush=True)

        # Build Unified 4-Model Central Host CLI (`bin/wizza-runtime-v2/wizza-runtime{.exe,}`)
        host_src = HERE / "src" / "models" / "wizza_runtime_host.cpp"
        host_exe = OUT_DIR / ("wizza-runtime.exe" if os.name == "nt" else "wizza-runtime")
        if os.name == "nt":
            cmd_h = [
                "cl.exe", "/nologo", "/std:c++17", "/O2", "/MT", "/EHsc",
                str(host_src), f"/Fe:{host_exe}", f"/Fo:{tmp_p / 'wizza_runtime_host.obj'}",
            ]
        else:
            cmd_h = [
                "g++", "-std=c++17", "-O3", str(host_src), "-o", str(host_exe), "-ldl", "-lpthread",
            ]
        print(f"[wizza-runtime] Compiling unified host CLI -> {host_exe.name}...", flush=True)
        subprocess.run(cmd_h, env=env, check=True)
        print(f"[wizza-runtime] Built {host_exe} ({host_exe.stat().st_size / 1e6:.2f} MB)", flush=True)

        if run_test:
            execution_test = tmp_p / ("execution_test.exe" if os.name == "nt" else "execution_test")
            test_source = HERE / "tests" / "execution_test.cpp"
            command = (["cl.exe", "/nologo", "/std:c++17", "/O2", "/MT", "/EHsc",
                        str(test_source), *native_objects, "/Fe:" + str(execution_test)] if os.name == "nt"
                       else ["c++", "-std=c++17", "-O2", "-pthread", str(test_source), *native_objects,
                             "-o", str(execution_test), "-ldl"])
            subprocess.run(command, cwd=tmp_p, env=env, check=True)
            subprocess.run([str(execution_test)], cwd=tmp_p, env=env, check=True)
            test_src = HERE / "tests" / "runtime_test.cu"
            test_exe = tmp_p / ("runtime_test.exe" if os.name == "nt" else "runtime_test")
            t_arches = [89] if 89 in arches else [arches[-1]]
            cmd_t = [
                nvcc, "-std=c++17", "-O2", "--threads=4", str(test_src), "-o", str(test_exe),
                *gencode_flags(t_arches), "-lcudart_static",
            ]
            if os.name == "nt":
                cmd_t += ["-Xcompiler", "/MT"]
            else:
                cmd_t += ["-ldl", "-lpthread", "-lrt"]
            print(f"[wizza-runtime] Building & running GPU verification suite...", flush=True)
            subprocess.run(cmd_t, env=env, check=True)
            run_cmd = [str(test_exe)] + ([gguf_path] if gguf_path else [])
            subprocess.run(run_cmd, env=env, check=True)

    return out_lib


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arches", default="", help="Comma-separated SM arches (default: RTX 75/86/89/120)")
    p.add_argument("--test", action="store_true", help="Build and execute on-GPU CUDA core tests")
    p.add_argument("--gguf", default="", help="Optional GGUF path to verify multi-shard loader")
    args = p.parse_args()
    arches = [int(x) for x in args.arches.split(",") if x.strip()] if args.arches else []
    build_runtime(arches, args.test, args.gguf or None)


if __name__ == "__main__":
    main()
