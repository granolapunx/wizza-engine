"""Build Wizza Native Qwen4 (40L) & Flash Next (48L) CUDA runtime (`bin/qwen4-native-v2/qwen4.{dll,so}`).
RTX builds for Windows x64 and Linux x86-64.
Uses 2-step compile+link to prevent Windows CUDA 12.9/13 nvlink temp-file races.
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT_DIR = ROOT / "bin" / "qwen4-native-v2"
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
    raise RuntimeError("nvcc not found in PATH or standard CUDA toolkit locations")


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
            raw = subprocess.check_output(f'cmd /s /c ""{vcvars}" >nul && set"', shell=True, text=True)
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


def find_cmake_and_ninja() -> tuple[str, str]:
    cmake = shutil.which("cmake")
    if not cmake:
        for cand in (r"C:\Program Files\CMake\bin\cmake.exe", "/usr/bin/cmake", "/usr/local/bin/cmake"):
            if Path(cand).is_file():
                cmake = cand
                break
    ninja = shutil.which("ninja")
    if not ninja:
        for cand in (
            str(Path(sys.executable).parent / "Scripts" / "ninja.exe"),
            str(Path(os.getenv("LOCALAPPDATA", Path.home() / "AppData/Local")) / "Programs/Python/Python310/Scripts/ninja.exe"),
            r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe",
            "/usr/bin/ninja",
        ):
            if Path(cand).is_file():
                ninja = cand
                break
    if not cmake or not ninja:
        raise RuntimeError(f"cmake/ninja not found (cmake={cmake}, ninja={ninja})")
    return cmake, ninja


def cmake_cuda_arch_str(arches: list[int]) -> str:
    hi = max(arches)
    parts = [f"{a}-real" for a in arches] + [f"{hi}-virtual"]
    return ";".join(parts)


def build_hypercore_dll(geometry: str, arches: list[int], nvcc: str, env: dict[str, str]) -> Path:
    cmake, ninja = find_cmake_and_ninja()
    rt_src = ROOT / "native-v2" / "runtime"
    build_dir = rt_src / f".build-{geometry}"
    ninja_file = build_dir / "build.ninja"
    if os.name == "nt" and ninja_file.is_file():
        ntxt = ninja_file.read_text(encoding="utf-8", errors="ignore")
        if any(tok in ntxt for tok in (" -MD", " /MD")):
            print(f"[wizza-hc] Purging stale /MD build directory {build_dir} for static /MT rebuild...", flush=True)
            shutil.rmtree(build_dir)
    tmp_root = Path(r"C:\Temp\wizza-nvcc") if os.name == "nt" else Path(tempfile.gettempdir()) / "wizza-nvcc"
    tmp_root.mkdir(parents=True, exist_ok=True)
    cenv = env.copy()
    cenv["TMP"] = str(tmp_root)
    cenv["TEMP"] = str(tmp_root)

    arch_str = cmake_cuda_arch_str(arches)
    out_name = ("qwen4_hc_flashnext" if geometry == "flash_next" else f"qwen4_hc_{geometry.replace('_', '')}")
    ext = ".dll" if os.name == "nt" else ".so"
    built_file = build_dir / (out_name + ext)
    dest_file = OUT_DIR / (out_name + ext)

    cfg_cmd = [
        cmake, "-S", str(rt_src), "-B", str(build_dir), "-G", "Ninja",
        f"-DCMAKE_MAKE_PROGRAM={ninja}",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_CUDA_COMPILER={nvcc}",
        f"-DCMAKE_CUDA_ARCHITECTURES={arch_str}",
        f"-DWIZZA_GEOMETRY={geometry}",
        "-DWIZZA_BUILD_SHARED_CORE=ON",
        "-DWIZZA_DIRECT_WORKER=OFF",
    ]
    if os.name == "nt":
        cfg_cmd += [
            "-DCMAKE_POLICY_DEFAULT_CMP0091=NEW",
            "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded",
        ]
    print(f"[wizza-hc] Configuring {out_name}{ext} ({geometry}, SM {arches})...", flush=True)
    subprocess.run(cfg_cmd, env=cenv, check=True)
    bld_cmd = [cmake, "--build", str(build_dir), "--target", "wizza_hc", "--parallel", str(os.cpu_count() or 8)]
    print(f"[wizza-hc] Building {out_name}{ext}...", flush=True)
    subprocess.run(bld_cmd, env=cenv, check=True)
    if not built_file.is_file():
        cands = list(build_dir.glob(f"{out_name}*{ext}"))
        if not cands:
            raise FileNotFoundError(f"Expected HyperCore library missing: {built_file}")
        built_file = cands[0]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built_file, dest_file)
    print(f"[wizza-hc] Built {dest_file} ({dest_file.stat().st_size / 1e6:.2f} MB)", flush=True)
    return dest_file


def build(arches: list[int], *, pipeline: bool = False, skip_hc: bool = False, hc_only: list[str] | None = None) -> Path:
    nvcc = find_nvcc()
    arches = supported_arches(nvcc, arches)
    env = msvc_env()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ext = ".dll" if os.name == "nt" else ".so"
    out_lib = OUT_DIR / (("qwen4-pipeline" if pipeline else "qwen4") + ext)

    if not skip_hc:
        geos = hc_only if hc_only else ["q4_lite", "flash_next"]
        for geo in geos:
            build_hypercore_dll(geo, arches, nvcc, env)
        if hc_only:
            return OUT_DIR / (("qwen4_hc_flashnext" if geos[0] == "flash_next" else "qwen4_hc_q4lite") + ext)

    src = HERE / "qwen4.cu"
    gc = gencode_flags(arches)

    with tempfile.TemporaryDirectory(prefix="wizza-q4-") as tmp:
        tmp_p = Path(tmp)
        env["TMP"] = str(tmp_p)
        env["TEMP"] = str(tmp_p)
        obj = tmp_p / ("qwen4.obj" if os.name == "nt" else "qwen4.o")
        vnni_src = HERE / "qwen4_cpu_vnni.cpp"
        vnni_obj = tmp_p / ("qwen4_cpu_vnni.obj" if os.name == "nt" else "qwen4_cpu_vnni.o")
        is_x64 = platform.machine().lower() in ("x86_64", "amd64")
        extra_objs: list[str] = []
        extra_defs: list[str] = []
        if is_x64 and vnni_src.is_file():
            if os.name == "nt":
                cmd_v = ["cl.exe", "/nologo", "/c", "/O2", "/MT", "/arch:AVX512", "/fp:precise",
                         "/DWIZZA_HAVE_VNNI_TU=1", str(vnni_src), f"/Fo{vnni_obj}"]
            else:
                cxx = shutil.which("g++") or shutil.which("clang++") or "c++"
                cmd_v = [cxx, "-std=c++17", "-O3", "-fPIC", "-ffp-contract=off",
                         "-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq", "-mavx512vnni",
                         "-mf16c", "-mfma", "-DWIZZA_HAVE_VNNI_TU=1", "-c", str(vnni_src), "-o", str(vnni_obj)]
            print(f"[wizza-qwen4] Compiling AVX-512 VNNI host TU ({vnni_src.name})...", flush=True)
            subprocess.run(cmd_v, env=env, check=True)
            extra_objs.append(str(vnni_obj))
            extra_defs.append("-DWIZZA_HAVE_VNNI_TU=1")
        if os.name == "nt":
            cc_flags = ["-O2", "/MT", "/arch:AVX2", "/bigobj"] if is_x64 else ["-O2", "/MT", "/bigobj"]
        else:
            cc_flags = ["-O3", "-fPIC", "-mavx2", "-mfma"] if is_x64 else ["-O3", "-fPIC"]
        df_src = ROOT / "native-v2" / "runtime" / "src" / "platform" / "direct_file.cpp"
        if df_src.is_file():
            df_obj = tmp_p / ("direct_file.obj" if os.name == "nt" else "direct_file.o")
            rt_inc = str(ROOT / "native-v2" / "runtime" / "include")
            if os.name == "nt":
                cmd_df = ["cl.exe", "/nologo", "/std:c++17", "/c", "/O2", "/MT", "/EHsc", "/I" + rt_inc, str(df_src), f"/Fo{df_obj}"]
            else:
                cxx = shutil.which("g++") or shutil.which("clang++") or "c++"
                cmd_df = [cxx, "-std=c++17", "-O3", "-fPIC", "-I" + rt_inc, "-c", str(df_src), "-o", str(df_obj)]
            subprocess.run(cmd_df, env=env, check=True)
            extra_objs.append(str(df_obj))
        cmd_c = [
            nvcc, "-std=c++17", "-O3", "--threads=4", *extra_defs, "-c", str(src), "-o", str(obj),
            *gc, "-Xcompiler", ",".join(cc_flags),
        ]
        print(f"[wizza-qwen4] Compiling Qwen4/FlashNext Native CUDA for SM {arches}...", flush=True)
        subprocess.run(cmd_c, env=env, check=True)

        cmd_l = [
            nvcc, "--shared", "--threads=1", str(obj), *extra_objs, "-o", str(out_lib),
            *gc, "-lcudart_static",
        ]
        if os.name == "nt":
            cmd_l += ["-Xcompiler", "/MT"]
        else:
            cmd_l += ["-ldl", "-lpthread", "-lrt"]
        subprocess.run(cmd_l, env=env, check=True)
        print(f"[wizza-qwen4] Built {out_lib} ({out_lib.stat().st_size / 1e6:.2f} MB)", flush=True)
    return out_lib


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arches", default="", help="Comma-separated SM arches (default: RTX 75/86/89/120)")
    p.add_argument("--pipeline", action="store_true", help="Build a side-by-side candidate without replacing the default library")
    p.add_argument("--skip-hc", action="store_true", help="Only rebuild qwen4.{dll,so} wrapper (skip HyperCore CMake DLLs)")
    p.add_argument("--hc-only", default="", help="Build only specified HyperCore geometry (q4_lite or flash_next)")
    args = p.parse_args()
    arches = [int(x) for x in args.arches.split(",") if x.strip()] if args.arches else []
    hc_only = [x.strip() for x in args.hc_only.split(",") if x.strip()] if args.hc_only else None
    build(arches, pipeline=args.pipeline, skip_hc=args.skip_hc, hc_only=hc_only)


if __name__ == "__main__":
    main()
