"""Build an isolated, testable Wizza RTX bundle. Does not install or qualify a pipeline."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
# The bundled Windows interpreter runs in isolated mode.
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from qwen4.build import ALL_ARCHES, msvc_env, supported_arches, find_nvcc
PROFILES = {"q4_lite": "qwen4_hc_q4lite", "flash_next": "qwen4_hc_flashnext"}


def targets(value: str, nvcc: str) -> str:
    if value == "all":
        codes = list(ALL_ARCHES)
    elif value == "local":
        devices = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True)
        codes = sorted({int(x.strip().replace(".", "")) for x in devices.splitlines() if x.strip()})
    else:
        codes = sorted({int(x) for x in value.split(",")})
    if not codes or set(codes).difference(ALL_ARCHES):
        raise ValueError(f"Select RTX targets from {ALL_ARCHES}, got {codes}")
    if codes != supported_arches(nvcc, codes):
        raise ValueError(f"nvcc cannot compile the full target list {codes}")
    if len(codes) == 1:
        return str(codes[0])
    return ";".join([*(f"{x}-real" for x in codes), f"{codes[-1]}-virtual"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="Dedicated build directory outside the project")
    parser.add_argument("--arches", default="local", help="local, all, or 75,86,89,120")
    parser.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 6))
    parser.add_argument("--window", type=int, choices=(8,12,16), default=16,
                        help="Maximum rows per target verifier group. DFlash2 still drafts up to 7 tokens.")
    parser.add_argument("--no-tests", action="store_true", help="Only for cross-compilation")
    args = parser.parse_args()
    root = args.work.resolve()
    if root.is_relative_to(HERE.parent) or args.jobs < 1:
        parser.error("Use a separate build tree and a positive job count")
    env = msvc_env()
    nvcc = find_nvcc()
    arch = targets(args.arches, nvcc)
    # NVIDIA's split Linux toolkit can install the inspector separately.
    inspector = Path(nvcc).with_name("cuobjdump.exe" if os.name == "nt" else "cuobjdump")
    if not inspector.is_file():
        installed = shutil.which("cuobjdump")
        if not installed:
            parser.error("cuobjdump is required to verify CUDA images. Install it next to nvcc or on PATH.")
        inspector = Path(installed).resolve()
    env["CUDACXX"] = str(nvcc)
    out = root / "out"
    ext = ".dll" if os.name == "nt" else ".so"
    root.mkdir(parents=True, exist_ok=True)

    def run(*cmd):
        subprocess.run(cmd, check=True, cwd=root, env=env)

    def build(name, src, options, products):
        folder = root / name
        run("cmake", "-S", src, "-B", folder, "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
            f"-DCMAKE_CUDA_COMPILER={Path(nvcc).as_posix()}",
            "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", *options)
        run("cmake", "--build", folder, "--parallel", str(args.jobs), "--target", *products)
        with (root / f"{name}.deps").open("wb") as deps:
            subprocess.run(["ninja", "-C", folder, "-t", "deps"], check=True, env=env, stdout=deps)
        return folder

    print(f"Target SMs {arch}, stage {out}", flush=True)
    host = build("host", HERE, [f"-DWIZZA_OUT_ROOT={out.as_posix()}"],
                 ["all"] if args.no_tests else ["all", "rtx_tests"])
    if not args.no_tests:
        run("ctest", "--test-dir", host, "--output-on-failure")
    for geometry, stem in PROFILES.items():
        folder = build(geometry, HERE / "runtime",
                       [f"-DWIZZA_GEOMETRY={geometry}", f"-DWIZZA_WINDOW_MAX_T={args.window}", "-DWIZZA_BUILD_SHARED_CORE=ON"],
                       ["wizza_hc"] if args.no_tests else ["wizza_hc", "rtx_moe_test"])
        if not args.no_tests:
            run(folder / ("rtx_moe_test.exe" if os.name == "nt" else "rtx_moe_test"))
        name = stem + ext
        shutil.copy2(folder / name, out / "qwen4-native-v2" / name)
    # Also check cross-builds. A successful link does not guarantee that
    # CMake propagated the requested architectures into each CUDA target.
    bundles = {
        "wizza-runtime-v2": ("wizza_runtime",),
        "muse-native-v2": ("muse",),
        "nemo-native-v2": ("nemo",),
        "qwen4-native-v2": ("qwen4", "qwen4-pipeline", *PROFILES.values()),
    }
    products = [out / folder / (stem + ext) for folder, names in bundles.items() for stem in names]
    codes = list(dict.fromkeys(a.split("-")[0] for a in arch.split(";")))
    run(sys.executable, "-B", HERE / "runtime/tests/check_rtx_images.py", *products,
        "--tool", inspector, "--arches", ",".join(codes), "--out", root / "device-images.json")
    if not args.no_tests:
        run(sys.executable, "-B", HERE / "runtime/tests/check_rtx_bindings.py", out)
    print(f"Staged {out}. Existing installation and qualification markers unchanged.")


if __name__ == "__main__":
    main()

