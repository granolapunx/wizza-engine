"""Stage Wizza CUDA on Linux x86-64, then install the validated bundle in bin/."""
import shutil
import tempfile
import platform
import argparse
import ctypes
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"


def gpu():
    driver = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    bus = ctypes.create_string_buffer(32)
    if (driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), 0)
            or driver.cuDeviceGetPCIBusId(bus, len(bus), device)):
        raise RuntimeError("No visible CUDA device")
    def address(pci):
        return tuple(int(x, 16) for x in pci.strip().replace(".", ":").split(":"))
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,pci.bus_id,compute_cap",
                                    "--format=csv,noheader"], text=True)
    for row in rows.splitlines():
        index, pci, cap = row.split(",")
        if address(pci) == address(bus.value.decode()):
            sm = int(cap.strip().replace(".", ""))
            if sm < 75 or f"sm_{sm}" not in subprocess.check_output(
                    ["nvcc", "--list-gpu-code"], text=True).split():
                raise RuntimeError(f"Need SM75+ and NVCC support for sm_{sm}")
            return index.strip(), sm
    raise RuntimeError("Unable to map visible CUDA device to nvidia-smi")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--arches", help="Comma-separated SMs e.g. 86,89")
    group.add_argument("--universal", action="store_true", help="Require SM75/86/89/120 and forward PTX")
    parser.add_argument("--verify", action="store_true", help="Run GPU tests and host validation")
    parser.add_argument("--work", type=Path, help="Reuse an external CMake build directory")
    parser.add_argument("--window", type=int, choices=(8, 12, 16), default=16)
    parser.add_argument("--jobs", type=int, default=min(6,os.cpu_count() or 1))
    args = parser.parse_args()
    if not sys.platform.startswith("linux") or platform.machine().lower() not in ("amd64","x86_64"):
        parser.error("Linux x86-64 is required")
    # A machine producing a fat binary need not have a GPU attached.
    architectures = "all" if args.universal else (args.arches or str(gpu()[1]))
    with tempfile.TemporaryDirectory(prefix="wizza-rtx-") as tmp:
        work = args.work.resolve() if args.work else Path(tmp)
        cmd = [sys.executable, "-B", str(ROOT/"native-v2/build_rtx.py"),
               "--work", str(work), "--arches", architectures, "--jobs", str(args.jobs), "--window", str(args.window)]
        if not args.verify:
            cmd.append("--no-tests")
        subprocess.run(cmd, check=True)
        stage = work/"out"
        host = stage/"wizza-runtime-v2/wizza-runtime"
        products = [
            host, host.with_name("wizza_runtime.so"),
            stage/"muse-native-v2/muse.so", stage/"nemo-native-v2/nemo.so",
            *(stage/"qwen4-native-v2"/(stem+".so") for stem in
              ("qwen4","qwen4-pipeline","qwen4_hc_q4lite","qwen4_hc_flashnext")),
        ]
        for src in products:
            if not src.is_file() or not src.stat().st_size:
                raise RuntimeError(f"Missing staged binary {src}")
        if args.verify:
            for action in ("verify-all","probe"):
                subprocess.run([str(host),action],check=True,cwd=stage)
        for src in products:
            dest = BIN/src.relative_to(stage)
            dest.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
                fresh = Path(folder)/dest.name
                shutil.copy2(src,fresh)
                fresh.replace(dest)
    print(f"Installed Wizza RTX for {architectures} in {BIN}")


if __name__ == "__main__":
    main()
