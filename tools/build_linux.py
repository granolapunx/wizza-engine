"""Four-model, host-local CUDA source build. No Windows executable is run."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import linux_drafts

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"


def gpu():
    # CUDA's visible device 0 may not be physical GPU 0. Map via PCI bus address.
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


def dense(index, sm):
    folder = BIN / f"muse-auto-v2-sm{sm}"
    script = ROOT / 'native-muse/build_dense.py'
    if not folder.exists():
        with tempfile.TemporaryDirectory(dir=ROOT / "cache") as tmp:
            cmd = [sys.executable, "-B", str(script), str(Path(tmp) / "muse"),
                   "--install", "--device", index, "--jobs", os.environ["JOBS"]]
            archive = ROOT / "cache/dense-source.tar.gz"
            if archive.exists():
                cmd.extend(["--archive", str(archive)])
            subprocess.run(cmd, check=True)
    meta = json.loads((folder / "manifest.json").read_bytes())
    if (meta.get("system") != "linux" or meta.get("cc") != sm
            or meta.get("layout") != "dense-stripes-v2" or not meta.get("tested")
            or meta["qualification"]["graph_cases"] != 220 or "llama-server" not in meta["sha256"]):
        raise RuntimeError(f"Unqualified Muse worker: {folder}")
    for filename, digest in meta["sha256"].items():
        if Path(filename).name != filename:
            raise ValueError("Invalid Muse worker path")
        linux_drafts.verify(folder / filename, digest)
    for patch in ("muse-sm89.patch", "muse-fast.patch", "universal-dense.patch"):
        linux_drafts.verify(script.parent / patch, meta["patches"][patch])
    # Keep the generic (unpacked) GGUF path usable for plain tensors and spill.
    link = BIN / "wizza-gguf"
    if not os.path.lexists(link):
        link.symlink_to(folder.name + "/llama-server")
    env = dict(os.environ, LD_LIBRARY_PATH=str(folder) + os.pathsep + os.getenv("LD_LIBRARY_PATH", ""))
    subprocess.run([str(folder / "llama-server"), "--version"], env=env, check=True)
    return folder


def verify_cuda():
    """Exercise the compiled kernels. These probes need no target weights."""
    for geometry in ("q4_lite", "flash_next"):
        folder = ROOT / "native-v2" / ("build-spark-" + geometry)
        subprocess.run(["cmake", "--build", str(folder), "--target", "check_mixed_cuda",
                        "check_expert_cuda", "check_remote_routing", "-j", os.environ["JOBS"]], check=True)
        for args in (["check_mixed_cuda", "--all-pairs"], ["check_mixed_cuda"], ["check_expert_cuda"], ["check_remote_routing"]):
            subprocess.run([str(folder / args[0]), *args[1:]], check=True)
    for args in (["native-v2/nemo/build.py", "--test"], ["native-v2/nemo/test_pairs.py"],
                 ["native-v2/nemo/test_sparse.py"], ["native-v2/nemo/test_target.py"],
                 ["tools/check_muse_pairs.py"]):
        subprocess.run([sys.executable, "-B", *args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Run the four on-device CUDA quantization tests after building")
    args = parser.parse_args()
    os.chdir(ROOT)
    index, sm = gpu()
    os.environ["CUDA_ARCHS"] = str(sm)
    print(f"Building for physical GPU {index}, sm_{sm}", flush=True)
    source = os.getenv("WIZZA_DRAFT_DIR")
    linux_drafts.install(BIN, Path(source) if source else None)
    subprocess.run(["bash", "native-v2/build-dgx-spark.sh", "all"], check=True)
    subprocess.run([sys.executable, "-B", "native-v2/nemo/build.py"], check=True)
    dense(index, sm)
    for name in ("wizza-engine", "wizza-flashnext"):
        features = subprocess.check_output([str(BIN / name), "--wizza-pack-features"], text=True)
        if "split-gu-v2" not in features:
            raise RuntimeError(f"Missing mixed quant support: {name}")
        direct = BIN / (name + "-direct")
        caps = subprocess.check_output([str(direct), "--wizza-pack-features"], text=True).split()
        if "direct-gu-v1" not in caps or "split-gu-v2" in caps:
            raise RuntimeError(f"Invalid Direct worker: {direct}")
    if args.verify:
        verify_cuda()
    print("Linux ready: Qwen4, Flash Next, Muse Glimmer and NemoChonk.")
    print("Run: bash start-wizza-linux.sh models/<target-folder> --mode focus")


if __name__ == "__main__":
    main()
