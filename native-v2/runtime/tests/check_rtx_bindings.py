"""Exercise the actual plugin contracts. No server, weights or GPU context required."""
import argparse
import ctypes as ct
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

EXT = ".dll" if os.name == "nt" else ".so"


def require(value, message):
    if not value:
        raise RuntimeError(message)


def validate_plugins(root):
    runtime = ct.CDLL(str(root / "wizza-runtime-v2" / ("wizza_runtime" + EXT)))
    require(runtime.wizza_runtime_abi() == 1, "Runtime ABI mismatch")
    require(runtime.wizza_runtime_uses_llamacpp() == 0, "Unexpected runtime")
    validate = runtime.wz_validate_plugin
    validate.argtypes = (ct.c_uint32, ct.c_void_p)
    validate.restype = ct.c_char_p
    for family, name in enumerate(("nemo", "muse", "qwen4", "qwen4"), start=1):
        plugin = root / (name + "-native-v2") / (name + EXT)
        module = ct.CDLL(str(plugin))
        error = validate(family, module._handle)
        require(not error, f"Family {family} failed validation: {error!r}")
    require(validate(1, module._handle), "Nemo accepted a Qwen plugin")
    print("PASS runtime ABI, four plugin contracts and foreign plugin rejection", flush=True)


def validate_geometry(root, parent):
    # A fresh directory avoids modifying the installation or loading a module
    # retained by another test. Only the parent cleans up, after process exit.
    tmp = Path(tempfile.mkdtemp(dir=parent))
    qdir = root / "qwen4-native-v2"
    plugin = qdir / ("qwen4" + EXT)
    lite = qdir / ("qwen4_hc_q4lite" + EXT)
    flash = qdir / ("qwen4_hc_flashnext" + EXT)
    test = tmp / ("wrapper" + EXT)
    shutil.copyfile(plugin, test)
    wrapper = ct.CDLL(str(test))
    check = wrapper.q4_hc_available
    check.argtypes = (ct.c_int,)
    check.restype = ct.c_int
    require(not check(41) and not check(40) and not check(48), "Missing geometry accepted")
    for layers, wrong, sibling in ((40, flash, lite), (48, lite, flash)):
        dest = tmp / sibling.name
        shutil.copyfile(wrong, dest)
        require(not check(layers), f"Swapped geometry accepted for {layers}")
        # Never truncate an inode that the dynamic loader may still have mapped.
        replacement = tmp / (sibling.name + ".new")
        shutil.copyfile(sibling, replacement)
        os.replace(replacement, dest)
        require(check(layers) == 1, f"Valid geometry refused for {layers}")
    print("PASS missing, swapped, replacement and retry for 40/48 layers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bin", type=Path)
    parser.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        validate_geometry(args.bin.resolve(), args.child)
    else:
        validate_plugins(args.bin.resolve())
        with tempfile.TemporaryDirectory(prefix="wizza-ทดสอบ-") as directory:
            subprocess.run([sys.executable, "-B", __file__, str(args.bin.resolve()),
                            "--child", directory], check=True)

