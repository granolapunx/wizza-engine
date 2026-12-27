"""On-device projection parity. Uses synthetic tensors and never loads a model."""
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import wizza_dense_rtx as rtx
from wizza_autotune import probe_hardware


def check(folder, gpu, dest, packed):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu.uuid,
               WIZZA_DENSE_PACK=str(int(bool(packed))), WIZZA_DENSE_V2=str(int(bool(packed))),
               WIZZA_DENSE_TYPE_MASK=rtx.mask(packed))
    env["PATH"] = os.pathsep.join([str(folder), str(folder.parent), env.get("PATH", "")])
    binary = "wizza-dense-pairs.exe" if os.name == "nt" else "wizza-dense-pairs"
    if os.name != "nt":
        env["LD_LIBRARY_PATH"] = os.pathsep.join([str(folder),env.get("LD_LIBRARY_PATH","")])
    proc = subprocess.run([str(folder/binary), str(dest)],
                          cwd=dest.parent, env=env, capture_output=True, text=True, errors="replace",
                          timeout=600, creationflags=rtx.NO_WINDOW)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-750:])
    types = set(rtx.TYPES) | rtx.PLAIN
    expected = set(product(types, types, (1,32)))
    cpu = set()
    for line in proc.stdout.splitlines():
        a,b,n,x,y = line.split()
        expected.remove((int(a),int(b),int(n)))
        for ty,field in ((int(a),x),(int(b),y)):
            _,backend,active = field.split(":")
            if backend == "cpu":
                cpu.add(ty)
            if backend not in ("cpu","cuda") or int(active) != int(ty in packed):
                raise ValueError("unexpected dispatch "+line)
    if expected or dest.stat().st_size != len(types)**2*2*33*256*4:
        raise ValueError("incomplete pair run")
    return hashlib.sha256(dest.read_bytes()).hexdigest(), sorted(cpu)


def main():
    folder = ROOT/"bin/muse-rtx-v2"
    devices = probe_hardware(ROOT).visible_gpus()
    if not devices:
        raise RuntimeError("No visible GPU")
    linux = sys.platform.startswith("linux")
    # The Linux source build targets the first visible device only.
    for gpu in (devices[:1] if linux else devices):
        if linux:
            folder = ROOT / "bin" / f"muse-auto-v2-sm{gpu.cc}"
        if (gpu.cc < 75 if linux else gpu.cc not in rtx.TARGETS) or not gpu.uuid:
            raise RuntimeError(f"Unsupported GPU #{gpu.index} SM{gpu.cc}")
        masks = [set(), set(rtx.TYPES)]
        if not linux:
            masks.append({2,12,17,21})
        with tempfile.TemporaryDirectory(prefix="wizza-pair-") as d:
            results = [check(folder,gpu,Path(d)/"output.bin",mask)
                       for mask in masks]
        if any(result != results[0] for result in results):
            raise ValueError(f"GPU #{gpu.index} inconsistent output or dispatch")
        print(json.dumps(dict(gpu=gpu.name, sm=gpu.cc, ordered_pairs=(len(rtx.TYPES)+len(rtx.PLAIN))**2,
                              columns=[1,32], layouts=["ordinary","packed","mixed"][:len(masks)],
                              cpu_type_ids=results[0][1], sha256=results[0][0])))


if __name__ == "__main__":
    main()
