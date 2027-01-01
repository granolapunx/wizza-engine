"""Pack pinned Qwen4 DFlash2 BF16 weights for HyperCore DF2P v1.

    python tools/wizza_qwen4_draft_pack.py model.safetensors output-directory

Input is RadixArk/Qwen4-35B-A3B-Dflash2 revision e2d573467f835d61d460885e34eb2b0fdd52f187.
The Wizza Q4 bundle supplies tensor order, shapes and the optional Q4 selector.
All matrix weights are read directly from the original checkpoint.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import tempfile

import numpy as np

if __package__:
    from .wizza_builtin import FILES, digest, matches
else:
    from wizza_builtin import FILES, digest, matches


SOURCE = (790326352, "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d")
REPO = "RadixArk/Qwen4-35B-A3B-Dflash2"
STOCK = Path(__file__).resolve().parents[1] / "models/_shared/qwen4-35b-a3b/dflash2"
VARIANTS = {"q8q4": ("q8_0", "q4_0"), "q8bf": ("q8_0", "bf16"), "bfbf": ("bf16", "bf16")}


def encode(raw, kind):
    if kind in ("bf16", "q4_0"):
        return raw
    x = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
    if kind == "f32":
        return x.tobytes()
    if kind != "q8_0":
        raise ValueError(kind)
    # Each 32-weight block has a half scale and 32 signed bytes. Quantize
    # with the float scale before writing its rounded half representation.
    blocks = x.reshape(-1, 32)
    scale = np.max(np.abs(blocks), axis=1) / np.float32(127)
    inv = np.divide(1, scale, out=np.zeros_like(scale), where=scale != 0)
    buf = np.empty((len(scale), 34), dtype="u1")
    buf[:, :2] = scale.astype("<f2").view("u1").reshape(-1, 2)
    buf[:, 2:] = np.rint(blocks * inv[:, None]).astype("i1").view("u1")
    return buf.tobytes()


def index(stock, original, variant):
    matrix, selector = VARIANTS[variant]
    n = struct.unpack("<Q", original.read(8))[0]
    tensors = json.loads(original.read(n))
    tensors.pop("__metadata__", None)
    magic, version, length = struct.unpack("<4sII", stock.read(12))
    if magic != b"DF2P" or version != 1:
        raise ValueError("Expected DF2P v1")
    lines = stock.read(length).decode("ascii").splitlines()
    # The stock pack has a legacy source label shared with Flash Next.
    out = [s for s in lines if s.startswith("cfg ") and not s.startswith("cfg source ")]
    out.extend((f"cfg source {REPO}", "cfg causal 1"))
    pos = 0
    copies = []
    for entry in lines:
        if not entry.startswith("t "):
            continue
        _, name, old, r, c, start, size = entry.split()
        rows, cols = int(r), int(c)
        t = tensors.pop(name)
        dims = t["shape"]
        shape = (dims[0], 1) if len(dims) == 1 else (math.prod(dims[:-1]), dims[-1])
        lo, hi = t["data_offsets"]
        if t["dtype"] != "BF16" or shape != (rows, cols) or hi-lo != 2 * rows * cols:
            raise ValueError(f"Unexpected checkpoint tensor {name}")
        kind = selector if name.endswith("_codebook") else ("f32" if old == "f32" else matrix)
        source, offset, count = original, 8+n+lo, hi-lo
        if kind == "q4_0":
            source, offset, count = stock, 12+length+int(start), int(size)
        total = rows * cols
        nbytes = {"q8_0": total//32*34, "q4_0": total//32*18, "bf16": total*2, "f32": total*4}[kind]
        pos = (pos + 255) & ~255
        out.append(f"t {name} {kind} {rows} {cols} {pos} {nbytes}")
        copies.append((source, offset, count, kind, pos, nbytes))
        pos += nbytes
    if tensors or len(copies) != 81:
        raise ValueError("Inconsistent Qwen4 tensor directory")
    header = ("\n".join(out) + "\nend\n").encode("ascii")
    header += b" " * (-(len(header)+12) % 4096)
    return struct.pack("<4sII", magic, version, len(header)) + header, copies


def build(source, folder, variants, stock_dir=STOCK):
    base = stock_dir / "dflash2-q4.pack"
    if not matches(source, SOURCE):
        raise ValueError(f"Expected the pinned {REPO} BF16 checkpoint")
    for path in (base, stock_dir / "config.json"):
        if not matches(path, FILES["dflash2/" + path.name]):
            raise ValueError(f"Missing or invalid stock Wizza Qwen4 file {path}")
    folder.mkdir(parents=True, exist_ok=True)
    outputs = {v: folder / (v+".pack") for v in variants}
    if any(path.exists() for path in outputs.values()):
        raise FileExistsError("Choose a fresh destination for each selected variant")
    with tempfile.TemporaryDirectory(dir=folder) as work:
        for variant, dest in outputs.items():
            tmp = Path(work) / dest.name
            with base.open("rb") as stock, source.open("rb") as original, tmp.open("xb") as out:
                header, records = index(stock, original, variant)
                out.write(header)
                for reader, start, left, kind, pos, size in records:
                    reader.seek(start)
                    out.seek(len(header)+pos)
                    while left:
                        count = min(2 << 20, left)
                        raw = reader.read(count)
                        if len(raw) != count:
                            raise ValueError("Truncated draft tensor")
                        out.write(encode(raw, kind))
                        left -= count
                    if out.tell() != len(header)+pos+size:
                        raise ValueError("Unexpected encoded tensor size")
            tmp.rename(dest)
            print(json.dumps(dict(path=str(dest), sha256=digest(dest), size=dest.stat().st_size,
                                  matrix=VARIANTS[variant][0], selector=VARIANTS[variant][1],
                                  source=SOURCE[1], tensors=len(records))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--stock-dir", type=Path, default=STOCK)
    parser.add_argument("--variant", action="append", choices=VARIANTS)
    args = parser.parse_args()
    build(args.source, args.folder, args.variant or VARIANTS, args.stock_dir)
