"""Offline validation for pinned Qwen4 draft packs. No GPU or model execution."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

from wizza_qwen4_draft_pack import REPO, STOCK, VARIANTS, FILES, matches, SOURCE

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
from wizza_native_draft import read_index


def require(condition, error):
    if not condition:
        raise ValueError(error)


def verify(path: Path, ref: Path, variant: str):
    # Fail on any unexpected structure or type, regardless of filename.
    cfg, stock = read_index(ref)
    actual, layers = read_index(path)
    expected = dict(cfg, source=REPO, causal="1")
    require(expected == actual and set(stock) == set(layers), "architecture or tensors differ")
    matrix, selector = VARIANTS[variant]
    count = dict(matrices=0, selectors=0, auxiliary=0)
    for key, (original, r, c) in stock.items():
        if key.endswith("_codebook"):
            kind = selector
            count["selectors"] += 1
        elif original == "f32":
            kind = original
            count["auxiliary"] += 1
        else:
            kind = matrix
            count["matrices"] += 1
        require(layers[key] == (kind, r, c), f"wrong type or shape for {key}")
    require(count == dict(matrices=47, selectors=2, auxiliary=32), "unexpected model")
    return count


def verify_bytes(path: Path, source: Path, ref: Path):
    """Compare every tensor with the checkpoint or the exact stock Q4 codebook."""
    import numpy as np

    def directory(f):
        length = struct.unpack("<4sII", f.read(12))[2]
        records = {}
        for row in f.read(length).decode("ascii").splitlines():
            if row.startswith("t "):
                _, name, dtype, _, _, offset, size = row.split()
                records[name] = (dtype, 12 + length + int(offset), int(size))
        return records

    with source.open("rb") as raw, path.open("rb") as pack, ref.open("rb") as base:
        header_size = int.from_bytes(raw.read(8), "little")
        tensors = json.loads(raw.read(header_size))
        stock = directory(base)
        for key, (kind, pos, size) in directory(pack).items():
            lo, hi = tensors[key]["data_offsets"]
            raw.seek(8 + header_size + lo)
            pack.seek(pos)
            if kind == "q4_0":
                _, start, length = stock[key]
                base.seek(start)
                require(length == size and pack.read(size) == base.read(length), key)
                continue
            consumed = 0
            for offset in range(lo, hi, 1024 * 1024):
                chunk = raw.read(min(hi - offset, 1024 * 1024))
                if kind == "bf16":
                    expected = chunk
                else:
                    fp = np.frombuffer(chunk, "<u2").astype("<u4")
                    fp = (fp << 16).view("<f4")
                    if kind == "f32":
                        expected = fp.tobytes()
                    else:
                        require(kind == "q8_0", "unsupported dtype")
                        x = fp.reshape(-1, 32)
                        scale = abs(x).max(axis=1) / np.float32(127)
                        reciprocal = np.zeros_like(scale)
                        nz = scale > 0
                        reciprocal[nz] = 1.0 / scale[nz]
                        quants = (x * reciprocal[:, None]).round().astype("i1")
                        encoded = np.concatenate((scale.astype("<f2").view("i1").reshape(-1, 2), quants), axis=1)
                        expected = encoded.tobytes()
                require(pack.read(len(expected)) == expected, f"mismatched payload in {key}")
                consumed += len(expected)
            require(consumed == size, f"bad length in {key}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--source", type=Path, help="Verify payloads against original BF16 weights")
    parser.add_argument("--stock-dir", type=Path, default=STOCK)
    args = parser.parse_args()
    ref = args.stock_dir / "dflash2-q4.pack"
    require(matches(ref, FILES["dflash2/" + ref.name]), "unexpected template")
    if args.source is not None:
        require(matches(args.source, SOURCE), "unexpected source")
    for variant in VARIANTS:
        path = args.folder / (variant + ".pack")
        count = verify(path, ref, variant)
        if args.source is not None:
            verify_bytes(path, args.source, ref)
        with path.open("rb") as fh:
            h = hashlib.sha256()
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        print(json.dumps(dict(variant=variant, **count, sha256=h.hexdigest(),
                              payload_verified=args.source is not None)))
