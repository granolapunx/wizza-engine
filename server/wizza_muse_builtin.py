"""Muse Glimmer 1.5 30B offline draft. Only GGML FFN projections change type."""
import concurrent.futures
import ctypes
import functools
import hashlib
import os
from pathlib import Path
import wizza_library as _library
import struct
import subprocess
import sys
import tempfile

BUNDLE = _library.draft_file("muse-dflash2-v1.gguf")
SIZE = 1090794496
DIGEST = "87ec7c53512ceb65f9740f3563ce37ac5f9b3b55edbc17a2c7608e5cb2e11973"
SOURCE = "ade49be1cfe1eb9c697431ebd0c86533529207ce19bebc8b98d1ecabe755611a"


@functools.lru_cache(maxsize=8)
def _sha(path, size, mtime, ctime, inode):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(path):
    s = path.stat()
    return _sha(path, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino)


def verified(path):
    return path.is_file() and path.stat().st_size == SIZE and digest(path) == DIGEST


def resolve(root, source, notify):
    """Release builds ship raw GGUF. Source checkouts may rebuild once from the known Q4."""
    path = root / BUNDLE
    if path.exists():
        if verified(path):
            return path
        notify("Muse · built-in draft failed verification, ignoring it")
        return
    if not source or not source.is_file() or source.stat().st_size != 1573620736 or digest(source) != SOURCE:
        return
    notify("Muse · preparing built-in Mixed IQ2_S from local Q4_0 (once)")
    # Keep GGML symbols and any native failure outside the gateway.
    subprocess.run([sys.executable, str(Path(__file__).resolve()), str(source.resolve())],
                   cwd=root, check=True, timeout=600, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if verified(path):
        return path


def build(root, source):
    import wizza_autotune as tune
    path = root / BUNDLE
    if verified(path):
        return
    if path.exists() or digest(source) != SOURCE:
        raise ValueError("expected original Muse 1.5 Q4_0 and an empty output path")
    candidates = [root / "bin" / folder / name for folder in ("muse-rtx-v2", "muse-auto-v2-sm89")
                  for name in (["ggml-base.dll"] if os.name == "nt" else ["libggml-base.so", "libggml-base.so.0"])]
    lib = ctypes.CDLL(str(next(p for p in candidates if p.is_file())))
    void, integer, count = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    def bind(name, ret, *args):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, ret
        return fn
    unpack = bind("dequantize_row_q4_0", None, void, void, count)
    pack = bind("ggml_quantize_chunk", ctypes.c_size_t, integer, void, void, count, count, count, void)
    bind("ggml_quantize_init", None, integer)(22)

    def convert(chunk):
        raw, width = chunk
        n = len(raw) // 144 * 256
        buf = ctypes.create_string_buffer(n * 4)
        out = ctypes.create_string_buffer(n // 256 * 82)
        unpack(raw, buf, n)
        if pack(22, buf, out, 0, n // width, width, None) != len(out):
            raise ValueError("invalid IQ2_S row")
        return out.raw

    directory = {}
    _, _, rows = tune._scan_shard_tensors(source, read_kv=True, directory=directory)
    start, align = directory["data"], directory["alignment"]
    with source.open("rb") as f:
        header = bytearray(f.read(start))
    key = struct.pack("<Q", 17) + b"general.file_type" + struct.pack("<II", 4, 2)
    struct.pack_into("<I", header, header.index(key) + len(key) - 4, 28)
    jobs, pos = [], start
    for name, kind, size in rows:
        entry, off, rel = directory["records"][name]
        change = name.endswith(("ffn_down.weight", "ffn_gate.weight", "ffn_up.weight"))
        width = struct.unpack_from("<Q", header, entry + 12 + len(name.encode()))[0]
        if change and (kind != 2 or width % 256 or size % (width // 256 * 144)):
            raise ValueError("incompatible Muse FFN")
        pos = (pos + align - 1) // align * align
        struct.pack_into("<IQ", header, off - 4, 22 if change else kind, pos - start)
        jobs.append((start + rel, size, pos, width if change else 0))
        pos += size // 144 * 82 if change else size
    if pos != SIZE:
        raise ValueError("unexpected mixed layout")
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        tmp = Path(work) / "draft.part"
        with source.open("rb") as f, tmp.open("xb") as out, concurrent.futures.ThreadPoolExecutor(8) as pool:
            out.write(header)
            for offset, size, dest, width in jobs:
                f.seek(offset)
                out.seek(dest)
                if width:
                    step = max(1, 262144 // width) * (width // 256 * 144)
                    for block in pool.map(convert, ((f.read(min(step, size-i)), width) for i in range(0, size, step))):
                        out.write(block)
                else:
                    for i in range(0, size, 4 << 20):
                        out.write(f.read(min(4 << 20, size-i)))
        if not verified(tmp):
            raise ValueError("mixed draft failed SHA-256, keeping original")
        try:
            os.link(tmp, path)
        except FileExistsError:
            if not verified(path):
                raise


if __name__ == "__main__":
    build(Path.cwd().resolve(), Path(sys.argv[1]))

