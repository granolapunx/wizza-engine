"""Local, per-pack cache of committed routing frequencies. No prompt text or token IDs."""
import ctypes as c
import hashlib
import os
from pathlib import Path
import struct
import tempfile


def cache_name(root, model, pack):
    key = hashlib.sha256()
    for p in (model, pack / 'index.txt', pack / 'dense.bin'):
        s = p.stat()
        key.update(os.fsencode(str(p.resolve())))
        key.update(struct.pack('<QQ', s.st_size, s.st_mtime_ns))
    return Path(root) / (key.hexdigest() + '.strp')


def load(path, layers=None, experts=None):
    with path.open('rb') as src:
        magic, version, n, e, total, samples = struct.unpack('<6I', src.read(24))
        if (magic != 1347572819 or version != 1 or not samples or
                (n, e) not in ((40, 256), (48, 512)) or total != n * e or
                layers is not None and (n, e) != (layers, experts)):
            raise ValueError('invalid profile')
        buf = src.read(8 * total + 1)
        if len(buf) != 8 * total:
            raise ValueError('profile length')
        rank = list(struct.iter_unpack('<HH', buf[:total * 4]))
        values = struct.unpack_from(f'<{total}I', buf, total * 4)
        if (len(set(rank)) != total or any(i >= n or j >= e for i,j in rank)
                or min(sum(values), 0xffffffff) != samples):
            raise ValueError('corrupt profile')
        return values


def save(path, layers, experts, counters):
    n = layers * experts
    if len(counters) != n or (layers, experts) not in ((40,256),(48,512)):
        raise ValueError('invalid geometry')
    if sum(counters) < n:
        return False
    try:
        old = load(path, layers, experts)
    except (OSError, ValueError, struct.error):
        old = [0] * n
    # Bound historical influence to one session even after long conversations.
    scale = min(0.875, sum(counters) / max(1, sum(old)))
    freq = [min(0xffffffff, x + int(y * scale)) for x,y in zip(counters, old)]
    order = sorted(range(n), key=freq.__getitem__, reverse=True)
    head = struct.pack('<6I', 1347572819, 1, layers, experts, n, min(0xffffffff, sum(freq)))
    pairs = b''.join(struct.pack('<HH', *divmod(i, experts)) for i in order)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        tmp.write(head + pairs + struct.pack(f'<{n}I', *freq))
    try:
        if tuple(freq) != load(temp, layers, experts):
            raise ValueError('readback failed')
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return True


def record(engine):
    fn = engine.lib.q4_profile_read
    fn.argtypes = [c.c_void_p, c.POINTER(c.c_uint32), c.c_int, c.POINTER(c.c_uint64)]
    fn.restype = c.c_int
    size = engine.n_layers * engine.n_experts
    counts = (c.c_uint32 * size)()
    if fn(engine.handle, counts, size, None) == size:
        return save(engine._route_path, engine.n_layers, engine.n_experts, counts)
    return False
