"""Optional per-user prefix state. Enable only with a trusted private directory.

A checkpoint contains model state derived from prompts. The prefix itself is
never stored. This is an integrity check, not an authentication mechanism.
"""
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import zlib

import numpy as np

_LIMIT = 256 << 20  # disk admission only, never a prompt or generation limit
_PLANES = 10


def _prefix(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


def _pack(data, kv):
    # Exact signed 8-bit differences when an entire row fits. Store a
    # 16-bit anchor per row. Otherwise retain every bit of the FP16 payload.
    if kv and len(data) and not len(data) % 128:
        a = np.frombuffer(data, dtype="<u2").reshape(-1, 64)
        delta = a[:, 1:].astype(np.int32) - a[:, :1]
        if delta.min() >= -128 and delta.max() <= 127:
            return 1, a[:, 0].tobytes() + delta.astype(np.int8).tobytes()
    return 0, data


def _unpack(kind, payload, size):
    if kind == 0 and len(payload) == size:
        return payload
    if kind != 1 or not size or size % 128 or len(payload) != 65*(size//128):
        raise ValueError("Invalid snapshot plane")
    n = size//128
    a = np.empty((n,64), dtype="<u2")
    a[:,0] = np.frombuffer(payload, dtype="<u2", count=n)
    d = np.frombuffer(payload, dtype=np.int8, offset=2*n).reshape(n,63)
    a[:,1:] = a[:,:1].astype(np.int32) + d
    return a.tobytes()


class PrefixFile:
    def __init__(self, d, directory, draft_vocab):
        root = Path(directory).expanduser()
        if not root.is_absolute():
            raise ValueError("Prefix directory must be absolute")
        root.mkdir(parents=True, mode=0o700, exist_ok=True)
        files = {d.target_path, Path(d.lib._name).resolve(), Path(__file__).resolve()}
        files.update(d.target_path.parent.glob("*.gguf"))
        if d.pack_active:
            files.update(x for x in d.pack_dir.iterdir() if x.is_file())
        for p in (d.draft_pack, draft_vocab):
            if p:
                files.add(Path(p).resolve())
        sig = []
        for p in sorted(files):
            stat = p.stat()
            sig.append((str(p),stat.st_size,stat.st_mtime_ns,stat.st_ino))
        self.identity = hashlib.sha256(json.dumps([sig,d.family,d.max_context,d.has_draft,d.kv_mode,
                                         os.getenv("WIZZA_DF2_TAP"),os.getenv("WIZZA_DF2_CAUSAL"),os.getenv("WIZZA_CPU_ISA")]).encode()).digest()
        self.path = root / (self.identity.hex() + ".wzp")
        lib = d.lib
        lib.q4_snapshot_views_v2.argtypes = [c.c_void_p,c.c_int,c.c_int,c.c_int,c.POINTER(c.c_int),
                                         c.POINTER(c.c_void_p),c.POINTER(c.c_uint64)]
        lib.q4_snapshot_views_v2.restype = c.c_int
        lib.q4_snapshot_seal.argtypes = [c.c_void_p,c.c_int,c.c_int]
        lib.q4_snapshot_seal.restype = c.c_int

    def save(self,d,slot):
        ids = d._snap_tokens[slot]
        if not ids or len(ids)>=d.max_context:
            return
        base, sizes, hist = (c.c_void_p*_PLANES)(), (c.c_uint64*_PLANES)(), (c.c_int*2)()
        pos = d.lib.q4_snapshot_views_v2(d.handle,slot,0,0,hist,base,sizes)
        if pos != len(ids) or sum(sizes)>_LIMIT:
            return
        header = struct.pack("<4sIii32s", b"WZP2",pos,*hist,bytes.fromhex(_prefix(ids)))
        name = None
        digest = hashlib.sha256(self.identity)
        try:
            with tempfile.NamedTemporaryFile(dir=self.path.parent,delete=False) as f:
                name = f.name
                f.write(header)
                digest.update(header)
                for i, (ptr, size) in enumerate(zip(base,sizes)):
                    raw = c.string_at(ptr,size) if size else b""
                    digest.update(raw)
                    kind, body = _pack(raw,i in (3,4,7,8))
                    packed = zlib.compress(body,1)
                    f.write(struct.pack("<BII",kind,size,len(packed)))
                    f.write(packed)
                f.write(digest.digest())
            os.replace(name,self.path)
            name = None
        finally:
            if name:
                Path(name).unlink(missing_ok=True)

    def restore(self,d,ids,slot):
        # Only called on a vacant slot. Unsupported or damaged files miss.
        with self.path.open("rb") as f:
            header = f.read(48)
            magic,pos,h0,h1,key = struct.unpack("<4sIii32s",header)
            if (magic != b"WZP2" or not 0<pos<len(ids) or pos>=d.max_context
                    or key.hex()!=_prefix(ids[:pos])):
                return False
            base, sizes = (c.c_void_p*_PLANES)(),(c.c_uint64*_PLANES)()
            hist=(c.c_int*2)(h0,h1)
            if d.lib.q4_snapshot_views_v2(d.handle,slot,1,pos,hist,base,sizes)!=pos or sum(sizes)>_LIMIT:
                return False
            digest=hashlib.sha256(self.identity)
            digest.update(header)
            for ptr, size in zip(base,sizes):
                kind,n,k=struct.unpack("<BII",f.read(9))
                if n!=size or k>n+n//100+1024:
                    return False
                dec=zlib.decompressobj()
                body=dec.decompress(f.read(k),size+1)
                if not dec.eof or dec.unused_data or dec.unconsumed_tail:
                    return False
                raw=_unpack(kind,body,size)
                digest.update(raw)
                if size:
                    c.memmove(ptr,raw,size)
            if digest.digest()!=f.read(33) or d.lib.q4_snapshot_seal(d.handle,slot,pos):
                return False
            d._snap_tokens[slot]=list(ids[:pos])
            return True


CACHE_ERRORS = (OSError, ValueError, MemoryError, OverflowError, struct.error, zlib.error)
