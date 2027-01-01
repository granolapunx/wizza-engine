"""TensorFold post-block readout and GGUF tensor map for NemoChonk Nano."""
from pathlib import Path
import wizza_library as _library
import hashlib
import json
import math
import os
import subprocess
import struct
import tempfile

NATIVE = Path("bin/nemo-native-v2") / ("nemo.dll" if os.name == "nt" else "nemo.so")
TAPS = (0, 10, 19, 29, 39)
BUILTIN = _library.draft_file("nemochonk-dflash2-v1.gguf")
COMPACT = _library.draft_file("nemochonk-dflash2-compact-v1.gguf")
# GGML storage blocks supported for model weights in the bundled Nemo backend.
# Activation-only Q8_1 and Q8_K are not on-disk weight choices.
BLOCKS = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22),
    7: (32, 24), 8: (32, 34), 10: (256, 84), 11: (256, 110),
    12: (256, 144), 13: (256, 176), 14: (256, 210), 16: (256, 66),
    17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18),
    21: (256, 110), 22: (256, 82), 23: (256, 136), 29: (256, 56),
    30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17),
    40: (64, 36), 41: (128, 18), 42: (64, 18), 43: (1, 1), 143: (128, 28),
}
TOKEN_KEYS = ('model', 'pre', 'tokens', 'merges', 'bos_token_id', 'eos_token_id',
              'unknown_token_id', 'padding_token_id', 'token_type', 'scores')


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


CUDA_FOLDER = Path("bin/nemo-cuda-v2")
CUDA_EXE = CUDA_FOLDER / ("wizza-gguf.exe" if os.name == "nt" else "wizza-gguf")
HYPERCORE_EXE = Path("bin/nemo-hypercore-v2") / CUDA_EXE.name
CUDA_CHECK_EXE = "wizza-nc-check.exe" if os.name == "nt" else "wizza-nc-check"
# All NVIDIA RTX (20/30/40/50) + Datacenter / DGX (A100/H100/H200/B100/B200/DGX Spark GB10) + Orin.
CUDA_SM = (75, 80, 86, 87, 89, 90, 100, 101, 103, 120, 121)
CUDA_FILES = (
    ("ggml-base.dll", "ggml-cpu.dll", "ggml-cuda.dll", "ggml.dll", "llama-common.dll",
     "llama-server-impl.dll", "llama.dll", "mtmd.dll", "wizza-gguf.exe", "wizza-nc-check.exe")
    if os.name == "nt"
    else ("wizza-gguf", "wizza-nc-check")
)


def qualify(root, cc, env, *, hypercore=False):
    folder = (root / (HYPERCORE_EXE.parent if hypercore else CUDA_FOLDER)).resolve()
    try:
        data = json.loads((folder / "manifest.json").read_bytes())
        if hypercore and (data.get("hypercore"), data.get("native_pack"), data.get("expert_index")) != (2, 2, 1):
            raise ValueError("Nemo HyperCore v2 requires the matching CUDA worker and native pack ABI")
        ptx = data.get("ptx")
        sm_ok = (cc in data["targets"]) or (isinstance(ptx, int) and ptx <= cc)
        expected_hashes = data["sha256"]
        if os.name == "nt":
            check_names = list(CUDA_FILES)
        else:
            so_names = [n for n in expected_hashes if ".so" in n]
            if not any("ggml-cuda" in n for n in so_names) or not any("libllama" in n for n in so_names):
                raise ValueError("Missing Linux CUDA shared libraries in Nemo manifest")
            check_names = list(CUDA_FILES) + so_names
        if (cc not in CUDA_SM or data["layout"] != "wizza-nc-v2" or not sm_ok
                or data["commit"] != "414ec44fc9d2cb3577891a0d00d0991860e3f0bf"
                or any(sha256(folder / name) != expected_hashes[name] for name in check_names)):
            raise ValueError("Unsupported SM or mismatched Nemo CUDA runtime")
        child = {**os.environ, **env}
        if os.name == "nt":
            child["PATH"] = os.pathsep.join((str(folder), str(folder.parent), child.get("PATH", "")))
        else:
            prev_ld = child.get("LD_LIBRARY_PATH", "")
            child["LD_LIBRARY_PATH"] = os.pathsep.join(p for p in (str(folder), str(folder.parent), prev_ld) if p)
        proc = subprocess.run([str(folder / CUDA_CHECK_EXE)], cwd=folder, env=child,
                              capture_output=True, text=True, timeout=45,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        ok_prefix = f"WIZZA_NC_OK sm={cc} pairs=900 lookup="
        if proc.returncode or not any(line.startswith(ok_prefix) for line in proc.stdout.splitlines()):
            raise ValueError(f"Nemo CUDA device check failed on SM{cc}: {proc.stderr[:160]}")
        if data.get("expert_index") != 1:
            return 0
        return 2 if data.get("native_pack") == 2 else 1
    except (OSError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"Incomplete Nemo CUDA runtime or failed device check: {exc}") from exc


def scan(path, first=True):
    from wizza_autotune import _scan_shard_tensors
    info = {"index_metadata": True}
    kv, count, rows = _scan_shard_tensors(path, read_kv=first, directory=info)
    filesize = path.stat().st_size
    if not rows or len(rows) != count or info["data"] > min(filesize, 256 << 20):
        raise ValueError(f"Invalid Nemo directory in {path.name}")
    with path.open("rb") as f:
        header = f.read(info["data"])
    tensors = {}
    for name, kind, span in rows:
        entry, _, rel = info["records"][name]
        pos = entry + 8 + len(name.encode())
        nd, = struct.unpack_from("<I", header, pos)
        shape = list(struct.unpack_from("<" + "Q" * nd, header, pos + 4))
        block, size = BLOCKS.get(kind, (0, 0))
        if not block or not all(shape) or shape[0] % block:
            raise ValueError(f"Invalid GGML type or block width {kind} for {name}")
        length = math.prod(shape) // block * size
        if rel % info["alignment"] or length > span or info["data"] + rel + length > filesize:
            raise ValueError(f"Misaligned, truncated or overlapping Nemo tensor {name}")
        tensors[name] = dict(offset=info["data"] + rel, shape=shape, type=kind, bytes=length)
    if first:
        h = hashlib.sha256()
        for key in TOKEN_KEYS:
            field = info["metadata"].get("tokenizer.ggml." + key)
            if not field:
                raise ValueError(f"Missing tokenizer field {key}")
            kind, a, b = field
            if key == "tokens" and (kind != 9 or struct.unpack_from("<IQ", header, a) != (8, 262144)):
                raise ValueError("Expected Nemo 262144 token vocabulary")
            h.update(struct.pack("<IQ", kind, b-a))
            h.update(header[a:b])
        kv["tokenizer_sha256"] = h.hexdigest()
        if kv.get("general.architecture") == "dflash":
            if info["metadata"].get("tokenizer.ggml.mask_token_id", (None,))[0] != 4:
                raise ValueError("Missing draft mask")
            kv["mask"] = struct.unpack_from("<I", header, info["metadata"]["tokenizer.ggml.mask_token_id"][1])[0]
    return kv, tensors, header, info


# Binary v1, little endian. The worker checks every projection against its own
# handle before using a single offset. There is no model payload in this file.
_INDEX_ROW = struct.Struct("<IIIIQQ")


def _expert_row(layer, down, shard, tensor):
    block, size = BLOCKS[tensor["type"]]
    width, height, count = tensor["shape"][:3]
    stride = width // block * size * height
    if width % block or count != 512 or stride * count != tensor["bytes"]:
        raise ValueError("Invalid NemoChonk expert stride")
    return _INDEX_ROW.pack(layer, down, shard, tensor["type"], tensor["offset"], stride)


def ensure_target_index(target, cache, mode=None):
    """Generate the map from the GGUF itself, never trust stale offsets from cache."""
    target = Path(target).resolve()
    digest = hashlib.sha256()
    records = {}
    identity = target_id(target, directory=(digest, records))
    payload = b"WZNCIDX1" + digest.digest() + b"".join(records[key] for key in sorted(records))
    if len(records) != 56:
        raise ValueError("Wrong number of NemoChonk projections")
    path = Path(cache) / (hashlib.sha256(os.fsencode(os.path.normcase(str(target)))).hexdigest() + ".ncidx")
    try:
        with path.open("rb") as src:
            valid = src.read(len(payload) + 1) == payload
    except FileNotFoundError:
        valid = False
    status = "reused"
    if mode == "verify" and not valid:
        raise ValueError(f"Missing or stale NemoChonk index: {path}")
    if not valid or mode == "force":
        path.parent.mkdir(parents=True, exist_ok=True)
        f = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".nc-", delete=False)
        temp = Path(f.name)
        try:
            with f:
                f.write(payload)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
        status = "built"
    return path, identity, status


def cache_dir(root):
    return Path(os.getenv("WIZZA_NEMO_CACHE") or root / "cache/nemo").resolve()


def pack_folder(target, root):
    target = Path(target).resolve()
    key = hashlib.sha256(os.fsencode(os.path.normcase(str(target)))).hexdigest()
    shared = cache_dir(root) / key / "pack"
    if os.getenv("WIZZA_NEMO_CACHE") or target.parent.parent != (_library.library(root)).resolve():
        return shared
    candidate = target.parent / "pack"
    # Keep shared model libraries, other engines' packs and sibling quants separate.
    if candidate.is_symlink() or (candidate.exists() and not _owned(candidate, target)):
        return shared
    return candidate


def _owned(folder, target):
    try:
        meta = json.loads((folder / "wizza_pack_meta.json").read_bytes())
        return meta.get("layout") == "wizza-nc-pack-v2" and meta.get("source") == target.name
    except (OSError, ValueError, AttributeError):
        return False


def ensure_pack(target, folder, mode=None):
    """Map every native tensor. Only small float weights go in the aligned dense pool."""
    import contextlib
    target = Path(target).resolve()
    folder = Path(folder)
    if folder.exists() and not _owned(folder, target) and any(folder.iterdir()):
        raise OSError(f"Refusing to overwrite unrelated pack: {folder}")
    digest, experts, parts = hashlib.sha256(), {}, []
    identity = target_id(target, directory=(digest, experts), catalog=parts)
    idx = b"WZNCIDX1" + digest.digest() + b"".join(experts[k] for k in sorted(experts))
    expert_lines = ["# layer down shard type absolute_offset expert_stride"]
    expert_lines.extend(" ".join(map(str, _INDEX_ROW.unpack(experts[k]))) for k in sorted(experts))
    rows, dense, size = [], [], 0
    sources = []
    for shard, (part, tensors) in enumerate(parts):
        st = part.stat()
        sources.append(dict(name=part.name, size=st.st_size, mtime_ns=st.st_mtime_ns))
        for name, t in sorted(tensors.items()):
            if any(ch.isspace() for ch in name):
                raise ValueError("Unexpected whitespace in Nemo tensor name")
            pos = -1
            length = t["bytes"]
            if name.endswith((".ffn_up_exps.weight", ".ffn_down_exps.weight")):
                continue
            if t["type"] in (0, 1, 30) and length <= 16 << 20 and size + 63 + length <= 512 << 20:
                pos = (size + 63) & -64
                dense.append((part, t["offset"], length, pos))
                size = pos + length
            rows.append(f'{name} {shard} {t["type"]} {t["offset"]} {length} {pos}')
    if not dense:
        raise ValueError("No dense Nemo weights found")
    layout = f"WZNCPK2 {len(rows)} {size}\n" + "\n".join(rows) + "\n"
    files = {"index.txt": layout.encode(), "native_experts.txt": ("\n".join(expert_lines)+"\n").encode(),
             "experts.ncidx": idx}
    def stream():
        cursor = 0
        src = None
        with contextlib.ExitStack() as stack:
            for part, offset, length, pos in dense:
                if src is None or Path(src.name) != part:
                    if src is not None:
                        src.close()
                    src = stack.enter_context(part.open("rb"))
                src.seek(offset)
                data = src.read(length)
                if len(data) != length:
                    raise IOError("Short Nemo dense tensor")
                yield bytes(pos-cursor)
                yield data
                cursor = pos + length
    def metadata(h):
        meta = dict(layout="wizza-nc-pack-v2", arch="nemochonk", source=target.name, source_shards=sources,
                    n_layers=40, moe_layers=28, n_expert=512, n_tensors=len(rows)+56, n_converted=0,
                    dense_bytes=size, dense_tensors=len(dense), projection_views=len(rows)-len(dense),
                    directory_sha256=digest.hexdigest(), dense_sha256=h.hexdigest(),
                    index_sha256={k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
        return (json.dumps(meta, indent=2)+"\n").encode()
    def matches():
        try:
            if not all((folder/k).stat().st_size == len(v) and (folder/k).read_bytes()==v for k,v in files.items()):
                return False
            if (folder/"dense.bin").stat().st_size != size:
                return False
            h = hashlib.sha256()
            with (folder/"dense.bin").open("rb") as src:
                for data in stream():
                    if src.read(len(data)) != data:
                        return False
                    h.update(data)
            return (folder/"wizza_pack_meta.json").read_bytes()==metadata(h)
        except FileNotFoundError:
            return False
    if mode != "force" and matches():
        return folder/"experts.ncidx", identity, "reused"
    if mode == "verify":
        raise ValueError(f"Missing or stale NemoChonk pack: {folder}")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".nc-pack-") as temp:
        tmp = Path(temp)
        h = hashlib.sha256()
        with (tmp/"dense.bin").open("wb") as out:
            for data in stream():
                out.write(data)
                h.update(data)
        for (part, _), rec in zip(parts,sources):
            if part.stat().st_mtime_ns != rec["mtime_ns"]:
                raise IOError("Nemo source changed while packing")
        for k, v in files.items():
            (tmp/k).write_bytes(v)
        (tmp/"wizza_pack_meta.json").write_bytes(metadata(h))
        if not folder.exists():
            os.rename(tmp, folder)
        else:
            if not _owned(folder, target) and any(folder.iterdir()):
                raise OSError("Another pack owns this directory")
            for name in (*files, "dense.bin", "wizza_pack_meta.json"):
                os.replace(tmp/name, folder/name)
    return folder/"experts.ncidx", identity, "built"


def pack_cli(target, out=None, mode=None):
    root = Path(__file__).resolve().parents[1]
    path, _, status = ensure_pack(target, out or pack_folder(target, root), mode)
    print(f"NemoChonk Auto Pack {status}: {path.parent} (28 x 512 experts, original GGUF quant)")
    return 0



def draft_shapes():
    shapes = {"fc.weight": [15360, 3072], "selector_hidden.weight": [3072, 256],
              "selector_predecessor.weight": [256, 262144], "selector_successor.weight": [256, 262144],
              "enc.output_norm.weight": [3072], "output_norm.weight": [3072]}
    for i in range(5):
        for group in ("attn", "ffn"):
            prefix = f"blk.{i}.{group}_"
            shapes[prefix + "conv_base"] = [3072, 4, 2]
            shapes[prefix + "conv_proj.weight"] = [3072, 1536]
            shapes[prefix + "norm.weight"] = [3072]
        for name, shape in {"attn_k_norm": [128], "attn_q_norm": [128], "attn_q": [3072, 3072],
                            "attn_k": [3072, 1024], "attn_v": [3072, 1024], "attn_output": [3072, 3072],
                            "ffn_down": [12288, 3072], "ffn_up": [3072, 12288], "ffn_gate": [3072, 12288]}.items():
            shapes[f"blk.{i}.{name}.weight"] = shape
    return shapes


def target_id(target, *, directory=None, catalog=None):
    from wizza_autotune import _SHARD_RE
    match = _SHARD_RE.search(target.name)
    parts = [target]
    if match:
        n = int(match[2])
        if int(match[1]) != 1 or not 1 <= n <= 1024:
            raise ValueError("Select the first Nemo target shard")
        parts = [target.with_name(target.name[:match.start()] + f"-{i:05d}-of-{n:05d}.gguf") for i in range(1, n+1)]
    names = set()
    experts = set()
    for i, part in enumerate(parts):
        kv, tensors, header, _info = scan(part, first=i == 0)
        if catalog is not None:
            catalog.append((part, tensors))
        if directory is not None:
            digest, records = directory
            digest.update(struct.pack("<QQ", part.stat().st_size, len(header)))
            digest.update(header)
        if not i:
            base = kv
        if kv.get("split.count", 1) != len(parts) or kv.get("split.no", 0) != i or names.intersection(tensors):
            raise ValueError("Mismatched Nemo target shards")
        for name in ("token_embd.weight", "output.weight"):
            # GGUF exporters may pad a matrix to rank four with singleton axes.
            if name not in tensors:
                continue
            shape = tensors[name]["shape"]
            if shape[:2] != [3072, 262144] or any(d != 1 for d in shape[2:]):
                raise ValueError("Wrong Nemo embedding or output")
        for name, tensor in tensors.items():
            if name.endswith((".ffn_up_exps.weight", ".ffn_down_exps.weight")):
                shape = tensor["shape"]
                expected = [768, 4096, 512] if name.endswith(".ffn_up_exps.weight") else [4096, 768, 512]
                if shape != expected and shape != expected + [1]:
                    raise ValueError(f"Unexpected Nemo expert shape for {name}")
                if directory is not None:
                    layer = int(name.split(".")[1])
                    down = int(name.endswith(".ffn_down_exps.weight"))
                    if not 0 <= layer < 40 or name != f"blk.{layer}.ffn_{'down' if down else 'up'}_exps.weight":
                        raise ValueError(f"Invalid expert key {name}")
                    records[layer, down] = _expert_row(layer, down, i, tensor)
                experts.add(name)
        names.update(tensors)
    layers = {i for i in range(40) if f"blk.{i}.ffn_up_exps.weight" in experts}
    if len(experts) != 56 or len(layers) != 28 or any(f"blk.{i}.ffn_down_exps.weight" not in experts for i in layers):
        raise ValueError("Incomplete Nemo MoE layers")
    required = {"general.architecture": "nemochonk", "nemochonk.block_count": 40,
                "nemochonk.embedding_length": 3072, "nemochonk.expert_count": 512,
                "nemochonk.expert_used_count": 10}
    if (any(base.get(k) != v for k, v in required.items()) or base.get("nemochonk.context_length", 0) < 131072
            or base.get("split.tensors.count", len(names)) != len(names)
            or not {"token_embd.weight", "output.weight", *(f"blk.{i}.attn_norm.weight" for i in range(40))} <= names):
        raise ValueError("Expected complete NemoChonk Nano 95B-A7B target")
    return base["tokenizer_sha256"]


def draft_map(draft, identity):
    kv, tensors, header, info = scan(draft)
    required = {"general.architecture": "dflash", "dflash.block_count": 5, "mask": 999,
                "dflash.embedding_length": 3072, "dflash.block_size": 16,
                "dflash.selector_rank": 256, "dflash.selector_top_k": 32,
                "dflash.attention.head_count": 24, "dflash.attention.head_count_kv": 8,
                "dflash.attention.key_length": 128, "dflash.attention.value_length": 128,
                "dflash.attention.sliding_window": 4096,
                "dflash.attention.sliding_window_pattern": [True] * 4 + [False],
                "dflash.target_layers": [i+1 for i in TAPS], "tokenizer_sha256": identity}
    if (any(kv.get(k) != v for k, v in required.items()) or kv.get("dflash.context_length", 0) < 131072
            or {name: t['shape'] for name, t in tensors.items()} != draft_shapes()):
        raise ValueError("Incompatible TensorFold NemoChonk draft, tokenizer, tensors or layer map")
    index = dict(format="Wizza.NemoChonk.1", post_blocks=list(TAPS), tokenizer_sha256=identity,
                 tensors=tensors, size=draft.stat().st_size, file_type=kv.get('general.file_type'))
    return index, header, info


def index_path(path):
    return path.with_suffix(path.suffix + ".index.json")


def verify(path, identity, indexed=False):
    index = draft_map(path, identity)[0]
    sidecar = index_path(path)
    if indexed or sidecar.exists():
        index["sha256"] = sha256(path)
        if not sidecar.is_file() or json.loads(sidecar.read_bytes()) != index:
            raise ValueError(f"Invalid NemoChonk pack index or checksum for {path.name}")
    return index


def candidates(root, target):
    yield target.parent / "dflash2-tensorfold" / "dflash-NemoChonk-q4_0.gguf"
    yield root / COMPACT
    yield root / BUILTIN
    yield from sorted(target.parent.glob("dflash-*.gguf"))
    for folder in (target.parent / "dflash2-tensorfold", target.parent / "dflash2", target.parent / "draft",
                   root / "models/mistral5-nano-iq2-xxs/dflash2-tensorfold"):
        yield from sorted(folder.glob("*.gguf"))


def resolve(root, target, spec, free, choice=None, *, cuda=False, identity=None):
    identity = identity or target_id(target)
    if choice == "pack":
        paths = [root / COMPACT, root / BUILTIN]
    elif choice:
        paths = [root / choice]
    else:
        paths = candidates(root, target)
    errors = []
    spill = None
    for path in dict.fromkeys(paths):
        if not path.is_file():
            continue
        try:
            indexed = any(path.resolve() == (root / bundle).resolve() for bundle in (COMPACT, BUILTIN))
            idx = verify(path, identity, indexed)
        except (ValueError, OSError, KeyError, struct.error) as exc:
            errors.append(f"{path.name}: {exc}")
            continue
        # 128K Q8 KV + compute buffers, CUDA and desktop headroom.
        fixed = 2467 + round(spec.non_expert_gib * 1024) + round(idx["size"] / 1048576)
        # Size the cache from measured free space and the actual quantized expert bank.
        limit = math.ceil((spec.total_gib - spec.non_expert_gib) * 1024) if cuda else 2560
        budget = min(limit, (free - fixed) // 64 * 64)
        ffn = frozenset(t["type"] for k, t in idx["tensors"].items()
                        if k.endswith(("ffn_up.weight", "ffn_gate.weight", "ffn_down.weight")))
        label = {frozenset([22]): "Mixed IQ2_S", frozenset([2]): "Q4_0",
                 frozenset([8]): "Q8_0"}.get(ffn, f"GGUF type {idx['file_type']}")
        if idx["tensors"]["selector_predecessor.weight"]["type"] == 2:
            label += " / Q4_0 selector"
        if budget < 1024:
            errors.append(f"{path.name} needs {fixed + 1024} MiB free VRAM for GPU expert caching")
            if cuda and free >= 2467 + math.ceil(idx["size"] / 1048576) and spill is None:
                spill = path, label, 0, errors
            continue
        return path, label, budget, errors
    if spill:
        return spill
    raise ValueError("Nemo DFlash2: " + (" / ".join(errors) or f"missing draft {choice or 'GGUF'}"))
