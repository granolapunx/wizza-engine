"""Run test_cpu_pool.exe on representative cold experts from local Auto Pack models.

Supply one or more previously compiled test_cpu_pool executable paths to compare
builds. Generates no tokens. Each timing is the median of 12 warmed CPU calls
with GGUF weights and deterministic synthetic activations.
"""
from pathlib import Path
import argparse
import subprocess
import tempfile


def sample(root: Path, path: Path) -> None:
    qwen = "qwen4-35b-a3b-iq4-xs-atomic"
    flash = "flash-sc117-iq2_xs-*"
    with path.open("wb") as out:
        for m in (1, 4):
            for model, layer, n, h, f, gate, down, b1, b2 in (
                (qwen, 3, m, 2048, 512, 23, 12, 136, 144),
                (qwen, 0, m, 2048, 512, 13, 13, 176, 176),
                (flash, 0, 2*m, 2560, 640, 22, 42, 82, 72),
                (flash, 1, 2*m, 2560, 640, 16, 42, 66, 72),
            ):
                folder = next(root.glob(model))
                lines = (folder/"pack/native_experts.txt").read_text(encoding="utf8").splitlines()
                fields = lines[layer+1].split()
                if (len(fields) != 8 or tuple(map(int, fields[:3])) != (layer, gate, down)
                        or int(fields[4]) != h*f//256*(2*b1+b2)):
                    raise ValueError(f"Expected first-shard expert layout at {folder}, layer {layer}")
                shard = lines[0].split("absolute offsets in ",1)[1].split(",",1)[0]
                with (folder/Path(shard).name).open("rb") as source:
                    for offset, size in zip(fields[5:8], [b1,b1,b2]):
                        source.seek(int(offset))
                        expected = n*h*f//256*size
                        data = source.read(expected)
                        if len(data) != expected:
                            raise ValueError(f"Short read in {shard}")
                        out.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executables", type=Path, nargs="+")
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parents[2]/"models")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        weights = Path(tmp)/"samples.bin"
        sample(args.models, weights)
        ref = None
        for exe in args.executables:
            print(exe, flush=True)
            result = Path(tmp)/"output.bin"
            subprocess.run([str(exe.resolve()), str(result), str(weights)], check=True, timeout=60)
            current = result.read_bytes()
            if len(current) != 184320 or (ref is not None and current != ref):
                raise RuntimeError(f"Output mismatch in {exe}")
            ref = current
        print("Output comparison passed")
