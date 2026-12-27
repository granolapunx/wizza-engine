"""Install the four pinned, platform-neutral DFlash2 packs for Linux."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
# These are data assets shared with the last complete release. Never execute
# anything from these volumes. Verify the volumes and the five selected files.
BASE = 'https://github.com/siriwiz/wizza-engine/releases/download/v2.5.16/'
VOLUMES = {
    'wizza-engine-v2.5.16-windows-x64.7z.001': '43fe002922de3c4f8d8614456dc9d39519b8ba8e4f729025c7eed99cb6531b21',
    'wizza-engine-v2.5.16-windows-x64.7z.002': '1efabbd63aa0b1fd1f4737d896bbd1c1ffaf4a097ff4ab727c0c3747cebe56bb',
}
ASSETS = {
    'qwen4-dflash2-v1.zip': '73dd8232bad10d0a46c1307f4bdea5d63e8a0b86c33a5dd640112394a273c7d0',
    'flashnext-dflash2-v1.zip': 'e0f1554a66dd09408fecf94dd381378890ba1cd5689c1821b1d7f3508897780d',
    'muse-dflash2-v1.gguf': '87ec7c53512ceb65f9740f3563ce37ac5f9b3b55edbc17a2c7608e5cb2e11973',
    'nemochonk-dflash2-compact-v1.gguf': 'f0b29ddf1eb433643e10ca03d499e220ac876f943c97b245b2bb452339ab2cb1',
    'nemochonk-dflash2-compact-v1.gguf.index.json': 'c7f2ba80a2e70eaef1ac972f7cce926605f1bb8c6e91c555bfff843466b0dc1c',
}


def verify(path, expected):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch: {path}. Move the incompatible file aside before retrying.")


def install(dest, source=None, check=False):
    dest.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, digest in ASSETS.items():
        if (dest / name).exists() or check:
            verify(dest / name, digest)
        else:
            missing.append(name)
    if not missing:
        return
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        work = Path(temp)
        packed = []
        for name in missing:
            if source and (source / name).is_file():
                shutil.copyfile(source / name, work / name)
            else:
                packed.append(name)
        if packed:
            exe = shutil.which("7zz") or shutil.which("7z")
            if not exe:
                raise RuntimeError("Install 7zip (7zz or 7z), or set WIZZA_DRAFT_DIR to an extracted bin folder.")
            volumes = []
            for name, digest in VOLUMES.items():
                if source:
                    path = source / name
                else:
                    path = work / name
                    print("Fetching pinned draft volume", name, flush=True)
                    subprocess.run(["curl", "-fsSL", "--retry", "3", "--proto", "=https",
                                    BASE + name, "-o", str(path)], check=True)
                verify(path, digest)
                volumes.append(path.resolve())
            subprocess.run([exe, "e", "-y", "-bd", str(volumes[0]),
                            *("bin/" + name for name in packed)], cwd=work, check=True)
        for name in missing:
            verify(work / name, ASSETS[name])
        # Exclusive installation. An existing local draft must never be replaced.
        for name in missing:
            os.link(work / name, dest / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source", type=Path, default=os.environ.get("WIZZA_DRAFT_DIR"))
    args = parser.parse_args()
    install(ROOT / "bin", args.source, args.check)
    print("Verified Qwen4, Flash Next, Muse and NemoChonk DFlash2 assets.")
