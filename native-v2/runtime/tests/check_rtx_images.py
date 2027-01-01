"""Verify NVIDIA device images in staged binaries without loading CUDA."""
from collections import Counter
import argparse
import json
from pathlib import Path
import re
import subprocess


def inspect(path, arches, tool="cuobjdump"):
    def count(switch, suffix):
        result = subprocess.run([str(tool), switch, str(path)], text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return Counter(int(sm) for sm in re.findall(r"\.sm_(\d+)\." + suffix + r"\s*$",
                                                     result.stdout, re.M))

    cubins = count("--list-elf", "cubin")
    ptx = count("--list-ptx", "ptx")
    missing = sorted(set(arches) - cubins.keys())
    if missing or not ptx[max(arches)]:
        raise ValueError(f"{path.name}: missing SMs {missing}, expected PTX for {max(arches)}, found {dict(ptx)}")
    return dict(file=path.name, cubins=dict(sorted(cubins.items())), ptx=dict(sorted(ptx.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--arches", required=True, help="Comma-separated, e.g. 75,86,89,120")
    parser.add_argument("--tool", default="cuobjdump")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    arches = [int(a) for a in args.arches.split(",")]
    report = [inspect(path, arches, args.tool) for path in args.files]
    content = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(content + "\n", encoding="utf8")
    print(content)


if __name__ == "__main__":
    main()
