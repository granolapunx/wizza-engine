"""Build standalone CUDA kernel images and audit actual PTXAS spills, never infer them from stack."""
import argparse
import json
from pathlib import Path
import re
import subprocess


def parse(log):
    rows = []
    for label, stack, stores, loads, regs in re.findall(
            r'Function properties for ([^\n]*gr_down_q8_fast_kernel[^\n]*)\s+'
            r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\s+'
            r'ptxas info\s*: Used (\d+) registers', log):
        t, pfs = re.search(r'ILi(\d+)ELi4ELb([01])E', label).groups()
        rows.append(dict(width=int(t), staged=bool(int(pfs)), stack=int(stack),
                         stores=int(stores), loads=int(loads), registers=int(regs)))
    if {(r["width"], r["staged"]) for r in rows} != {(t, s) for t in range(1, 9) for s in (False, True)}:
        raise ValueError("Incomplete T=1..8 PTXAS report")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--sm', nargs='+', type=int, default=[120, 121])
    ap.add_argument('--stream', action='store_true', help='Test the experimental Blackwell streaming build')
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1] / 'native-v2/engine'
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Without this generated header geometry.hpp silently defaults to Flash Next.
    header = out / 'wizza/core/geometry_selected.hpp'
    header.parent.mkdir(parents=True, exist_ok=True)
    header.write_text('#pragma once\n#include "wizza/core/geometries/q4_lite.hpp"\n')
    for sm in args.sm:
        base = out / f'gr-sm{sm}'
        cmd = ['nvcc', '--cubin', '-std=c++20', '-DNDEBUG', '-DWIZZA_HAVE_DFLASH2=1',
               '-DWIZZA_CUBLASLT_MXFP8=1', '-DWIZZA_Q6K_EXPERTS=1', '-DWIZZA_VERIFY_MAX_T=8',
               '-DWIZZA_GR_STREAM_BW=' + str(int(args.stream)), '-I' + str(out), '-Ithird_party/ggml', '-Iinclude',
               '-Xptxas=-v', '-arch=sm_' + str(sm), 'src/kernels/cuda/fused_gr.cu',
               '-o', str(base.with_suffix('.cubin'))]
        with base.with_suffix('.log').open('wb') as f:
            subprocess.run(cmd, cwd=root, stdout=f, stderr=subprocess.STDOUT, check=True)
        rows = parse(base.with_suffix('.log').read_text(errors="replace"))
        base.with_suffix('.json').write_text(json.dumps(dict(geometry="q4_lite", command=cmd, rows=rows), indent=2))
        print(sm, len(rows), 'variants, max bytes',
              {k: max(r[k] for r in rows) for k in ('stack','stores','loads')}, flush=True)


if __name__ == '__main__':
    main()
