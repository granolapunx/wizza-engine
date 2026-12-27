"""Build the standalone NemoChonk CUDA library using the system NVCC."""
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from formats import generate

d = Path(__file__).resolve().parent
eng = d.parent / 'engine'
dest = d.parents[1] / 'bin/nemo-native-v2'
dest.mkdir(exist_ok=True, parents=True)
flags = ['nvcc', '-std=c++17', '-O3', '-DWIZZA_NEMO_LATENT_MOE', '--use_fast_math',
         '-I'+str(eng/'include')]
if os.name == 'nt':
    flags.append('-Xcompiler=/MT,/EHsc,/utf-8')
    targets = [75, 80, 86, 89, 120]
else:
    flags.append('-Xcompiler=-fPIC')
    supported = subprocess.check_output(['nvcc', '--list-gpu-code'], text=True).split()
    targets = [sm for sm in (75, 80, 86, 89, 90, 100, 120, 121) if 'sm_'+str(sm) in supported]
    requested = os.environ.get('CUDA_ARCHS', 'native')
    if requested == 'native':
        targets = sorted({int(cap.replace('.', '')) for cap in subprocess.check_output(
            ['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'], text=True).split()})
    elif requested != 'all':
        targets = [int(sm.split('-')[0]) for sm in requested.split(';')]
    if not targets or any(sm < 75 or 'sm_'+str(sm) not in supported for sm in targets):
        sys.exit('Select a CUDA toolkit supporting the requested SM (75 or newer)')
for sm in targets:
    flags.append(f'-gencode=arch=compute_{sm},code=sm_{sm}')
sm = min(targets)
flags.append(f'-gencode=arch=compute_{sm},code=compute_{sm}')
probe = '--test' in sys.argv
if probe:
    flags.append('-DWIZZA_NEMO_TEST')
with tempfile.TemporaryDirectory(dir=dest) as td:
    temp = Path(td)
    generate(eng, temp/'formats.cuh')
    name = ('probe' if probe else 'nemo') + ('.dll' if os.name == 'nt' else '.so')
    subprocess.run(flags+['-I'+td, '--shared', str(d/'nemo.cu'),
                          str(eng/'src/kernels/cuda/native_moe.cu'), '-o', name], cwd=td, check=True)
    if os.name != 'nt':
        ctypes.CDLL(str(temp/name)).nc_open
    os.replace(temp/name, dest/name)
