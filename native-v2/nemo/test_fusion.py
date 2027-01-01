"""Full 768x4096 up, activation and 4096x768 down through the production CUDA paths."""
import ctypes as c
from pathlib import Path
import os, sys
import numpy as np

if __name__ == '__main__':
    sys.path.insert(0,str(Path('server').resolve()))
    from wizza_nemo import BLOCKS
    dll=Path(sys.argv[1]) if len(sys.argv)>1 else Path('bin/nemo-native-v2')/('probe.dll' if os.name=='nt' else 'probe.so')
    lib=c.CDLL(str(dll.resolve()))
    lib.nc_error.restype=c.c_char_p
    probe=lib.nc_fusion_probe
    probe.argtypes=[c.c_int]*4+[c.c_void_p]*2+[c.c_int]
    rng=np.random.default_rng(618)
    def weights(q,cols,rows):
        block,size=BLOCKS[q]
        # Finite scales, including FP32, BF16, F16 and the packed IQ1_M scales.
        raw=rng.integers(48,61,size=(rows+80,cols//block*size),dtype='u1')
        if q==39:raw[:,::17]=125
        return raw
    down={q:weights(q,4096,768) for q in BLOCKS}
    total=0
    for i,u in enumerate(BLOCKS):
        up=weights(u,768,4096)
        for j,v in enumerate(BLOCKS):
            dn=down[v]
            for n in (range(1,9) if '--all-widths' in sys.argv else [1+(i+3*j)%8]):
                rc=probe(u,v,up.shape[1],dn.shape[1],up.ctypes.data,dn.ctypes.data,n)
                if rc<0: raise RuntimeError((u,v,n,lib.nc_error()))
                if rc: raise AssertionError((u,v,n,'activation mismatch',rc&1,'down mismatch',rc>>1))
                total+=1
        print('up',u,'matched',len(BLOCKS),'down formats',flush=True)
    print('PASS fused vs unfused, including intermediate and final bit patterns',total)
