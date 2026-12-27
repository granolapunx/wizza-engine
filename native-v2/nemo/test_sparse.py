"""Compare Native sparse index selection against the exact stable reference order."""
from pathlib import Path
import ctypes as c
import numpy as np
import sys

def main():
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path('bin/nemo-native-v2') / ('probe.dll' if sys.platform=='win32' else 'probe.so')
    lib=c.CDLL(str(path.resolve()))
    lib.nc_shortlist.argtypes=[c.c_void_p,c.c_void_p,c.c_int]
    rng=np.random.default_rng(42)
    passed=0
    for n in [2049,2050,3072,4096,7104,8191,8192,8193,16384,65536,131072,1048576]:
        for scores in [np.zeros(n,'f4'),rng.integers(-3,4,n).astype('f4'),rng.standard_normal(n,dtype='f4')]:
            idx=np.empty(2048,dtype='i4')
            assert lib.nc_shortlist(scores.ctypes.data,idx.ctypes.data,n)==0
            threshold=np.partition(scores,n-2048)[n-2048]
            gt=np.flatnonzero(scores>threshold)
            gt=gt[np.argsort(gt%1024,kind='stable')]
            eq=np.flatnonzero(scores==threshold)
            ref=np.r_[gt,eq[:2048-len(gt)]]
            np.testing.assert_array_equal(idx,ref)
            passed+=1
    print('PASS sparse indices',passed)
if __name__=='__main__':main()
