"""Compare mixed-quant CUDA projections against generic dequantization using a test build."""
from pathlib import Path
import sys,ctypes as c, numpy as np
d=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(d/'server'))
from wizza_nemo import BLOCKS
L=c.CDLL(str(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else d/'bin/nemo-native-v2'/('probe.dll' if sys.platform=='win32' else 'probe.so')))
rng=np.random.default_rng(23)
for fn in (L.nc_probe,L.nc_reference_mm):
    fn.argtypes=[c.c_int]*3+[c.c_void_p,c.c_int,c.c_void_p,c.c_void_p]
for ty in (13,14,39):
    for n in (768,3072,4096,9216,12288):
        m=37
        width,size=BLOCKS[ty]
        w=rng.integers(0,256,size=(m*n//width,size),dtype=np.uint8)
        if ty==39:w[:,0]=rng.integers(113,130,len(w),dtype=np.uint8)
        if ty==13:w[:,:4]=rng.uniform(.002,.1,(len(w),2)).astype('f2').view('u1')
        if ty==14:w[:,-2:]=rng.uniform(.0001,.01,len(w)).astype('f2').view('u1').reshape(-1,2)
        x=rng.normal(size=n).astype('f4')
        a,b=np.zeros(m,'f4'),np.zeros(m,'f4')
        for fn,out in ((L.nc_probe,a),(L.nc_reference_mm,b)):
            assert fn(ty,n,m,w.ctypes.data,w.nbytes,x.ctypes.data,out.ctypes.data)==0
        assert np.isfinite(a).all() and np.array_equal(a,b),(ty,n,max(abs(a-b)),a[:3],b[:3])
print('PASS optimized vs scalar CUDA 555 exact rows')
L.nc_pair_tile.argtypes=[c.c_int,c.c_int,c.c_void_p,c.c_int,c.c_void_p,c.c_void_p]
for ty in (13,14):
    m,n=256,3072
    width,size=BLOCKS[ty]
    w=rng.integers(0,256,(m,12,size),dtype='u1')
    if ty==13:w[:,:,[1,3]]=48
    else:w[:,:,-1]=48
    x=rng.standard_normal((2,n),dtype='f4')
    out=np.empty((2,m),dtype='f4')
    ref=np.empty_like(out)
    assert not L.nc_pair_tile(ty,m,w.ctypes.data,w.nbytes,x.ctypes.data,out.ctypes.data)
    for j in range(2):
        assert not L.nc_reference_mm(ty,n,m,w.ctypes.data,w.nbytes,x[j].ctypes.data,ref[j].ctypes.data)
    np.testing.assert_array_equal(out,ref)
print('PASS Q5_K/Q6_K shared tile 1024 exact rows')
