"""Validate Nano without an external inference library."""
import ctypes as c
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,'server')
from wizza_nemo import BLOCKS

def pattern(ty):
    """Wide payload range and finite, non-subnormal test scales."""
    _, size = BLOCKS[ty]
    w=np.frombuffer(hashlib.shake_128(bytes([ty])).digest(size*32),'u1').copy().reshape(32,size)
    if ty in (0,1,30):
        w[:,-1]=60
    elif ty==43:
        w[w%128==127]=126
    elif ty==40:
        w[:,:4]%=127
    elif ty==39:
        w[:,0]=120+w[:,0]%16
    elif ty in (14,11,34,35,143):
        w[:,-1]=60
    elif ty==10:
        w[:,-1]=w[:,-3]=60
    elif ty==29:
        w[:,-1]=w[:,-3]=60
    else:
        w[:,1]=60
        if ty in (3,7,12,13):w[:,3]=60
    return w

def checksum(values):
    return hashlib.sha256((values+np.float32(0)).tobytes()).hexdigest()

if __name__=='__main__':
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path('bin/nemo-native-v2') / ('probe.dll' if sys.platform=='win32' else 'probe.so')
    L=c.CDLL(str(path.resolve()))
    P=c.c_void_p
    L.nc_probe.argtypes=L.nc_reference_mm.argtypes=[c.c_int]*3+[P,c.c_int,P,P]
    L.nc_error.restype=c.c_char_p
    L.nc_decode_probe.argtypes=[c.c_int,c.c_int,P,P]
    L.nc_rank_probe.argtypes=[P,P]
    rng=np.random.default_rng(42)
    expected=json.loads(Path(__file__).with_name('format_hashes.json').read_text())
    for i,(width,size) in BLOCKS.items():
        data=pattern(i)
        y=np.empty(256*32,'f4')
        assert not L.nc_decode_probe(i,size,data.ctypes.data,y.ctypes.data),L.nc_error()
        assert checksum(y[:32*width])==expected[str(i)], i
    print('PASS CPU format fingerprints',len(BLOCKS))
    for kind in range(3):
        logits=rng.standard_normal((2,262144),dtype='f4')
        if kind==1: logits=np.round(logits)
        if kind==2: logits.fill(-2)
        ids=np.empty((2,32),'i4')
        assert not L.nc_rank_probe(logits.ctypes.data,ids.ctypes.data),L.nc_error()
        np.testing.assert_array_equal(ids,np.argsort(-logits,axis=1,kind='stable')[:,:32])
    print('PASS draft top 32, random and tied scores')
    def weights(i,n,m):
        width,size=BLOCKS[i]
        return rng.integers(48,61,size=(m,n//width,size),dtype=np.uint8)
    def probe(i,x,w):
        out=np.empty(len(w),np.float32)
        ref=np.empty_like(out)
        for op,y in ((L.nc_probe,out),(L.nc_reference_mm,ref)):
            if op(i,len(x),len(w),w.ctypes.data,w.size,x.ctypes.data,y.ctypes.data):
                raise RuntimeError(L.nc_error())
        assert np.isfinite(out).all()
        np.testing.assert_allclose(out,ref,rtol=2e-5,atol=1e-7*abs(ref).max(),err_msg=str(i))
        return out

    for n in [768,4096,3072]:
        data={}
        for i in BLOCKS:
            x=rng.integers(-120,121,n).astype('f4')
            x[::32]=127
            try:
                data[i]=weights(i,n,11)
                probe(i,x,data[i])
            except Exception as e:
                data.pop(i,None)
                print(i,repr(e))
        print(n,'individual',len(data))
        assert len(data)==len(BLOCKS)
        if n==768:first=data
        if n==4096:
            pairs=0
            for i,up in first.items():
                x=rng.integers(-120,121,768).astype('f4')
                x[::32]=127
                v=probe(i,x,up)
                a=np.resize(np.round(v/max(abs(v).max(),1e-30)*120),4096).astype('f4')
                a[::32]=127
                for j,down in data.items():
                    probe(j,a,down)
                    pairs+=1
            assert pairs==len(BLOCKS)**2
            print('pairs',pairs)
