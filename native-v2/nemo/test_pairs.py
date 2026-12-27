"""CUDA projection pair probes. The old CPU library is a test oracle only."""
import ctypes as c, os, sys
from pathlib import Path
import numpy as np
if __name__=='__main__':
    sys.path.insert(0,'server')
    from wizza_nemo import BLOCKS
    d=Path(__file__).resolve().parent
    class Traits(c.Structure):
        _fields_=[('name',c.c_char_p),('block',c.c_longlong),('inter',c.c_longlong),('size',c.c_size_t),('quant',c.c_bool),('dequant',c.c_void_p)]
    if os.name=='nt':
        oracle=Path('bin/nemo-cuda-v2/ggml-base.dll')
    else:
        from wizza_autotune import probe_hardware
        gpu=probe_hardware(Path.cwd()).visible_gpus()[0]
        oracle=Path(f'bin/muse-auto-v2-sm{gpu.cc}/libggml-base.so')
    lib=c.CDLL(str(oracle.resolve()))
    lib.ggml_get_type_traits.restype=c.POINTER(Traits)
    L=c.CDLL(str((Path('bin/nemo-native-v2') / ('probe.dll' if sys.platform=='win32' else 'probe.so')).resolve()))
    P=c.c_void_p
    L.nc_probe.argtypes=[c.c_int]*3+[P,c.c_int,P,P]
    L.nc_error.restype=c.c_char_p
    rng=np.random.default_rng(42)
    def weights(i,n,m):
        width,size=BLOCKS[i]
        w=rng.integers(48,61,size=(n*m//width,size),dtype=np.uint8)
        y=np.empty((m,n),np.float32)
        if i==0:y[:]=w.view('f4').reshape(m,n)
        elif i==1:y[:]=w.view('f2').reshape(m,n)
        elif i==30:y[:]=(w.view('u2').astype('u4')<<16).view('f4').reshape(m,n)
        else:
            t=lib.ggml_get_type_traits(i).contents
            assert t.dequant and (width,size)==(t.block,t.size),(i,t.name,t.block,t.size)
            c.CFUNCTYPE(None,P,P,c.c_longlong)(t.dequant)(w.ctypes.data,y.ctypes.data,n*m)
        assert np.isfinite(y).all(),i
        return w,y
    def probe(i,x,data):
        w,y=data
        out=np.empty(len(y),np.float32)
        if L.nc_probe(i,len(x),len(y),w.ctypes.data,w.size,x.ctypes.data,out.ctypes.data):
            raise RuntimeError(L.nc_error())
        z=y.astype('f8')*x
        err=np.max(abs(out-z.sum(axis=1))/np.maximum(1e-30,abs(z).sum(axis=1)))
        if not err<2e-5:raise ValueError((i,err,out[0],z[0].sum()))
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
