"""CUDA correctness tests for batched expert caching and Q8_0 stripe layout."""
import ctypes as c
from pathlib import Path
import sys
import numpy as np


def check_bank(lib, count, width, rng):
    n=width*10
    batches=[]
    for t in range(48):
        # Include a full cold batch, reuse across rows, and changes of working set.
        if t%4==0:
            ids=rng.choice(512,size=n,replace=False)
        elif t%4==1:
            ids=np.tile(batches[-1][:10],width)
        else:
            ids=np.concatenate([rng.choice(46,10,replace=False) for _ in range(width)])
        batches.append(ids)
    keys=[-1]*count
    age=[0]*count
    src=np.ascontiguousarray(batches,dtype=np.int32)
    dst=np.empty((len(src),2*n+count),dtype=np.int32)
    assert lib.nc_cache_probe(count,n,len(src),src.ctypes.data,dst.ctypes.data)==0
    for now,(ids,out) in enumerate(zip(src.tolist(),dst),1):
        positions={key:i for i,key in enumerate(keys) if key in ids}
        for i in positions.values():
            age[i]=min(now+count//5,max(age[i],now)+max(1,count//18))
        slots=iter(sorted(set(range(count))-set(positions.values()),key=lambda i:(age[i],i)))
        expected=[]
        missing=[]
        for key in ids:
            missing.append(int(key not in positions))
            if key not in positions:
                i=next(slots)
                keys[i]=key
                positions[key]=i
                age[i]=now
            expected.append(positions[key])
        np.testing.assert_array_equal(out,expected+missing+keys)
    return len(src)


def main():
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path('bin/nemo-native-v2') / ('probe.dll' if sys.platform=='win32' else 'probe.so')
    lib=c.CDLL(str(path.resolve()))
    lib.nc_cache_probe.argtypes=[c.c_int]*3+[c.c_void_p]*2
    lib.nc_q8_probe.argtypes=[c.c_int]*3
    lib.nc_spare_probe.argtypes=[c.c_int]
    for width in (1,2,3,4,8):
        result=lib.nc_spare_probe(width)
        assert result==0,(width,result)
    print('PASS KV slot retirement, transfer and reset for 5 batch widths')
    rng=np.random.default_rng(71)
    total=0
    for width in (1,2,3,4,8):
        for count in (10*width,91,128):
            total+=check_bank(lib,count,width,rng)
    print('PASS cache batches',total)
    checks=0
    for n in (1024,3072,4096,9216,12288):
        for width in (1,2,3,4,8):
            for vocab in (0,1):
                result=lib.nc_q8_probe(n,width,vocab)
                assert result==0,(n,width,vocab,result)
                checks+=1
    print('PASS Q8_0 exact row comparisons',checks)


if __name__=='__main__':main()
