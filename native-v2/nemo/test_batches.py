"""Run on an idle GPU with a packed Nano target and the matching DFlash2 pack."""
import argparse
import ctypes as c
import time
import numpy as np
from nemo_native_decoder import Decoder


def check_prefixes(d, ids):
    """Force every possible accepted prefix, then compare all logits and the next proposal."""
    L, p, ok = d.lib, d.p, d.check
    w = d.width
    vmax = getattr(d, 'verify_max', min(4, w))
    assert w in (4, 8) and vmax in (4, 8)
    def check_ranking(scores):
        if not getattr(d,'has_gpu_rank',False):return
        count=len(scores)
        ranked=np.empty((count,32),np.int32)
        values=np.empty_like(ranked,dtype=np.float32)
        ok(L.nc_sample_rank(p,count,ranked.ctypes.data,values.ctypes.data))
        for row,idx,v in zip(scores,ranked,values):
            assert len(np.unique(idx))==32 and np.all((idx>=0)&(idx<len(row)))
            np.testing.assert_array_equal(v,row[idx])
            np.testing.assert_array_equal(v,np.sort(np.partition(row,-32)[-32:])[::-1])
        recovered=np.empty_like(scores[0])
        ok(L.nc_logits_row(p,count,count-1,recovered.ctypes.data))
        np.testing.assert_array_equal(recovered,scores[-1])
    def replay(batch):
        ok(L.nc_reset(p))
        for i in range(0, len(ids), w):
            ok(L.nc_batch(p, (c.c_int*w)(*ids[i:i+w]), w, 0, None, None))
        results = []
        base_toks = [1410, 1572, 1321, 1025, 1612, 1744, 1891, 1933]
        for rows,n in [(r,n) for r in range(2, vmax+1) for n in range(1,r+1)]:
            tokens = (c.c_int*rows)(base_toks[0]+n, *base_toks[1:rows])
            scores = np.empty((rows, 262144), np.float32)
            if batch:
                best = (c.c_int*rows)()
                ok(L.nc_batch(p, tokens, rows, 1, best, scores.ctypes.data))
                check_ranking(scores)
                ok(L.nc_commit(p, n))
            else:
                for j in range(n):
                    ok(L.nc_run(p, tokens[j], 1))
                    ok(L.nc_logits(p, scores[j].ctypes.data))
                    if j==0:check_ranking(scores[:1])
            draft = (c.c_int*3)()
            ok(L.nc_draft(p, 1180, draft))
            results.append((scores[:n].copy(), list(draft)))
        return results
    reference = replay(False)
    trial = replay(True)
    for (a, proposal), (b, proposed) in zip(reference, trial):
        np.testing.assert_array_equal(a, b)
        assert proposal == proposed, (proposal, proposed)
    print(f'PASS: all {len(reference)} verification/commit combinations (rows=2..{vmax}), target logits and draft ring at', len(ids))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('target')
    ap.add_argument('--long', action='store_true')
    args = ap.parse_args()
    d = Decoder(args.target, 65536, 'pack')
    try:
        prompt = d.encode("Return a JSON array containing the integers 1 through 80, in order.")
        ids = (prompt * 256)[:4096]
        assert len(ids) == 4096
        check_prefixes(d, ids[:32])
        if args.long:
            check_prefixes(d, ids)
        for size in ([77, 2059] if args.long else [77]):
            outputs = []
            w_orig, v_orig = d.width, getattr(d, 'verify_max', 4)
            cases = [(1,1,3,False), (w_orig,min(4,v_orig),1,False), (w_orig,min(4,v_orig),2,False),
                     (w_orig,min(4,v_orig),3,False), (w_orig,min(4,v_orig),3,True)]
            if d.max_draft >= 8:
                cases.extend([(w_orig,v_orig,8,False), (w_orig,v_orig,8,True)])
            for width,vmax,window,gate in cases:
                d.confidence = gate
                d.width, d.verify_max, d.window = width, vmax, window
                start = time.perf_counter()
                outputs.append(list(d.tokens(ids[:size], dict(temperature=.6, top_k=20, top_p=.95, seed=42), 48, reuse=False)))
                print(size, width, vmax, window, gate, len(outputs[-1]), 'tokens', round(time.perf_counter()-start, 3), 'seconds')
                assert d.lookups >= size*280 and 0 <= d.hits <= d.lookups
            d.width, d.verify_max = w_orig, v_orig
            assert all(o==outputs[0] for o in outputs) and d.verify_batches > 0
            print('PASS: same sampled tokens', size)
    finally:
        d.close()


if __name__ == '__main__':
    main()
