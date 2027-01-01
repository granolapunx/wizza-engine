"""Compare the real host's proposal, residual and bonus draws to the target law."""
import ctypes as c
import os
import sys
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "native-v2/qwen4"))
from qwen4_native_decoder import _filter_shortlist_probs, _window_probabilities


class SamplerTests(unittest.TestCase):
    def test_filter(self):
        r = np.random.default_rng(712)
        for k in [1, 2, 16, 20, 64]:
            x = np.sort(r.normal(size=(8,k)).astype(np.float32),axis=1)[:, ::-1].copy()
            x[0] = 0
            ids = np.tile(np.arange(k,dtype=np.int32),(8,1))
            for top_p in (0., .01, .9, .95, 1.):
                for min_p in (0., .2):
                    args = dict(temperature=.6, top_p=top_p, min_p=min_p)
                    index, p = _window_probabilities(ids, x, **args)
                    for i in range(8):
                        a, b = _filter_shortlist_probs(ids[i], x[i], top_k=k, **args)
                        np.testing.assert_array_equal(a,index[i,:len(a)])
                        np.testing.assert_allclose(b,p[i,:len(a)]/p[i].sum(),atol=2e-7,rtol=2e-7)
                        self.assertFalse(p[i,len(a):].any())

    def test_nonfinite(self):
        ids = np.array([[7, 2, 1], [9, 4, 8]], dtype=np.int32)
        scores = np.array([[1., np.nan, 3.], [-np.inf]*3], dtype=np.float32)
        index, p = _window_probabilities(ids, scores, .6, .95, 0.)
        np.testing.assert_array_equal(index[:, 0], [7, 9])
        np.testing.assert_array_equal(p, [[1, 0, 0], [1, 0, 0]])
        self.assertEqual(ids[0, 0], 7)

    @unittest.skipUnless(os.getenv("WIZZA_TEST_CORE"), "set WIZZA_TEST_CORE to the runtime library")
    def test_distribution(self):
        lib = c.CDLL(os.environ["WIZZA_TEST_CORE"])
        ip, fp, dp = c.POINTER(c.c_int), c.POINTER(c.c_float), c.POINTER(c.c_double)
        prefix = [c.c_uint64,c.c_uint64,c.c_int,c.c_int]
        lib.wz_propose_v2.argtypes = prefix + [c.c_double,ip,fp,ip,dp]
        lib.wz_reject_v2.argtypes = prefix + [ip,ip,fp,c.c_int,ip,dp,ip]
        ids=(c.c_int*6)(0,1,2,2,1,0)
        prob=(c.c_float*6)(.25,.55,.20,.10,.60,.30)
        qi=(c.c_int*4)(2,0,2,3)
        scores=(c.c_float*4)(0,.7,0,1)
        draft, nxt, q = c.c_int(), c.c_int(), (c.c_double*4)()
        for count in (0,4):
            first=[0]*4
            bonus=[0]*3
            for anchor in range(40000):
                draft.value=1
                if count:
                    self.assertEqual(lib.wz_propose_v2(99,anchor,1,4,.85,qi,scores,c.byref(draft),q),1)
                n=lib.wz_reject_v2(99,anchor,1,3,c.byref(draft),ids,prob,count,qi,q,c.byref(nxt))
                self.assertIn(n,(0,1))
                first[draft.value if n else nxt.value]+=1
                if n: bonus[nxt.value]+=1
            self.assertEqual(first[3],0)
            for observed,law in [(first[:3],[.25,.55,.20]),(bonus,[.3,.6,.1])]:
                N=sum(observed)
                self.assertGreater(N,5000)
                chi2=sum((x-N*p)**2/(N*p) for x,p in zip(observed,law))
                print("draft width",count,"samples",N,"observed",observed,"chi2",round(chi2,4))
                self.assertLess(chi2,18.42)
        self.assertLess(lib.wz_reject_v2(0,0,8,3,c.byref(draft),ids,prob,0,None,None,c.byref(nxt)),0)


if __name__ == "__main__":
    unittest.main()
