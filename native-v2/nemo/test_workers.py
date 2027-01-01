"""CPU-only regression tests for the Nemo verification sampler."""
import ctypes as c
import os
import unittest
from unittest.mock import patch
import numpy as np
from nemo_native_decoder import Decoder, _worker_budget


class Scores:
    """A deterministic target and a draft that sometimes guesses right."""
    def __init__(self):
        self.pos=0
        self.proposals=0

    def nc_reset(self,p):
        self.pos=0
        self.proposals=0
        return 0

    def write(self,address,row,pos):
        v=np.ctypeslib.as_array((c.c_float*262144).from_address(address+row*4*262144))
        v.fill(-99.)
        v[11:18]=np.arange(7)*.02
        v[11+pos%3]+=2.5

    def nc_logits(self,p,address):
        self.write(address,0,self.pos)
        return 0

    def nc_run(self,p,tok,last):
        self.pos+=1
        return 11+self.pos%3

    def nc_propose(self,p,tok,out,n):
        self.proposals+=1
        for i in range(n):out[i]=11+(self.pos+1+i)%3
        if self.proposals%3==0:out[0]=77
        return n

    def nc_batch(self,p,inputs,n,verify,best,address):
        if not verify:self.pos+=n
        else:
            for j in range(n):
                best[j]=11+(self.pos+j+1)%3
                if address:self.write(address,j,self.pos+j+1)
        return 0

    def nc_commit(self,p,n):
        self.pos+=n
        return 0

    def nc_stats(self,*args):return 0


class Workers(unittest.TestCase):
    def trial(self,n,**options):
        d=Decoder.__new__(Decoder)
        d.lib=Scores()
        d.width=4
        d.context=65536
        d.confidence=d.adaptive=False
        d.draft=True
        d.window=options.pop('window',3)
        d.max_draft=8
        d.cpu_workers=0
        d._spare=None  # Simulated lib has no optional cache counters.
        d.workers=d.p=None
        d.worker_count=n
        try:
            params=dict(seed=42,temperature=.7,top_k=5,top_p=.95)
            params.update(options)
            result=list(d.tokens([1,12,14,11,15],params,35))
            self.assertGreater(d.verify_batches,0)
            return result,d.accepted,d.offered,d.workers is not None
        finally:d.close()

    def test_prefix_sampler(self):
        for settings in ({},dict(repeat_penalty=1.12,frequency_penalty=.25,presence_penalty=.15,
                                  repeat_last_n=4,min_p=.02)):
            reference=self.trial(0,**settings)
            for n in (1,2,3):
                result=self.trial(n,**settings)
                self.assertTrue(result[3])
                self.assertEqual(reference[:3],result[:3])

    def test_two_chunks(self):
        for params in (dict(top_k=1),dict(repeat_penalty=1.12,frequency_penalty=.25,presence_penalty=.15,repeat_last_n=4)):
            narrow=self.trial(0,**params)
            wide=self.trial(3,window=8,**params)
            self.assertEqual(narrow[0],wide[0])
            self.assertEqual(len(wide[0]),35)
            self.assertGreater(wide[2],8)

    def test_skip(self):
        for settings in (dict(top_k=1),dict(temperature=0),dict(repeat_penalty=1.1,repeat_last_n=0)):
            self.assertFalse(self.trial(3,**settings)[3])

    def test_budget(self):
        for n in ('auto','0','1','2','3','999'):
            with patch.dict(os.environ,WIZZA_NEMO_CPU_WORKERS=n):
                self.assertEqual(_worker_budget(1),0)
                self.assertLessEqual(_worker_budget(4),int(n) if n in ('0','1','2','3') else 3)


if __name__=='__main__':unittest.main()
