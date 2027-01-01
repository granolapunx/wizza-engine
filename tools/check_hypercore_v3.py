"""Run with python -B tools/check_hypercore_v3.py."""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch
from check_worker_tune import result
import wizza_hypercore_v3 as v


class Tests(unittest.TestCase):
    def setUp(self):
        self.raw = dict(args=[], env={})
        self.base = dict(exe='bin/wizza-engine-direct', env={}, args=[
            '--max-context','262144','--kv','int8','--kv-grow','--pack','pack',
            '--draft','dflash2','--pool-workers','6','--draft-cap','8'])
        self.worker='bin/wizza-engine-direct-v3'

    def profiles(self,ram=46):
        with patch.dict(v.os.environ, {}, clear=True), patch.object(v.w,'_headroom',return_value=24):
            return v.plans(self.base,self.worker,self.raw,ram,Path('.'))

    def test_input_unchanged(self):
        original=copy.deepcopy(self.base)
        profiles=self.profiles()
        self.assertEqual(len(profiles),4)
        self.assertEqual(self.base,original)
        for cfg in profiles:
            for key in ('--draft','--draft-cap','--pool-workers','--kv','--max-context'):
                self.assertEqual(v.arg(cfg['args'],key),v.arg(original['args'],key))
            self.assertNotIn('--max-tokens',cfg['args'])
            self.assertEqual(cfg['env']['WIZZA_V3_UNION'],'1')
        self.assertEqual(v.w._length(profiles[-1]['args']),28672)
        self.assertNotIn('--kv-grow',profiles[-1]['args'])
        self.assertEqual(v.arg(profiles[-1]['args'],'--kv-resident'),'24576')

    def test_skip_pressure_and_explicit_reserve(self):
        self.assertEqual(len(self.profiles(25)),2)
        self.raw['args']=['--kv-resident','65536']
        self.assertEqual(len(self.profiles()),2)
        self.raw['env']={'WIZZA_L3_PF':'0'}
        self.assertEqual(len(self.profiles()),1)
        self.raw['env']={'WIZZA_V3_UNION':'0'}
        self.assertFalse(self.profiles())

    def test_single_worker(self):
        self.base['args'][self.base['args'].index('--pool-workers')+1]='1'
        self.assertEqual([p['_worker_label'] for p in self.profiles()],['Union','Union+KV'])

    def test_quant_neutral(self):
        for gate in ['Q4_K','IQ2_S','IQ3_XXS','IQ4_XS','Q8_0']:
            for down in ['Q2_K','Q3_K','Q5_K','Q6_K','Q8_0']:
                self.base['args'].extend(['--native',gate+'-'+down+'.gguf'])
                self.assertTrue(all(p['args'][-2:]==self.base['args'][-2:] or
                                    v.arg(p['args'],'--native')==gate+'-'+down+'.gguf'
                                    for p in self.profiles()))
                del self.base['args'][-2:]

    def test_gate(self):
        def sample(scale):
            a=result(scale)
            for row in a['rows']: row['retries']=0
            return a
        pairs=[(sample(1),sample(.95)) for _ in range(2)]
        self.assertTrue(v.choose(pairs,16384)[0])
        self.assertFalse(v.choose(pairs[:1],16384)[0])
        self.assertFalse(v.choose([(sample(1),sample(1.02))]*2,16384)[0])
        for key,value in [('retries',1),('digest','f'*64)]:
            trial=copy.deepcopy(pairs)
            trial[0][1]['rows'][0][key]=value
            self.assertFalse(v.choose(trial,16384)[0])
        pairs[0][1]['checks'][0]=False
        self.assertFalse(v.choose(pairs,16384)[0])

    def test_v2_only(self):
        self.assertIsNone(v._worker(self.base,Path('missing')))


if __name__=='__main__':
    unittest.main()
