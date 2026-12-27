"""Qwen4 native draft routing, precision and resident-memory regression checks."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'server'))
import wizza_autotune as tune
import wizza_qwen4 as q4
from wizza_engine import native_draft_status


class Draft(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.assets = dict(dflash2_path=self.root / 'draft', draft_vocab=self.root / 'vocab')

    def test_exact_token_ids(self):
        v = {str(i): i for i in range(248320)}
        v['ก'] = v.pop('248319')
        d = hashlib.sha256(json.dumps(v, ensure_ascii=False).encode()).hexdigest()
        (self.root / 'tokenizer.json').write_text('{"pre":"qwen4","vocab_size":248320}')
        vocab = self.root / 'vocab.json'
        with patch.object(q4, 'VOCAB_SHA256', d):
            vocab.write_text(json.dumps(v, sort_keys=True, indent=1), newline='\r\n')
            self.assertEqual(q4.resolve_draft(self.root,self.root,self.assets)[2], '')
            v['1'], v['2'] = v['2'], v['1']
            vocab.write_text(json.dumps(v))
            self.assertIn('token IDs', q4.resolve_draft(self.root,self.root,self.assets)[2])
            for k in self.assets:
                self.assertIn('missing',q4.resolve_draft(self.root,self.root,{**self.assets,k:None})[2])

    def test_launcher_recovery(self):
        from wizza_router import refresh_qwen4_recipe
        path = self.root / 'cache/launcher/atomic-focus.json'
        raw = dict(_auto_ada=True, arch="qwen4exp_q4_lite", drafting="mtp",
                   args=['--native','model.gguf','--pack','pack','--mtp','mtp','--spec','4'])
        (self.root/'pack/tokenizer').mkdir(parents=True)
        with patch.object(q4,'shared_assets',return_value=self.assets), patch.object(
                q4,'resolve_draft',return_value=(self.assets['dflash2_path'],self.assets['draft_vocab'],'')):
            plan=refresh_qwen4_recipe(raw,path,self.root)
            self.assertNotIn('--mtp',plan['args'])
            self.assertEqual(tune._get_arg(plan['args'],'--draft'),'dflash2')
            self.assertEqual(refresh_qwen4_recipe(raw,self.root/'manual.json',self.root),raw)
            self.assertIn('--mtp',raw['args'])
        preset = json.loads((ROOT/'config/wizza-qwen4-focus.json').read_bytes())
        tune._set_arg(preset['args'],'--pack','pack')
        with patch.object(q4,'shared_assets',return_value=self.assets), patch.object(
                q4,'resolve_draft',return_value=(None,None,'wrong token IDs')):
            plan=refresh_qwen4_recipe(preset,self.root/'config/wizza-qwen4-focus.json',self.root)
            self.assertNotIn('--draft-model',plan['args'])
            self.assertEqual(plan['draft_reason'],'wrong token IDs')

    def test_boot_messages(self):
        a = ['--draft-model','dflash2.pack']
        mtp = 'wizza mtp: draft layer loaded (native Q8_0/Q8_0), 981 MiB of VRAM'
        df = 'wizza serve: DFlash2 drafter on (draft, graphs captured in 3 ms); no MTP layer is loaded'
        self.assertEqual(native_draft_status('command --draft dflash2', a),'Unconfirmed')
        self.assertEqual(native_draft_status(mtp, a),'Native MTP')
        self.assertEqual(native_draft_status(df, a),'DFlash2 Q4')
        self.assertEqual(native_draft_status(mtp+'\n'+df,a),'Hybrid MTP + DFlash2 Q4')
        self.assertEqual(native_draft_status('',[]),'Native target only')

    def test_tiers(self):
        for cc in (75,80,86,89,90,100,120):
            for size in (6,8,12,16,24,32):
                for mode in ('focus','hyper','lossless','turbo'):
                    with self.subTest(cc=cc, size=size, mode=mode):
                        cfg, rep = self.plan(cc, size, mode)
                        a = cfg['args']
                        self.assertIn('--draft-model',a)
                        self.assertTrue('DFlash2' in rep.drafter_label)
                        if size<=8:
                            self.assertNotIn('--mtp',a)
                            self.assertEqual(tune._get_arg(a,'--draft'),'dflash2')
                            self.assertEqual(tune._get_arg(a,'--draft-fallback'),'none')
                            self.assertIn('--resident-experts',a)
                            self.assertEqual(tune._get_arg(a,'--kv'),'q4_0')
                            self.assertGreaterEqual(float(tune._get_arg(a,'--ram-keep-gib')),2.75)
                        self.assertEqual(cfg['reasoning_budget_tokens'], 45678)

    def plan(self,cc=86,size=8,mode='focus',available=11.2,missing=False):
        path = ROOT/'config'/('wizza-qwen4-'+mode+'.json')
        raw = json.loads(path.read_bytes())
        raw['reasoning_budget_tokens'] = 45678
        if missing:
            raw['draft_reason']='missing draft_vocab.bin'
            for f in ('--draft','--draft-model','--draft-tap','--draft-conf','--draft-cap','--draft-fallback','--mtp-draft-vocab'):
                tune._set_arg(raw['args'],f,None)
        hw = tune.HardwareProfile(gpus=[tune.GpuDeviceInfo(0,'GPU',cc//10,cc%10,size*1024,(size-1)*1024)],
                ram_total_gib=15.6,ram_avail_gib=available,logical_cores=8,physical_cores=4,l3_cores=4)
        return tune.auto_tune_config(raw, self.root, path, hw, hc_vram_need_gib=28, hc_ram_need_gib=34,use_calibration=False)

    def test_reserves(self):
        cfg,rep=self.plan(available=6)
        self.assertEqual(tune._get_arg(cfg['args'],'--ram-keep-gib'),'4')
        self.assertNotIn('WIZZA_RESIDENT_HEADROOM_GIB',cfg['env'])
        with patch.dict(os.environ,{'WIZZA_RESIDENT_HEADROOM_GIB':'5'}):
            self.assertNotIn('WIZZA_RESIDENT_HEADROOM_GIB',self.plan()[0]['env'])
        cfg,rep=self.plan(mode='hyper',missing=True)
        self.assertIn('--mtp',cfg['args'])
        self.assertEqual(rep.drafter_label,'Native MTP')
        self.assertNotIn('DFlash2 only',' '.join(rep.changes))
        self.assertTrue(any('draft_vocab' in w for w in rep.warnings))
        self.assertNotIn('--draft-model',cfg['args'])
        cfg,rep=self.plan()
        tune.target_only(cfg,rep)
        self.assertEqual(cfg['drafter_label'],'Native target only')


if __name__=='__main__':
    unittest.main()
