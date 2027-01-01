"""Nemo AutoTune lifecycle tests. No GGUF contents or CUDA device required."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import nemo_tune as tune


class Trial:
    def __init__(self, target, context, draft=None, *, pin_budget=None):
        self.pin_budget = pin_budget
        self.draft = draft
        self.width = 4 if draft else 8
        self.closed = False

    def close(self):
        self.closed = True


class Race(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.profile = Path(tmp.name)/'profile.json'
        self.cfg = dict(nemo_draft=__file__, nemo_target='stub', nemo_race=True)
        for p in (patch.object(tune, 'Decoder', Trial),
                  patch.object(tune, 'profile_path', return_value=self.profile)):
            p.start()
            self.addCleanup(p.stop)

    def test_choose(self):
        for window in (1, 2, 3):
            self.assertEqual(tune.choose({'0':100, str(window):102}), 0)
            self.assertEqual(tune.choose({'0':100, str(window):104}), window)

    def test_cached(self):
        for winner in (2, 0, 'confidence'):
            self.profile.write_text('invalid cache')
            def probe(d, window):
                return [[1, 2]], 90 if window == winner else 70
            with patch.object(tune, 'measure', side_effect=probe) as m:
                for source in ('measured', 'cached'):
                    d, result = tune.select(self.cfg, 65536)
                    self.assertFalse(d.closed)
                    self.assertEqual(result['source'], source)
                    self.assertEqual(result['window'], 3 if winner=='confidence' else winner)
                    self.assertEqual(result.get('confidence', False), winner=='confidence')
                    self.assertEqual(bool(d.draft), bool(winner))
                    if winner:
                        self.assertEqual(d.adaptive, winner=='confidence')
                        self.assertFalse(getattr(d,'calibrating',False))
                    self.assertEqual(m.call_count, 5)

    def test_fused_gate_and_cache(self):
        import os
        def switch(d,flag):
            d.fusing=flag
            return True
        with patch.dict(os.environ,{'WIZZA_NEMO_FUSE_XXS':'auto'}),patch.object(Trial,'set_fused',switch,create=True):
            for rate,exact,enabled in [(101,True,False),(110,False,False),(108,True,True)]:
                self.profile.write_text('invalid cache')
                def probe(d,window):
                    if getattr(d,'fusing',False):
                        return ([[1,2]] if exact else [[1,3]]),rate
                    return [[1,2]],100 if window==2 else 70
                with patch.object(tune,'measure',side_effect=probe) as measured:
                    for source in ('measured','cached'):
                        d,result=tune.select(self.cfg,65536)
                        self.assertEqual(result['source'],source)
                        self.assertEqual(result['fused']['selected'],enabled)
                        self.assertEqual(getattr(d,'fusing',False),enabled)
                    self.assertEqual(measured.call_count,8 if enabled else 6)

    def test_transient_fused_win(self):
        def switch(d,flag):
            d.fusing=flag
            return True
        for rate,token,expected in [(100,1,False),(114,2,False),(114,1,True)]:
            self.profile.unlink(missing_ok=True)
            attempts=iter([(1,110),(token,rate)])
            def probe(d,window):
                if getattr(d,'fusing',False):
                    tok,speed=next(attempts)
                    return [[tok]],speed
                return [[1]],100 if window==2 else 70
            with patch.dict(tune.os.environ,{'WIZZA_NEMO_FUSE_XXS':'auto'}),patch.object(Trial,'set_fused',switch,create=True),patch.object(tune,'measure',side_effect=probe) as m:
                for source in ('measured','cached'):
                    obj,result=tune.select(self.cfg,65536)
                    self.assertEqual(result['source'],source)
                    self.assertEqual(result['fused']['selected'],expected)
                    self.assertEqual(getattr(obj,'fusing',False),expected)
                    self.assertEqual(result['rates']['2'],round(2*110*114/224,3) if expected else 100)
                self.assertEqual(m.call_count,8)

    def test_same_pin_budget_across_trials(self):
        budgets = []
        def probe(d, window):
            self.assertTrue(d.calibrating)
            budgets.append(d.pin_budget)
            return [[1]], 80 if window else 70
        with patch.object(tune, 'measure', side_effect=probe), patch.object(tune, 'available_ram', return_value=40<<30):
            tune.select(self.cfg, 65536)
        self.assertEqual(budgets, [40<<30]*5)

    def test_mismatch_and_failure(self):
        for candidate in (([[4]], 130), MemoryError('workspace')):
            with patch.object(tune, 'measure', side_effect=[([[1]], 100), candidate]):
                d, result = tune.select(self.cfg, 65536)
                self.assertFalse(d.draft)
                self.assertEqual(result['source'], 'fallback')
                self.assertFalse(self.profile.exists())

    def test_wide(self):
        with patch.object(Trial,'max_draft',8,create=True):
            for winner in (8, 'confidence8'):
                self.profile.unlink(missing_ok=True)
                def probe(d,window):
                    return [[1, 2]], 100 if window==winner else 70
                with patch.object(tune,'measure',side_effect=probe) as m:
                    for source in ('measured','cached'):
                        d,result=tune.select(self.cfg,65536)
                        self.assertEqual(result['source'],source)
                        self.assertEqual(d.window,8)
                        self.assertEqual(d.confidence,winner=='confidence8')
                        self.assertEqual(len(d.windows),9)
                        self.assertEqual(m.call_count,7)

    def test_overlap(self):
        class CpuTrial(Trial):
            cpu_supported=True
            cpu_count=20
            cpu_workers=0
            lib=type('Reset',(),{'nc_reset':lambda p:0})
            p=1
            def check(self,n):return n
            def set_cpu(self,n):
                self.cpu_workers=n
                return n
        for rate,token,selected in [(130,1,True),(130,2,False),(101,1,False)]:
            self.profile.unlink(missing_ok=True)
            def probe(d,window):
                if window:return [[1]],70
                return ([[token]],rate) if d.cpu_workers else ([[1]],100)
            with patch.object(tune,'Decoder',CpuTrial), patch.object(tune,'measure',side_effect=probe), patch.dict(tune.os.environ,{'WIZZA_NEMO_CPU_EXPERTS':'auto'}),patch.object(tune.os,'process_cpu_count',return_value=16,create=True):
                for source in ('measured','cached'):
                    d,result=tune.select(self.cfg,65536)
                    self.assertEqual(source,result['source'])
                    self.assertEqual(d.cpu_workers,8 if selected else 0)
                    self.assertEqual(result['cpu']['0']['exact'],token==1)


    def test_layer_masks_roundtrip(self):
        class LayerTrial(Trial):
            lib=type('Lib',(),{'nc_fusion_plan':True})
            active=False
            def fusion_plan(self,masks=None):
                self.restored=masks is not None
                self.mask=masks if masks is not None else [0,6]*20
                return self.mask
            def set_fused(self,on):
                self.active=on
                return True
        def probe(d,w):
            return [[9,8]],(117 if d.active else (100 if w==2 else 62))
        with patch.object(tune,'Decoder',LayerTrial),patch.object(tune,'measure',side_effect=probe) as measured:
            d,m=tune.select(self.cfg,65536)
            self.assertEqual(m['fused']['widths'],[0,20,20,0,0,0,0,0])
            self.assertTrue(d.active)
            again,meta=tune.select(self.cfg,65536)
            self.assertEqual(meta['source'],'cached')
            self.assertTrue(again.active and again.restored)
            self.assertEqual(d.mask,again.mask)
            self.assertEqual(measured.call_count,8)

    def test_bad_layer_plan(self):
        trial=dict(selected=True,arm='2',base=100,control=100,exact=True,faster=110,recheck=110)
        for mask in ([],[0]*40,[1]*41,[256]*40,[True]*40,[-1]*40):
            with self.assertRaises(ValueError):
                tune._validate_fusion(dict(trial,mask=mask),2,{'2':110})
        tune._validate_fusion(dict(trial,mask=[7]*40),2,{'2':110})

    def test_direct_plan(self):
        class ScalarTrial(Trial):
            lib=type('Lib',(),{'nc_fusion_plan':True,'nc_reset':lambda p:0})
            p=1
            active=False
            def check(self,status):return status
            def fusion_plan(self,masks=None):
                return masks if masks is not None else [1]*40
            def set_fused(self,on):
                self.active=on
                return True
        def probe(d,w):
            assert w==0
            return [[1,3]],110 if d.active else 100
        cfg=dict(self.cfg,nemo_draft=None)
        with patch.object(tune,'Decoder',ScalarTrial),patch.object(tune,'measure',side_effect=probe) as measured:
            for _ in range(2):
                d,m=tune.select(cfg,65536)
                self.assertTrue(d.active)
                self.assertEqual(m['rates']['0'],110)
                self.assertEqual(m['fused']['mask'],[1]*40)
            self.assertEqual(measured.call_count,4)

    def test_override(self):
        for draft in (None, 'pack'):
            d, result = tune.select(dict(self.cfg, nemo_race=False, nemo_draft=draft), 65536)
            self.assertEqual(d.draft, draft)
            self.assertFalse(self.profile.exists())


if __name__ == '__main__':
    unittest.main()

