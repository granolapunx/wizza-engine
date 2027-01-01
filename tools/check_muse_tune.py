"""Planner and fault checks. No physical GPU required."""
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"server"))
import wizza_muse_tune as m
from wizza_dense_rtx import TYPES, PLAIN, TARGETS


def trial(decode=2000, prefill=2000):
    return dict(checks=[True]*5, samples=[[96, decode, 25, 50] for _ in range(3)]
                + [[32, decode/3, 4000, prefill]], free=512, boot=4)


class Selection(unittest.TestCase):
    def test_routes(self):
        self.assertEqual(m.decide(trial(), trial(1980), 65536), (False,None))
        self.assertEqual(m.decide(trial(), trial(1100), 65536), (True,None))
        win, threshold = m.decide(trial(), trial(1100, 4100), 65536)
        self.assertTrue(win)
        self.assertEqual(threshold, 4000)
        self.assertEqual(m.decide(trial(), trial(1100,4100),4000), (True,None))
        win, threshold = m.decide(trial(1100,4100), trial(), 65536)
        self.assertFalse(win)
        self.assertTrue(threshold)

    def test_gates(self):
        base = trial()
        base["checks"][0] = False
        for bad in [dict(trial(700), free=100), dict(trial(700), checks=[True]*4+[False])]:
            self.assertEqual(m.decide(base,bad,65536), (False,None))
        for v in [None, -1, float("nan"), float("inf")]:
            bad = trial(700)
            bad["samples"][0][1] = v
            with self.assertRaises(ValueError):
                m.decide(base,bad,65536)

    def test_startup_slowdown(self):
        policy = m.Policy([],1,4096,None,[],[trial(),trial(700)])
        with patch.object(m,"reserve",return_value=512), patch.object(m,"_sample",return_value=[96,2400,30,5]):
            with self.assertRaises(RuntimeError):
                policy.check_loaded(Mock())
        with patch.object(m,"reserve",return_value=80):
            with self.assertRaises(RuntimeError):
                policy.check_loaded(Mock())

    def test_cache_and_disabled(self):
        plan = dict(family="muse-glimmer",muse_auto_draft="draft.gguf",max_context=32768,
                    args=["--spec-type","ngram-mod"],native_dense_v2=True)
        other = dict(plan,args=["--spec-type","draft-dflash2"])
        report = SimpleNamespace(enabled=True,hardware=Mock(),primary_gpu_index=2,multi_gpu_indices=[])
        with tempfile.TemporaryDirectory() as d, patch.object(m,"alternate",return_value=other), \
                patch("wizza_dense_cache.prepare_dense",return_value=other), \
                patch.object(m,"_fingerprint",return_value="mock"), \
                patch.object(m,"measure",side_effect=[trial(),trial(900)]) as probe, \
                patch.dict(m.os.environ,WIZZA_MUSE_TUNE="1",WIZZA_MUSE_MODE="adaptive"):
            def run():
                return m.select(plan,plan,Path(d),report,lambda s:None)
            policy = run()
            self.assertEqual(policy.active,1)
            self.assertEqual(run().active,1)
            self.assertEqual(probe.call_count,2)
            policy.path.write_text("invalid")
            self.assertIsNone(run())  # failed fresh probe cannot reuse malformed evidence
            self.assertEqual(probe.call_count,3)
            with patch.dict(m.os.environ,WIZZA_MUSE_TUNE="0"):
                self.assertIsNone(run())
            with patch.dict(m.os.environ,WIZZA_MUSE_MODE="fixed"):
                self.assertIsNone(run())
            self.assertEqual(probe.call_count,3)

    def test_plan_matrix(self):
        t = m.tune
        target = t.GgufModelSpec(Path("main.gguf"),arch="muse-glimmer",name="Muse",
            embedding_length=4096,block_count=36,vocab_size=8192,context_length=262144,
            token_embd_gib=.3,total_gib=8,head_count_kv_per_layer=[4]*36,swa_mask=[False]*36)
        draft = t.GgufModelSpec(Path("draft.gguf"),arch="dflash",base_name="Muse",is_dflash_draft=True,
            embedding_length=4096,block_count=4,context_length=131072,selector_rank=8,selector_top_k=64,
            selector_prev=(8,8192),selector_next=(8,8192),draft_fc=(12288,4096),
            draft_layers=(2,10,14),draft_block_size=8,total_gib=.6,head_count_kv_per_layer=[1]*4,swa_mask=[False]*4)
        cfg = dict(family="muse-glimmer",muse_auto_draft="draft.gguf", max_context=65536,
                   args=["-m","main.gguf","-ub","256","-np","1","--spec-type","ngram-mod"])
        cases = 0
        types = sorted(set(TYPES)|PLAIN)
        with patch.object(t,"inspect_gguf_spec",side_effect=lambda p: draft if p.name=="draft.gguf" else target):
            for sm in TARGETS:
                gpu = t.GpuDeviceInfo(3, "unnamed", sm//10,sm%10,24576,23500)
                r = SimpleNamespace(hardware=t.HardwareProfile(gpus=[gpu]),primary_gpu_index=3,
                                    multi_gpu_indices=[],enabled=True)
                kv = "f16" if sm < 80 else "bf16"
                for ctx in (4096, 65536, 131072, 262144):
                    cfg.update(max_context=ctx)
                    for flag,val in [("-c",str(ctx)),("-ctk",kv),("-ctv",kv)]:
                        m.put(cfg["args"],flag,val)
                    for a in types:
                        for b in types:
                            target.dense_types, draft.dense_types = (a,), (b,)
                            alt = m.alternate(cfg,ROOT,r)
                            cases += 1
                            if ctx > draft.context_length:
                                self.assertIsNone(alt)
                                continue
                            self.assertEqual(m.get(alt["args"],"-ctkd"),kv)
                            self.assertEqual(m.get(alt["args"],"--spec-draft-n-max"),"7")
                            ng = m.alternate(alt,ROOT,r)
                            self.assertNotIn("-md",ng["args"])
                            self.assertNotIn("--spec-draft-sampling",ng["args"])
                            for f in ("-c","-m","-ctk","-ctv","-np"):
                                self.assertEqual(m.get(ng["args"],f),m.get(cfg["args"],f))
            cfg["max_context"]=65536
            m.put(cfg["args"],"-c","65536")
            gpu.vram_free_mib=4096
            self.assertIsNone(m.alternate(cfg, ROOT, r))
            self.assertIsNone(m.select(dict(cfg,muse_auto_draft=None), dict(native_dense_v2=True), ROOT,r))
        print(cases, "synthetic routing cases (fixed geometry, no GPU kernels)")

    def test_switch(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"pair.json"
            path.write_text("{}")
            worker = Mock(max_context=65536, internal_port=8100)
            plans = [dict(args=["--spec-type",s]) for s in ("ngram-mod","draft-dflash2")]
            policy = m.Policy(plans,1,8000,path,None)
            data = b" "*30000
            def count(n):
                worker._opener.open.return_value=io.BytesIO(json.dumps(dict(input_tokens=n)).encode())
            policy.before_request(worker,data,[dict(role="assistant")])
            worker._opener.open.assert_not_called()
            count(16000)
            with patch.object(m, "_post") as warm:
                policy.before_request(worker,data,[])
                warm.assert_called_once()
            worker._reload_muse.assert_called_once_with(plans[0])
            count(7000)
            policy.before_request(worker,data,[])
            self.assertEqual(policy.active,0)
            count(400)
            worker._reload_muse.side_effect=[RuntimeError("failed"),None]
            policy.before_request(worker,b"{}",[])
            worker._reload_muse.assert_called_with(plans[0])
            self.assertFalse(path.exists())
            self.assertIsNone(policy.threshold)



class Mixed(unittest.TestCase):
    def trial(self, decode=2000, prefill=2000):
        return dict(trial(decode,prefill),extra=[True,True,False], acceptance=.60,
                    code=dict(ok=True,tokens=500,ms=decode*4))

    def test_mixed_selection(self):
        ng = dict(args=["--spec-type","ngram-mod"])
        q4 = dict(args=["-md","q4.gguf"])
        mix = dict(args=["-md","mixed.gguf"],muse_mixed=True)
        fast = self.trial(900)
        for plans, rows, expected in (
            ([ng,q4,mix],[self.trial(3000),self.trial(),fast],2),
            ([ng,mix],[self.trial(),fast],1),
            ([q4,ng,mix],[self.trial(),self.trial(3000),fast],2),
            ([q4,ng,mix],[self.trial(),self.trial(3000),self.trial(1980)],0)):
            self.assertEqual(m.choose(plans,rows,65536)[0],expected)
        self.assertEqual(m.choose([ng,q4,mix],[self.trial(3000,1000),self.trial(),fast],65536),
                         (2,62400,0))
        # A few hundred ms of faster prefill cannot pay two worker boots.
        self.assertEqual(m.choose([ng,mix],[self.trial(3000,3000),self.trial(900,3400)],65536),
                         (1,None,0))
        for bad in [dict(fast,checks=[True]*4+[False]),dict(fast,extra=[True,False,True]),
                    dict(fast,free=152),dict(fast,acceptance=.12),dict(fast,acceptance=.52),
                    dict(fast,code=dict(ok=False)),self.trial(800,3000),
                    dict(fast,code=dict(ok=True,tokens=500,ms=10400))]:
            self.assertFalse(m.mixed_wins(self.trial(),bad))
        with self.assertRaises(ValueError):
            m.choose([ng,mix],[fast],65536)

    def test_boundary(self):
        src = ("~~~python\nclass Cache:\n def __init__(self): self.ttl = 4\n"
               " def set(self): return self.ttl\n def get(self):\n  if now < expiry: return value\n~~~").replace("~~~",chr(96)*3)
        self.assertTrue(m.ttl_guard(src))
        self.assertFalse(m.ttl_guard(src.replace("<","<=")))
        self.assertFalse(m.ttl_guard(src.replace("return self.ttl","return self.default_ttail")))
        self.assertFalse(m.ttl_guard("prose only"))

    def test_built_in_routing(self):
        import wizza_muse_builtin as builtin
        t=m.tune
        target = t.GgufModelSpec(Path("main.gguf"),arch="muse-glimmer",name="Muse",
            embedding_length=4096,block_count=36,vocab_size=8192,context_length=262144,
            token_embd_gib=.3,total_gib=8,head_count_kv_per_layer=[4]*36,swa_mask=[False]*36)
        draft = t.GgufModelSpec(Path("draft.gguf"),arch="dflash",base_name="Muse",is_dflash_draft=True,
            embedding_length=4096,block_count=4,context_length=131072,selector_rank=8,selector_top_k=64,
            selector_prev=(8,8192),selector_next=(8,8192),draft_fc=(12288,4096),dense_types=(0,2,22),
            draft_layers=(2,10,14),draft_block_size=8,total_gib=1,head_count_kv_per_layer=[1]*4,swa_mask=[False]*4)
        policy=dict(muse_builtin_trial=True, family="muse-glimmer",
                    args=["-m","main.gguf","-ub","512","-np","1","--spec-type","ngram-mod"])
        import copy
        cases=0
        with patch.object(builtin,'resolve',return_value=ROOT/'draft.gguf'), \
             patch.object(t,'inspect_gguf_spec',side_effect=lambda p:target if p.name=='main.gguf' else draft):
            for sm in TARGETS:
                kv="f16" if sm<80 else "bf16"
                for mib in (6144,24576):
                    gpu=t.GpuDeviceInfo(2,'test',sm//10,sm%10,mib,mib-500)
                    r=SimpleNamespace(hardware=t.HardwareProfile(gpus=[gpu]),primary_gpu_index=2,
                                      multi_gpu_indices=[],enabled=True)
                    for quant in sorted(set(TYPES)|PLAIN):
                        target.dense_types=(quant,)
                        for ctx in (4096,32768,65536,131072,262144):
                            policy.update(max_context=ctx)
                            for flag,val in [("-c",str(ctx)),("-ctk",kv),("-ctv",kv)]:
                                m.put(policy["args"],flag,val)
                            before=copy.deepcopy(policy)
                            route=m.mixed_plan(policy,ROOT,r,print)
                            self.assertEqual(before,policy)
                            cases+=1
                            if ctx>draft.context_length or mib==6144:
                                self.assertIsNone(route)
                            else:
                                self.assertTrue(route['muse_mixed'])
                                for flag in ('-c','-m','-ctk','-ctv','-np'):
                                    self.assertEqual(m.get(route['args'],flag),m.get(policy['args'],flag))
                                self.assertEqual(m.get(route['args'],'-ctkd'),kv)
                                self.assertEqual(route['max_context'],ctx)
        print(cases,"synthetic built-in routes, fixed geometry")

    def test_corrupt_bundle(self):
        import wizza_muse_builtin as builtin
        with tempfile.TemporaryDirectory() as folder, patch.object(builtin, "BUNDLE", Path("bin") / "muse-dflash2-v1.gguf"):
            root=Path(folder)
            path=root/builtin.BUNDLE
            path.parent.mkdir()
            path.write_bytes(b"invalid")
            self.assertIsNone(builtin.resolve(root,None,lambda s:None))
            self.assertEqual(path.read_bytes(),b"invalid")



if __name__ == "__main__":
    unittest.main()
