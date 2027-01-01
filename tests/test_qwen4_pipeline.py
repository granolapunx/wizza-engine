"""Scheduling and state tests. Hardware topologies below are synthetic."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ("server","tools","native-v2/qwen4")]
import wizza_autotune as a
from qwen4_prefix import _pack,_unpack
from qwen4_native_decoder import Qwen4Decoder
from qwen4_batch import Request


class PolicyTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        target=self.root/"qa.gguf"
        target.touch()
        self.cfg=dict(engine_kind="qwen4_native",qwen4_target=str(target),
                      qwen4_native_ctx=131072,dflash2_pack="fixture.pack")
        self.hw=a.HardwareProfile(gpus=[
            a.GpuDeviceInfo(0,"A",8,6,8192,4096,uuid="GPU-1111aaaa"),
            a.GpuDeviceInfo(1,"B",8,9,24576,21504,uuid="GPU-2222bbbb")])
        env=patch.dict(os.environ,{"WIZZA_AUTOTUNE":"1","WIZZA_RUNTIME_HOST":"auto",
                                   "WIZZA_QWEN4_DFLASH2":"1","WIZZA_Q4_P2P":"auto"})
        env.start()
        os.environ.pop("CUDA_VISIBLE_DEVICES",None)
        self.addCleanup(env.stop)

    def tune(self,blocks=40,**kwargs):
        spec=SimpleNamespace(block_count=blocks,context_length=262144)
        with patch.object(a,"_has_native_qwen4",return_value=True):
            cfg,report=a.auto_tune_config(dict(self.cfg,**kwargs),self.root,
                hw=self.hw,model_spec=spec,use_calibration=False)
        self.assertEqual(cfg["max_context"],131072)
        self.assertEqual(cfg["family"],"flashnext" if blocks==48 else "qwen4")
        return cfg,report

    def test_pipeline_path_and_storage_policy(self):
        # Both shipped HyperCore geometries pass --kv int8. The pipeline
        # may instead report its adaptive KV policy when explicitly selected.
        for mode,library,kv in (("0","qwen4.dll","int8"),("1","qwen4-pipeline.dll","auto-int8")):
            with patch.dict(os.environ,{"WIZZA_Q4_PIPELINE":mode,"WIZZA_Q4_KV":"auto-int8"}):
                for layers in (40,48):
                    cfg,r=self.tune(layers,gpu=0)
                    self.assertTrue(cfg["exe"].endswith(library if os.name=="nt" else library.replace(".dll",".so")))
                    self.assertEqual(r.kv_mode,kv)

    def test_primary_by_free_bytes_and_pin(self):
        with patch.object(a.wizza_devices,"nvlink",return_value=False):
            for layers in (40,48):
                cfg,report=self.tune(layers)
                self.assertEqual(report.primary_gpu_index,1)
                self.assertEqual(cfg["host_gpu_uuid"],"GPU-2222bbbb")
                cfg,_=self.tune(layers,gpu=0)
                self.assertEqual(cfg["host_gpu_uuid"],"GPU-1111aaaa")

    def test_mask_survives_failed_probe_and_stale_plan(self):
        with patch.object(a.HardwareProfile,"visible_gpus",return_value=[]):
            cfg,report=self.tune(env={"CUDA_VISIBLE_DEVICES":"1,0"},host_gpu_uuid="GPU-stale")
        self.assertFalse(report.enabled)
        self.assertNotIn("host_gpu_uuid",cfg)
        self.assertEqual(cfg["host_gpu_mask"],"1,0")

    def test_mask_order(self):
        with patch.object(a.HardwareProfile,"visible_gpus",return_value=self.hw.gpus), \
             patch.object(a.wizza_devices,"nvlink",return_value=False):
            cfg,r=self.tune(env={"CUDA_VISIBLE_DEVICES":"0,1"})
            self.assertEqual(r.primary_gpu_index,0)
            self.assertEqual(cfg["host_gpu_mask"],"0,1")
            self.assertNotIn("host_gpu_uuid",cfg)

    def test_link_eligibility_is_not_activation(self):
        with patch.object(a.wizza_devices,"nvlink",return_value=True):
            cfg,_=self.tune(48)
            self.assertTrue(cfg["host_peer_probe"])
            self.assertEqual(cfg["host_gpu_uuid"],"GPU-2222bbbb,GPU-1111aaaa")
            cfg,_=self.tune(48,gpu=0)
            self.assertNotIn("host_peer_probe",cfg)
            cfg,_=self.tune(env={"WIZZA_Q4_P2P":"0"})
            self.assertNotIn("host_peer_probe",cfg)

    def test_disabled_and_direct(self):
        cfg,r=self.tune(auto_tune=False,env={"WIZZA_QWEN4_DFLASH2":"0"})
        self.assertFalse(r.enabled)
        self.assertTrue(cfg["disable_qwen_draft"])
        self.assertIsNone(cfg["dflash2_pack"])
        self.assertIn("Direct",r.drafter_label)
        self.assertNotIn("DFlash2",r.drafter_label)

    def test_architecture_independent(self):
        for cc in (75,80,86,87,89,90,100,101,103,120,121):
            self.hw.gpus=[a.GpuDeviceInfo(0,"unnamed",cc//10,cc%10,8192,6981,uuid="GPU-test")]
            for layers in (40,48):
                cfg,_=self.tune(layers)
                self.assertEqual(cfg["host_physical_gpu"],0)
                self.assertEqual(cfg["dflash2_pack"],"fixture.pack")


class StateTests(unittest.TestCase):
    def test_byte_exact(self):
        for a in (np.arange(256,dtype="<u2"),np.array([0,65535]*128,dtype="<u2")):
            b=a.tobytes()
            kind,body=_pack(b,True)
            self.assertEqual(_unpack(kind,body,len(b)),b)
            with self.assertRaises(ValueError):
                _unpack(kind,body[:-1],len(b))

    def test_lane_ownership_limits(self):
        obj=object.__new__(Qwen4Decoder)
        obj.handle=None
        obj.lib=SimpleNamespace()
        with self.assertRaisesRegex(RuntimeError,"pipeline"):
            list(obj.continuous([Request("a",[1])]))
        obj.lib.q4_lane_state=lambda *args:-1
        with self.assertRaisesRegex(RuntimeError,"initial expert"):
            list(obj.continuous([Request("b",[2])]))
        self.assertFalse(getattr(obj,"_multiplexing",False))

    def test_continuous_refill(self):
        obj=object.__new__(Qwen4Decoder)
        obj.handle=None
        obj.has_draft=False
        obj.max_draft=7
        obj.max_context=400
        obj._snap_tokens=[[],[]]
        obj.tok=SimpleNamespace(stop_ids={99})
        slots={}
        state=[0]
        def first(h,arr,n):
            state[0]=arr[0]
            return arr[0]
        def step(h,t):
            state[0]+=1
            return state[0]
        obj.lib=SimpleNamespace(q4_prefill=first,q4_step=step,q4_reset=lambda h:None,
            q4_prepare_sampling=lambda *a:0,
            q4_snap_save=lambda h,i:slots.update({i:state[0]}) or 0,
            q4_snap_restore=lambda h,i:state.__setitem__(0,slots[i]) or 0)
        def lane_state(h,i,save):
            return obj.lib.q4_snap_save(h,i) if save else obj.lib.q4_snap_restore(h,i)
        obj.lib.q4_lane_state=lane_state
        out=list(obj.continuous([Request("a",[1],{},8),Request("b",[21],{},2),
                                 Request("c",[41],{},3)],quantum=2))
        self.assertEqual([k for k,_,end in out if end],["b","c","a"])
        self.assertEqual([t for k,t,_ in out if k=="a" and t],list(range(1,9)))
        self.assertFalse(obj._multiplexing)

if __name__=="__main__":
    unittest.main()
