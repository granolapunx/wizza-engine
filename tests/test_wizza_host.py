"""Host policy and IPC tests, including cleanup without a physical GPU."""
import sys
from pathlib import Path
from types import SimpleNamespace
import queue
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
from wizza_host_policy import select_device, Throughput, VerifyTuner
from wizza_runtime_client import RuntimeClient
from wizza_engine import EngineError
from wizza_server import _output_limit


class HostTests(unittest.TestCase):
    def test_context(self):
        self.assertEqual(_output_limit(131072, None), 131072)
        self.assertEqual(_output_limit(131072, "105000"), 105000)
        self.assertEqual(_output_limit(131072, 3), 3)

    def test_topology(self):
        for sm in [75,80,86,87,89,90,100,101,103,120,121]:
            a, b = (SimpleNamespace(cc=sm, index=i, vram_free_mib=mem,
                                    vram_total_mib=16384, pcie_width=8) for i,mem in [(1,4096),(0,8192)])
            self.assertIs(select_device([a,b], True), a)
            self.assertIs(select_device([a,b], False), b)
            self.assertIs(select_device([a,b], False, 1), a)
            self.assertIsNone(select_device([a,b], False, 7))
        self.assertIsNone(select_device([], True))

    def test_pooled(self):
        t = Throughput()
        t.observe(dict(last_decode_tokens=101, last_decode_tok_s=100))
        t.observe(dict(last_decode_tokens=1, last_decode_tok_s=0))
        p = t.observe(dict(last_decode_tokens=11, last_decode_tok_s=10))
        self.assertEqual(p["pooled_decode"], 55)
        self.assertIsNone(p["acceptance"])

    def test_measured_verify(self):
        for elapsed,expected in [(.8,3),(.99,7),(2,7)]:
            t = VerifyTuner(7)
            for i in range(10):
                t.record(i%2+1, 1)
            self.assertEqual(t.width,3)
            for i in range(6):
                t.record(i%2+1,elapsed)
            self.assertEqual(t.width,expected)
        for accepted in (0,4):
            t = VerifyTuner(7)
            for _ in range(18):
                t.record(accepted,1)
            self.assertEqual(t.width,7)

    def client(self, packets):
        client = RuntimeClient(dict(engine_kind="nemo_native",max_context=65536), ROOT/"logs"/"nemo.log")
        client.loaded=True
        client.events=queue.Queue()
        for event in packets:
            client.events.put(event)
        client.sent=[]
        client._send=client.sent.append
        return client

    def test_disconnect(self):
        c=self.client([("content","first"), ("content","discard"), ("end",None),
                       ("content","next"), ("end",None)])
        gen=c.chat_stream([],max_tokens=52000)
        self.assertEqual(next(gen),("content","first"))
        gen.close()
        self.assertEqual(c.sent[0][1]["max_tokens"],52000)
        self.assertEqual(c.sent[1][0],"cancel")
        self.assertEqual(list(c.chat_stream([])),[("content","next")])

    def test_no_replay(self):
        c=self.client([("exit",17)])
        with patch.object(c,"_send",side_effect=[None,EngineError("offline")]) as send:
            with self.assertRaisesRegex(EngineError,"not replayed"):
                list(c.chat_stream([]))
            self.assertEqual([e.args[0][0] for e in send.call_args_list],["generate","cancel"])

    def test_remote_error(self):
        c=self.client([("error",dict(message="bad input",status=400,type="invalid_request",code="input")),
                       ("end",None)])
        with self.assertRaises(EngineError) as e:
            list(c.chat_stream([]))
        self.assertEqual(e.exception.status_code,400)

    def test_host_guard(self):
        import os, tempfile, json
        from wizza_host_policy import use_host
        with tempfile.TemporaryDirectory() as tmp, patch("wizza_host_policy.calibration_key",return_value="case"), patch.dict(os.environ, {"WIZZA_RUNTIME_HOST":"auto"}):
            c=dict(host_visible_candidates=1,host_device_id=["card"])
            root=Path(tmp)
            p=root/"cache/host-ab/case.json"
            p.parent.mkdir(parents=True)
            t=dict(equal=True,count=16,host_decode=99,base_decode=100,host_seconds=11,base_seconds=10)
            p.write_text(json.dumps(dict(trials=[t,t])))
            self.assertFalse(use_host(c,root))
            self.assertTrue(use_host(dict(c,host_gpu_mask="0"),root))
            p.write_text(json.dumps(dict(trials=[t,dict(t,host_decode=101)])))
            self.assertTrue(use_host(c,root))
            p.write_text("invalid")
            self.assertTrue(use_host(c,root))
