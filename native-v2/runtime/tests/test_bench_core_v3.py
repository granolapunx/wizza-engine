"""Check benchmark invariants without touching a model or CUDA."""
import json
from pathlib import Path
import tempfile
import unittest
import bench_core_v3 as bench


class CoreBenchTests(unittest.TestCase):
    def test_json64_is_strict(self):
        rows = [dict(id=i, node="gpu-%02d"%i,
                     region=["us-east","eu-west","ap-south","us-west"][(i-1)%4],
                     vram_gb=[12,16,24,32][(i-1)%4], active=bool(i%2), latency_ms=3*i)
                for i in range(1,65)]
        answer = json.dumps(rows)
        self.assertEqual(bench.score(answer), 64)
        self.assertEqual(bench.score(answer.replace('"id": 1,','"id": 1, "id": 1,',1)), 0)
        self.assertEqual(bench.score(answer.replace("true","1",1)), 63)
        self.assertEqual(bench.score(json.dumps(rows[:-1])), 0)
        self.assertEqual(bench.score(json.dumps(rows+rows[:1])), 0)
        self.assertEqual(bench.score("prose "+answer), 0)

    def test_native_layout_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"flashnext"/"json64"
            folder.mkdir(parents=True)
            (root/"environment.json").write_text('{"flags":{}}')
            log = folder/"flashnext.log"
            log.write_text("Target KV FP16, 3072 MiB\nRAM experts=prefetch (40/48L, 27912 MiB) PLE=mmap\n"
                           "Expert workers: 14 threads\nexpert_slots=4517/4517 fixed=2331 elastic=2186\n")
            row = dict(task="json64", layout=bench.native_layout(log,{}))
            bench.match_layout(row,root,"flashnext")
            row["layout"]["ram"]="prefetch (43/48L, 30125 MiB) PLE=mmap"
            with self.assertRaisesRegex(ValueError,"changed .*ram"):
                bench.match_layout(row,root,"flashnext")
            log.write_text("")
            with self.assertRaisesRegex(ValueError,"Missing .*kv"):
                bench.match_layout(row,root,"flashnext")
            self.assertIsNone(bench.native_layout(log,{})["ram"])
            self.assertIn("manual mmap",bench.native_layout(log,{"WIZZA_Q4_RAM":"0"})["ram"])

    def test_headroom_boundary_and_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            sample = dict(device=1, free_bytes=512 << 20, total_bytes=12 << 30)
            samples = {}
            self.assertTrue(bench.check_headroom(p, samples, "loaded", 512, sample))
            changed = dict(sample, device=0)
            self.assertFalse(bench.check_headroom(p, samples, "finished", 512, changed))
            low = dict(sample, free_bytes=sample["free_bytes"] - 1)
            self.assertFalse(bench.check_headroom(p, {}, "loaded", 512, low))
            record = json.loads((p/"headroom.json").read_text())
            self.assertEqual(record["samples"]["loaded"], low)
            self.assertFalse(record["eligible"])
            self.assertIn("below 512", record["reason"])

    def test_headroom_no_driver(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            error = dict(error="no CUDA context")
            self.assertFalse(bench.check_headroom(p, {}, "loaded", 512, error))
            self.assertTrue(bench.check_headroom(p, {}, "loaded", 0, error))

    def test_fixture_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"requests.json"
            msg = [{"role":"user","content":"test"}]
            item = dict(messages=msg, task="Coding", temperature=.6,
                        messages_sha256=bench.digest(json.dumps(msg)))
            file.write_text(json.dumps([item]))
            self.assertEqual(bench.fixtures(file)["Coding"], item)
            file.write_text(json.dumps([item,item]))
            with self.assertRaises(ValueError):
                bench.fixtures(file)
            msg[0]["content"] += "!"
            file.write_text(json.dumps([item]))
            with self.assertRaises(ValueError):
                bench.fixtures(file)

    def test_overlapping_intervals_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"run.log"
            file.write_text("qsa=3ms\n")
            self.assertIsNone(bench.read_prefill_profile(file))
            file.write_text("[wizza] prefill profile: qsa=1.1ms bg_dma=4.5ms\n"
                            "[wizza] prefill profile: qsa=2.2ms bg_dma=3.5ms\n")
            self.assertEqual(bench.read_prefill_profile(file),{"qsa":3.3, "bg_dma":8.0})


if __name__=="__main__":
    unittest.main()
