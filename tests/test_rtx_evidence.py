"""CPU-only regression tests for the RTX evidence tools."""
import importlib.util
import json
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    imported = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(imported)
    return imported


images = module(ROOT / "native-v2/runtime/tests/check_rtx_images.py")
records = module(ROOT / "tools/check_rtx_json.py")
report = module(ROOT / "tools/report_rtx_seven.py")


with patch.object(sys, "path", [str(ROOT/"tools"), *sys.path]):
    site_report = module(ROOT / "tools/report_rtx_site.py")


class WebsiteCases(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(read=1, output=10, prefillMs=1, decodeMs=10, reused=0) for _ in range(7)]
        self.rows[-1].update(read=64, output=600, prefillMs=14, decodeMs=90)

    def test_native_time_weighting(self):
        result = site_report.summarize("sample","qwen4",self.rows)
        self.assertEqual(result["pooled_prefill"],3500)
        self.assertEqual(result["pooled_decode"],4400)
        self.assertNotEqual(result["mean_decode"],result["pooled_decode"])

    def test_incomplete_and_invalid(self):
        for bad in (self.rows[:-1], [*self.rows[:6],dict(self.rows[-1],reused=1)],
                    [*self.rows[:6],dict(self.rows[-1],decodeMs=float("nan"))]):
            with self.assertRaises(ValueError):
                site_report.summarize("sample","flashnext",bad)

    def test_structure_does_not_execute(self):
        fence = chr(96)*3
        response = fence+"python\nraise RuntimeError()\nclass LRUCache:\n"
        response += "".join(f" def {method}(self): pass\n" for method in ("put","get","delete","stats"))
        self.assertIn("unclosed",site_report.inspect_output(1,response))
        self.assertIn("parsed",site_report.inspect_output(1,response+fence))
        self.assertEqual("list items 2",site_report.inspect_output(7,"- hidden</think>- first\n* second"))


class EvidenceTests(unittest.TestCase):
    def test_required_arch_and_ptx(self):
        with patch.object(images.subprocess, "run") as run:
            def result(argv, **_):
                class Response:
                    stdout = ("ELF file 1: a.1.sm_75.cubin\nELF file 2: a.2.sm_120.cubin\n"
                              if argv[1] == "--list-elf" else "PTX file 1: a.1.sm_120.ptx\n")
                return Response()
            run.side_effect = result
            path = Path("a.so")
            self.assertEqual(images.inspect(path, [75, 120])["ptx"], {120: 1})
            with self.assertRaises(ValueError):
                images.inspect(path, [75, 86, 120])
            with self.assertRaises(ValueError):
                images.inspect(path, [75])

    def test_json_answer(self):
        rows = [dict(id=i+1, node=f"gpu-{i+1:02d}",
                     region=["us-east", "eu-west", "ap-south", "us-west"][i%4],
                     vram_gb=[12, 16, 24, 32][i%4], active=i%2 == 0,
                     latency_ms=(i+1)*3) for i in range(64)]
        text = json.dumps(rows)
        for prefix in ("", "analysis</think>", "[THINK]analysis[/THINK]"):
            self.assertEqual(records.validate(prefix + text), 64)
        for broken in [text[:-1], "[THINK]" + text, text + " trailing",
                       text.replace("true", "1", 1),
                       text.replace('"id": 1,', '"id": 1, "id": 1,', 1)]:
            with self.assertRaises(ValueError):
                records.validate(broken)

    def test_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = dict(case=1, input=100, input_sha="a", cap=8, tokens=5, output_sha="b",
                       first=1., wall=3., prompt_ms=1000, decode_ms=2000,
                       prefill=100, decode=2, options={"seed": 42}, accepted=1, offered=1, reuse=0)
            for label in ("a", "b"):
                (root/label/"qwen4").mkdir(parents=True)
            with patch.object(report, "TASKS", ("one",)):
                (root/"a/qwen4/1.json").write_text(json.dumps(row))
                match = {}
                report.load(root, "qwen4", ["a"], match)
                for changes in [dict(input_sha="x"), dict(reuse=1), dict(cap=4), dict(options={}),
                                dict(decode=3), dict(prefill=float("inf"))]:
                    (root/"b/qwen4/1.json").write_text(json.dumps({**row, **changes}))
                    with self.assertRaises(ValueError):
                        report.load(root, "qwen4", ["b"], match)


if __name__ == "__main__":
    unittest.main()

