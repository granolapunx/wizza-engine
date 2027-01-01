"""Native Qwen4 first-run regression tests. No production weights or GPU."""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for subdir in ("tools", "server", "native-v2/qwen4"):
    sys.path.insert(0, str(ROOT / subdir))
import qwen4_native_decoder as decoder
import wizza_autotune as tune
import wizza_builtin as bundle
import wizza_qwen4 as q4


class StartupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.library = self.root / "external" / "library"
        self.target = self.root / "test.gguf"
        self.target.touch()
        self.pack = self.root / "pack"
        tok = self.pack / "tokenizer"
        tok.mkdir(parents=True)
        for name in ("dense.bin", "index.txt"):
            (self.pack / name).touch()
        (tok / "tokenizer.json").write_text(json.dumps(dict(vocab_size=248320, pre="qwen4")))
        (tok / "vocab.json").write_bytes(b"{}")
        self.dest = self.library / "_shared" / q4.FAMILY
        self.draft = self.dest / q4.SHARED["dflash2_path"]
        self.opts = dict(qwen4_target=str(self.target), qwen4_native_ctx=262144)
        for change in (patch.object(tune._library, "library", return_value=self.library),
                       patch.object(q4, "VOCAB_SHA256", hashlib.sha256(b"{}").hexdigest()),
                       patch.dict(os.environ, WIZZA_QWEN4_DFLASH2="1", WIZZA_SPEC="8",
                                  WIZZA_AUTOPACK="0", WIZZA_Q4_PIPELINE="0")):
            change.start()
            self.addCleanup(change.stop)

    def archive(self):
        staging = self.root / "assets"
        profile = q4.shared_assets(self.root / "seed", bootstrap=True)["expert_profile"]
        config = b"cfg hidden 2048\ncfg vocab 248320\ncfg taps 19,23,27,31,35\ncfg block 8\n"
        contents = {
            "dflash2/dflash2-q4.pack": struct.pack("<4sII", b"DF2P", 1, len(config)) + config + b"test",
            "dflash2/config.json": b"{}",
            "draft_vocab.bin": struct.pack("<II", 0, 1),
            "expert-profile.bin": profile.read_bytes(),
        }
        for name, data in contents.items():
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        change = patch.object(bundle, "FILES", {
            name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in contents.items()
        })
        change.start()
        self.addCleanup(change.stop)
        return bundle.build(self.root, staging)

    def plan(self):
        gpu = tune.GpuDeviceInfo(0, "RTX 2060 SUPER", 7, 5, 8192, 7600)
        hw = tune.HardwareProfile(gpus=[gpu], ram_total_gib=15.9, logical_cores=12)
        cfg, report = tune._auto_tune_qwen4_native(
            self.opts, [], self.root, hw, [], [],
            model_spec=SimpleNamespace(block_count=41, nextn_predict_layers=1, context_length=262144))
        self.assertEqual(report.prefill_chunk, "auto:8192")
        self.assertEqual(cfg["block_count"], 40)
        self.assertTrue(Path(cfg["expert_profile"]).is_file())
        return cfg

    def capture(self, cfg):
        captured = {}
        class Captured(Exception):
            pass
        def record(layers, argc, argv, env, *rest):
            captured["args"] = [s.decode() for s in argv]
            captured["env"] = dict(s.decode().split("=", 1) for s in env if s)
            raise Captured()
        fake = SimpleNamespace(_infer_trunk_layers=lambda: 40, pack_dir=self.pack,
                               target_path=self.target, meta={}, _extra_env=cfg["env"],
                               lib=SimpleNamespace(q4_hc_available=lambda n: 1, q4_hc_open=record))
        with patch.object(decoder,"_gpu_vram_gib",return_value=8), \
             patch.object(decoder,"_host_ram_gib",return_value=15.9), \
             patch.object(decoder,"_shared_assets",return_value=self.dest), \
             patch.object(decoder,"_locate_ple_shard",return_value=self.target), \
             self.assertRaises(Captured):
            decoder.Qwen4Decoder._try_open_hypercore(
                fake, 262144, cfg["expert_profile"], cfg["dflash2_pack"], cfg["draft_vocab"],
                not cfg["disable_qwen_draft"], str(self.root), 0.)
        args = captured["args"]
        self.assertEqual(args[args.index("--native")+1], str(self.target))
        self.assertEqual(args[args.index("--prefill")+1], "auto:8192")
        self.assertEqual(args.count("--spec"), 1)
        return args, captured["env"]

    def direct(self, cfg):
        self.assertTrue(cfg["disable_qwen_draft"])
        self.assertIn("Direct",cfg["drafter_label"])
        args, env = self.capture(cfg)
        self.assertEqual(args[args.index("--spec")+1], "2")
        self.assertEqual(args[args.index("--suffix-draft")+1], "0")
        self.assertEqual(env["WIZZA_CHRONO_SUFFIX"], "0")
        for flag in ("--draft", "--draft-model", "--mtp-draft-vocab", "--lookup-chain"):
            self.assertNotIn(flag, args)

    def test_first_boot_and_second_boot(self):
        self.archive()
        cfg = self.plan()
        self.assertEqual(Path(cfg["dflash2_pack"]), self.draft)
        self.assertIn("DFlash2",cfg["drafter_label"])
        self.assertFalse((self.root / "models").exists())
        args, _ = self.capture(cfg)
        self.assertEqual(args[args.index("--spec")+1], "8")
        self.assertEqual(args[args.index("--draft")+1], "dflash2")
        with patch.object(bundle.zipfile, "ZipFile", side_effect=AssertionError("second extraction")):
            self.assertEqual(self.plan()["dflash2_pack"],str(self.draft))

    def test_missing_custom_draft_never_substitutes_stock(self):
        self.archive()
        self.opts["dflash2_pack"] = "sidecars/custom.pack"
        cfg = self.plan()
        self.assertEqual(cfg["dflash2_pack"], self.opts["dflash2_pack"])
        self.assertFalse(self.draft.exists())
        self.direct(cfg)

    def test_no_bundle(self):
        self.direct(self.plan())

    def test_bad_bundle(self):
        self.archive().write_bytes(b"truncated zip")
        cfg = self.plan()
        self.assertIn("restore",cfg["draft_reason"])
        self.assertFalse(self.draft.exists())
        self.direct(cfg)

    def test_disabled(self):
        self.archive()
        self.opts["disable_qwen_draft"] = True
        self.direct(self.plan())
        self.assertFalse(self.draft.exists())
        self.opts.clear()
        self.opts["qwen4_target"] = str(self.target)
        with patch.dict(os.environ, WIZZA_QWEN4_DFLASH2="off"):
            self.direct(self.plan())
            self.assertFalse(self.draft.exists())

    def test_wrong_vocab(self):
        self.archive()
        (self.pack / "tokenizer/vocab.json").write_text('{"other": 0}')
        self.direct(self.plan())

    def test_incomplete_pair(self):
        archive = self.archive()
        self.plan()
        archive.unlink()
        (self.dest / "draft_vocab.bin").unlink()
        self.direct(self.plan())


if __name__ == "__main__":
    unittest.main()
