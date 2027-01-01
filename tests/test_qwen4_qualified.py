import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from wizza_autotune import select_qwen_pipeline, _QWEN4_NATIVE_REL


class QualifiedQwen(unittest.TestCase):
    def test_local_qualification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {"engine_kind": "qwen4_native", "family": "qwen4", "exe": "regular"}
            plugin = root / _QWEN4_NATIVE_REL.with_name("qwen4-pipeline" + _QWEN4_NATIVE_REL.suffix)
            plugin.parent.mkdir(parents=True)
            plugin.write_bytes(b"build-a")
            self.assertFalse(select_qwen_pipeline(cfg, root, {}))
            marker = plugin.with_suffix(plugin.suffix + ".qwen4.sha256")
            marker.write_text(hashlib.sha256(plugin.read_bytes()).hexdigest(), "ascii")
            for fam in ("flashnext", "muse-glimmer", "nemochonk"):
                self.assertFalse(select_qwen_pipeline(dict(cfg, family=fam), root, {}))
            for env in ({"WIZZA_Q4_PIPELINE":"0"}, {"WIZZA_Q4_KV":"int8"}):
                self.assertFalse(select_qwen_pipeline(cfg, root, env))
            self.assertEqual(cfg["exe"], "regular")
            env = {}
            self.assertTrue(select_qwen_pipeline(cfg, root, env))
            self.assertEqual(env["WIZZA_Q4_PIPELINE"], "1")
            self.assertEqual(root / cfg["exe"], plugin)
            plugin.write_bytes(b"build-b")
            self.assertFalse(select_qwen_pipeline(cfg, root, {}))
