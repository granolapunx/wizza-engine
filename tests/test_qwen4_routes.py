"""Regression tests for independent Qwen/Flash native paths."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "native-v2/qwen4"))
import qwen4_routes as routes
import qwen4_native_decoder as decoder


class Profiles(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.path = self.root / "learned.strp"

    def test_geometry_rank_and_age(self):
        for l,e in ((40,256),(48,512)):
            hist = [1] * (l * e)
            hist[-1] = 100
            self.assertTrue(routes.save(self.path,l,e,hist))
            self.assertEqual(routes.load(self.path,l,e),tuple(hist))
            rank = self.path.read_bytes()[24:28]
            self.assertEqual(rank, routes.struct.pack("<HH",l-1,e-1))
            routes.save(self.path,l,e,hist)
            self.assertEqual(routes.load(self.path)[-1],187)
            with self.assertRaises(ValueError):
                routes.load(self.path,l+1,e)

    def test_bad_rank_or_partial_payload(self):
        hist = [1] * 10240
        routes.save(self.path,40,256,hist)
        data = self.path.read_bytes()
        for bad in (data[:-1],data+b"x",data[:28]+data[24:28]+data[32:],
                    data[:24]+bytes.fromhex("ffffffff")+data[28:]):
            self.path.write_bytes(bad)
            with self.assertRaises(ValueError):
                routes.load(self.path)
            self.assertFalse(routes.save(self.path,40,256,[0]*10240))
            self.assertEqual(self.path.read_bytes(),bad)

    def test_identity(self):
        g = self.root / "model.gguf"
        index = self.root / "index.txt"
        for p in (g,index,self.root/"dense.bin"):
            p.touch()
        path = routes.cache_name(self.root,g,self.root)
        index.write_bytes(b"new")
        self.assertNotEqual(path,routes.cache_name(self.root,g,self.root))

    def test_default_library_unchanged(self):
        with patch.dict(os.environ,{"WIZZA_Q4_PIPELINE":"0"}):
            self.assertEqual(decoder.native_library_path().stem,"qwen4")


if __name__=="__main__":
    unittest.main()
