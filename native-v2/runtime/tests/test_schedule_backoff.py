"""Proof that high acceptance postpones a probe without disabling adaptation."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import os

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "qwen4"))
from qwen4_native_decoder import DecodeRace


class TestProbe(unittest.TestCase):
    @patch.dict(os.environ, WIZZA_Q4_PROBE_BACKOFF="1")
    def test_high_then_low(self):
        scheduler = DecodeRace(7)
        while scheduler.stage == "calibration":
            scheduler.record(scheduler.width, .01)
        for _ in range(60):
            scheduler.record(7, .01)
        self.assertEqual(scheduler.policy, 7)
        for _ in range(6):
            scheduler.record(0, .01)
        self.assertEqual(scheduler.stage, "probe")

    @patch.dict(os.environ, WIZZA_Q4_PROBE_BACKOFF="1")
    def test_stable_still_rechecks(self):
        scheduler = DecodeRace(7)
        while scheduler.stage == "calibration":
            scheduler.record(scheduler.width, .01)
        for _ in range(192):
            scheduler.record(7, .01)
        self.assertEqual(scheduler.stage, "probe")


if __name__ == "__main__":
    unittest.main()
