"""Core v4 Chrono-Suffix N-gram lookup drafter verification."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "native-v2/qwen4"))
from qwen4_native_decoder import VerifiedLookup


class LookupTests(unittest.TestCase):
    def setUp(self):
        VerifiedLookup._chrono_ids.clear()
        VerifiedLookup._chrono_tri.clear()

    def history(self, tokens):
        index = VerifiedLookup()
        for tok in tokens:
            index.append(tok)
        return index

    def test_exact_longest_suffix_match(self):
        seq = list(range(12))
        index = self.history(seq * 2 + seq[:5])
        self.assertEqual(list(index.candidate(7)), seq[5:])
        self.assertEqual(list(index.candidate(4)), seq[5:9])
        self.assertFalse(index.candidate(1))
        # Single prior occurrence matches >= 4-token suffix (prompt-copy / edit speedup)
        self.assertEqual(list(self.history(seq + seq[:5]).candidate(7)), seq[5:])

    def test_pause_backoff_and_recovery(self):
        seq = list(range(12))
        index = self.history(seq + seq[:5])
        self.assertEqual(list(index.candidate(7)), seq[5:])
        # Complete rejection backs off for 6 steps, then recovers
        index.result(0, 5)
        for _ in range(6):
            self.assertFalse(index.candidate(7))
        self.assertEqual(list(index.candidate(7)), seq[5:])

    def test_chrono_archive_and_propose_after_chaining(self):
        seq = list(range(100, 120))
        turn1 = self.history(seq)
        turn1.archive()
        turn2 = self.history(seq[:5])
        self.assertEqual(list(turn2.candidate(7)), seq[5:12])
        # propose_after chains onto a partial draft prefix
        turn3 = self.history(seq + seq[:3])
        self.assertEqual(list(turn3.propose_after(seq[3:5], 5)), seq[5:10])

    def test_no_degenerate_or_empty_match(self):
        self.assertFalse(self.history([1] * 100).candidate(7))
        self.assertFalse(VerifiedLookup().candidate(7))
