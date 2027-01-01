"""Confidence pacing decisions are request-local and bounded."""
import unittest
from draft_pacing import DraftPacer


class Pacing(unittest.TestCase):
    def test_empty_drafts_back_off_then_retry(self):
        p = DraftPacer()
        for delay in (4, 8, 16, 16):
            for i in range(6):
                self.assertTrue(p.allow())
                p.observe(0, 0)
            for i in range(delay):
                self.assertFalse(p.allow())
            self.assertTrue(p.allow())
        self.assertEqual(p.paused, 44)
        self.assertEqual(DraftPacer().paused, 0)

    def test_recovery(self):
        p = DraftPacer()
        for i in range(6):
            p.observe(3, 0)
        for i in range(4):
            self.assertFalse(p.allow())
        for i in range(6):
            self.assertTrue(p.allow())
            p.observe(3, 2)
        self.assertEqual(p.backoffs, 0)
        self.assertEqual(p.paused, 4)

    def test_sparse_success(self):
        p = DraftPacer()
        for i in range(6):
            p.observe(1, int(i % 3 == 0))
        self.assertFalse(p.allow())

