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



class ControllerTests(unittest.TestCase):
    def test_window_bounds_warmup_and_changes(self):
        from draft_pacing import WindowPolicy
        p=WindowPolicy(8)
        for _ in range(160):
            a=p.choose()
            self.assertIn(a,(2,3,4,8))
            p.record(a,1,0.01 if a==3 else 0.021)
        self.assertGreater(p.choices[3],70)
        p.cache(10,100)
        self.assertAlmostEqual(p.pressure,.9)
        p.cache(110,200)
        self.assertLess(p.pressure,.9)
        self.assertFalse(WindowPolicy(3).choices)
        self.assertEqual(WindowPolicy(3).arms,[2,3])

    def test_model_time_and_backoff(self):
        from draft_pacing import WindowPolicy
        p=WindowPolicy(3)
        for _ in range(24):
            a=p.choose()
            p.record(a,0,.035)
            p.note_direct(.01)
        self.assertEqual(p.choose(),0)
        for _ in range(7):self.assertEqual(p.choose(),0)
        self.assertIn(p.choose(),(2,3))
        p.record(3,0,.01,True)
        self.assertEqual(p.cooldown,24)
        self.assertEqual(p.suffix_attempts,1)

    def test_full_match_has_no_ninth_row(self):
        from draft_pacing import WindowPolicy
        p=WindowPolicy(8)
        p.record(8,8,.02,committed=8)
        self.assertEqual(p.samples[8],[(8,.02)])

    def test_strict_ngram(self):
        from nemo_native_decoder import NemoSuffixLookup
        lookup=NemoSuffixLookup(min_match=9)
        prefix=list(range(10))
        lookup.seed(prefix+[12,13,14,15]+prefix)
        self.assertEqual(lookup.propose_after(9,4),[12,13,14,15])
        lookup.seed(prefix+[12,13,14,15]+[99,7,8,9])
        self.assertEqual(lookup.propose_after(9,4),[])
        lookup.seed(prefix+[12,13,14,15]+prefix+[80,81,82,83]+prefix)
        self.assertEqual(lookup.propose_after(9,4),[])
