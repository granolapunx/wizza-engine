"""Host policy tests. No GGUF, desktop or GPU needed."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'native-v2/qwen4'))
from qwen4_native_decoder import _acceptance, _draw_proposals, DecodeRace, Qwen4Decoder, _sample_from_logits


class TestNativeScheduling(unittest.TestCase):
    def test_exact_residual_mass(self):
        for q in [{9:1.}, {1:1.}, {1:.1, 2:.45, 8:.45}, {1:.2, 2:.3, 3:.5}]:
            ids = np.array([1,2,3])
            p = np.array([.2,.3,.5])
            out = np.zeros(3)
            for tok, mass in q.items():
                a, r = _acceptance(ids, p, tok, q)
                out[ids==tok] += mass*a
                if a < 1:
                    out += mass*(1-a)*r/r.sum()
            np.testing.assert_allclose(out, p, atol=1e-14)
        t, law = _draw_proposals(np.array([[1,1,3]]), np.zeros((1,3)), .6, np.random.default_rng(42))[0]
        self.assertAlmostEqual(law[1], 2/3)
        self.assertIn(t, law)

    def test_winner_depends_on_committed_rate(self):
        for winner in (0, 2, 4, 7):
            race = DecodeRace(7)
            for _ in range(24):
                width = race.width
                race.record(width, (1 + width) / (100 if width == winner else 50))
            self.assertEqual(race.width, winner)
            self.assertEqual(race.stage, 'settled')

    def test_short_confident_prefix_races_full_width(self):
        for winner in ("confidence", 7, 0):
            race = DecodeRace(7, adaptive=True)
            for _ in range(30):
                kept = 2 if race.policy == "confidence" else race.width
                race.record(kept, (kept + 1) / (110 if race.policy == winner else 55))
            self.assertEqual(race.policy, winner)
            self.assertEqual(race.width, 7 if winner == "confidence" else winner)
            self.assertEqual(race.stage, "settled")

    def test_resume_only_compatible_settled_timings(self):
        original = DecodeRace(7, adaptive=True)
        original.record(1, .2)
        new = DecodeRace(7, adaptive=True, previous=original)
        self.assertEqual(new.rounds, 0)
        self.assertEqual(new.stage, "calibration")
        for _ in range(36):
            original.record(original.width, (original.width+1) / (110 if original.policy==4 else 40))
        new = DecodeRace(7, adaptive=True, previous=original)
        self.assertEqual((new.policy, new.stage), (4, "settled"))
        self.assertEqual(new.committed, 0)
        self.assertIsNot(original.samples, new.samples)
        self.assertEqual(DecodeRace(7, True, True, original).stage, "calibration")

    def test_slow_probe_releases_after_three_windows(self):
        race = DecodeRace(7, True)
        for _ in range(6):
            race.record(4, .05)
        for _ in range(3):
            race.record(0, .04)
        self.assertEqual(race.samples[0], 25.)
        self.assertEqual(race.policy, 2)

    def test_direct_rechecks_on_workload_shift(self):
        race = DecodeRace(7)
        for _ in range(24):
            race.record(0, 0.01 if not race.width else 0.04)
        self.assertEqual(race.width, 0)
        for _ in range(420):
            race.record(race.width, 0.01)
        self.assertGreater(race.width, 0)

    def test_unbounded_vocabulary_and_frequency(self):
        class All:
            def choice(self, n, p):
                assert n == 2048 and len(p) == n
                return 0
        _sample_from_logits(np.zeros(2048, dtype=np.float32), temperature=1, top_k=0, rng=All())
        x = np.array([2., 1.], dtype=np.float32)
        self.assertEqual(_sample_from_logits(x, seen_counts={0: 3}, frequency_penalty=.5), 1)
        np.testing.assert_array_equal(x, [2., 1.])

    def test_stop_inside_accepted_window_never_commits_hidden_suffix(self):
        commits = []
        def propose(handle, token, width, out):
            out[:3] = [17, 99, 23]
            return 3
        def verify(handle, rows, count, out):
            out[:4] = [17, 99, 23, 91]
            return 4
        obj = Qwen4Decoder.__new__(Qwen4Decoder)
        obj.handle = None
        obj.lib = SimpleNamespace(q4_reset=lambda h: None, q4_prefill=lambda *a: 11,
                                  q4_draft_propose=propose, q4_step_verify=verify,
                                  q4_verify_commit=lambda h, n: commits.append(n) or 0)
        obj.tok = SimpleNamespace(stop_ids={99})
        obj._snap_tokens = [[], []]
        obj.max_context = 1024
        obj.has_draft = True
        obj.max_draft = 7
        self.assertEqual(list(obj.tokens([1, 2, 3], {}, None)), [11, 17])
        self.assertEqual(commits, [2])
        self.assertEqual(obj.window_stats()["tokens_per_verify"], 2)
        self.assertGreaterEqual(obj.window_stats()["target_verify_ms"], 0)
        self.assertEqual((obj.accepted, obj.offered, obj.finish), (1, 3, "stop"))

    def test_context_boundary_and_user_limit(self):
        obj = Qwen4Decoder.__new__(Qwen4Decoder)
        obj.handle = None
        obj.lib = SimpleNamespace(q4_reset=lambda h:None, q4_prefill=lambda *a:11, q4_step=lambda *a:11)
        obj.tok = SimpleNamespace(stop_ids=set())
        obj._snap_tokens = [[], []]
        obj.max_context = 1030
        obj.has_draft = False
        obj.max_draft = 7
        for cap, count in [(None,1027), (3,3), (2048,1027)]:
            self.assertEqual(list(obj.tokens([1,2,3], {}, cap)), [11]*count)
            self.assertEqual(obj.finish, "length")
            self.assertIsNone(obj.window_stats()["target_verify_ms"])
            self.assertEqual(obj.active_width, 0)


if __name__ == '__main__':
    unittest.main()
