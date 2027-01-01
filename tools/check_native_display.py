"""Exercise console and telemetry paths without loading a GPU model."""
from collections import deque
from contextlib import redirect_stdout, redirect_stderr
from io import BytesIO, StringIO
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import wizza_native_display as display
from wizza_server import _WizzaConsoleStream
from wizza_model_logger import get_model_logger


class NativeDisplayTest(unittest.TestCase):
    def setUp(self):
        display._EVENTS.clear()
        self.addCleanup(display._EVENTS.clear)

    def test_request_and_log_file(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = StringIO()
            with redirect_stdout(_WizzaConsoleStream(raw, True)):
                display.request_start(dict(gen=4, prompt_total=1024, max_tokens=60000), True)
                logger = get_model_logger('muse', log_dir=directory)
                logger.request_summary(gen=4, finish='stop', prompt_tokens=1024,
                    reused_tokens=200, output_tokens=50, decode_tok_s=60.25,
                    prefill_tok_s=701, ttft_ms=35, duration_s=0.88, draft_accepted=30,
                    draft_offered=40, extra=dict(expert_cache_hits=7, expert_cache_lookups=10))
            self.assertIn('request_done', logger.path.read_text(encoding='utf8'))
            events = display.recent()
            self.assertEqual([e['tag'] for e in events], ['REQ', 'DONE', 'DRAFT'])
            self.assertIn('60,000', events[0]['message'])
            self.assertIn('75.0%', events[-1]['message'])
            self.assertIn('70.0% hit', events[-1]['message'])
            self.assertIn('\x1b[', raw.getvalue())
            self.assertNotIn('\x1b', str(events))

    def test_worker_forwarding(self):
        raw = StringIO()
        console = _WizzaConsoleStream(raw, False)
        with redirect_stdout(console), redirect_stderr(console):
            display.forward_worker(BytesIO(
                b'[nemo-native] permanent expert layout 150 slots, 160 MiB\r\n'
                b'[wizza] 12:21:34  READY   loaded\r\nprivate diagnostics\r\n'))
            display.tune_summary('DFlash2', dict(window=8, confidence=True, source='cached',
                rates={'0': 45.1, 'confidence8': 65.5, '8': 32.4}))
        events = display.recent()
        self.assertEqual([e['tag'] for e in events], ['CACHE', 'READY', 'TUNE'])
        self.assertEqual(events[1]['message'], 'loaded')
        self.assertIn('DFlash2 65.5 tok/s', events[-1]['message'])
        self.assertNotIn('private diagnostics', str(events))
        self.assertIn('private diagnostics', raw.getvalue())
        self.assertNotIn('\x1b', raw.getvalue())
        self.assertNotIn('\r', raw.getvalue())

    def test_session_peaks_and_recent_median(self):
        stats, history = {}, deque(maxlen=3)
        for rate in [85, 0, 10, 30]:
            display.record_request(stats, history, {"decode_tok_s":rate}, 2*rate)
        self.assertEqual(stats["peak_decode_tok_s"], 85)
        self.assertEqual(stats["peak_prefill_tok_s"], 170)
        self.assertEqual(stats["median_decode_tok_s"], 20)

    def test_limit(self):
        for i in range(103):
            display.observe(f'[wizza] 00:01:02  CACHE   {i}')
        self.assertEqual(len(display.recent()), 96)
        self.assertEqual(display.recent()[0]['message'], '7')


if __name__ == '__main__':
    unittest.main()
