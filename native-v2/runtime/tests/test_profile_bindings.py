"""Check optional Qwen statistics without loading a GPU or a plugin."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from wizza_execution import Execution


class ProfileBindings(TestCase):
    def test_profile_handle_type(self):
        for family in (3, 4):
            for hypercore in (True, False):
                with self.subTest(family=family, hypercore=hypercore):
                    read = Mock(return_value=0)
                    plugin = SimpleNamespace(_handle=1, q4_profile_read=read)
                    decoder = SimpleNamespace(lib=plugin, exec_lib=plugin, exec_ctx=42, _hc_active=hypercore)
                    core = SimpleNamespace(wz_bind_plugin=Mock(return_value=1), wz_begin=Mock(return_value=0),
                                           wz_end=Mock(return_value=0), wz_detach=Mock(return_value=0))
                    with patch('wizza_execution.c.CDLL', return_value=core):
                        run = Execution(decoder, family)
                        run.begin()
                        result = run.end()
                        run.close()
                    self.assertEqual(read.call_count, 0 if hypercore else 2)
                    self.assertEqual('routing' in result, not hypercore)
                    self.assertEqual(decoder.exec_ctx, 42)


if __name__ == '__main__':
    main()
