"""Verify exact batched prefill / speculative verification / rollback parity,
including across the SWA sliding-window boundary (pos > 2048) and adaptive CPU layer spill!
"""
import os
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "native-v2/muse"))

from muse_native_decoder import MuseDecoder

TARGET = ROOT / "models/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-Uncensored-IQ2_S.gguf"
DRAFT = ROOT / "bin/muse-dflash2-v1.gguf"
DLL_PATH = ROOT / "bin/muse-native-v2" / ("muse.dll" if (ROOT / "bin/muse-native-v2/muse.dll").is_file() else "probe.dll")


def main():
    print(f"[test_batches] Testing rollback, batch-vs-scalar parity, and SWA > 2048 boundary...", flush=True)
    dec = MuseDecoder(TARGET, context=8192, draft=DRAFT, dll_path=DLL_PATH)
    try:
        # 1. Short prompt: Direct greedy vs DFlash2 greedy across fixed windows 3, 7, 15
        prompt = "def fibonacci(n):\n    if n <= 1:\n        return n\n    "
        ids = dec.tok.encode(prompt, add_bos=True)

        dec.has_draft = False
        ref_toks = list(dec.tokens(ids, dict(temperature=0.0, seed=42), limit=48, ignore_eos=True))

        dec.has_draft = True
        for w in (3, 7, 15):
            dec.pacer.fixed = w
            got = list(dec.tokens(ids, dict(temperature=0.0, seed=42), limit=48, ignore_eos=True))
            assert got == ref_toks, f"Window {w} mismatch vs Direct!\n{got}\n{ref_toks}"
            print(f"  OK DFlash2 fixed window={w:2d}: 48/48 exact match | acc={dec.accepted}/{dec.offered}", flush=True)
        dec.pacer.fixed = None

        # 2. Long prompt crossing SWA=2048 ring boundary (2150 tokens -> tests SWA_RING=2112 rollback!)
        long_prompt = "Log sequence:\n" + "".join(f"entry {i}: status=ok code={i*7 % 97}\n" for i in range(210))
        long_ids = dec.tok.encode(long_prompt, add_bos=True)
        print(f"  Long SWA-boundary prompt: {len(long_ids)} tokens (> 2048)...", flush=True)
        assert len(long_ids) > 2048

        dec.has_draft = False
        long_ref = list(dec.tokens(long_ids, dict(temperature=0.0, seed=42), limit=32, ignore_eos=True))

        dec.has_draft = True
        long_df = list(dec.tokens(long_ids, dict(temperature=0.0, seed=42), limit=32, ignore_eos=True))
        assert long_df == long_ref, f"SWA > 2048 DFlash2 mismatch!\n{long_df}\n{long_ref}"
        print(f"  OK SWA > 2048 boundary ({len(long_ids)}t): 32/32 exact match | acc={dec.accepted}/{dec.offered}", flush=True)
    finally:
        dec.close()

    # 3. Adaptive CPU Layer Spill test (simulate 6/8 GB GPU by forcing 4 spilled layers!)
    print("[test_batches] Testing adaptive double-buffered CPU layer spill (4 layers spilled)...", flush=True)
    os.environ["WIZZA_MUSE_SPILL_LAYERS"] = "4"
    try:
        dec_sp = MuseDecoder(TARGET, context=4096, draft=None, dll_path=DLL_PATH)
        try:
            assert dec_sp.spilled_layers == 4 and dec_sp.resident_layers == 48
            sp_toks = list(dec_sp.tokens(ids, dict(temperature=0.0, seed=42), limit=48, ignore_eos=True))
            assert sp_toks == ref_toks, f"Spilled layers mismatch!\n{sp_toks}\n{ref_toks}"
            print(f"  OK CPU layer spill (48 GPU + 4 async-streamed CPU): 48/48 BIT-EXACT match!", flush=True)
        finally:
            dec_sp.close()
    finally:
        os.environ.pop("WIZZA_MUSE_SPILL_LAYERS", None)

    print("\nALL BATCH / ROLLBACK / SWA-BOUNDARY / CPU-SPILL PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()
