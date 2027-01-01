"""Validate Muse tree leaves and the next target step against straight verification."""
import argparse
import ctypes as ct
from pathlib import Path

import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from muse_native_decoder import DensePolicy, MuseDecoder


def check_tiles():
    for tokens in ([], list(range(201000, 202048)), list(range(50000, 202048, 40))):
        tiles = DensePolicy.tiles(tokens, 202048)
        assert tiles.shape == (2048,) and tiles.dtype == np.int32
        assert np.all(np.diff(tiles) > 0) and 0 <= tiles[0] <= tiles[-1] < 202048 // 32
        if tokens:
            assert tokens[-1] // 32 in tiles
    for spilled, length in ((True, 20), (False, 16384)):
        policy = DensePolicy("auto", True, spilled, length)
        assert policy.plan(3, length) == 0
    policy = DensePolicy("auto", True, False, 100)
    for _ in range(32):
        policy.active = policy.plan(3, 100)
        policy.observe(3, 2, .010 if policy.active == 2 else .014)
    assert policy.plan(3, 100) == 2
    assert policy.plan(3, 8192) == 0 and policy.plan(7, 100) == 0


def check_gpu(d, kv):
    p, lib = d.p, d.lib

    def run(tokens, tree=False):
        n = len(tokens)
        if tree:
            d.check(lib.ms_dense_verify(p, 1, 0))
        logits = np.empty((n, d.n_vocab), np.float32)
        d.check(lib.ms_batch(p, (ct.c_int*n)(*tokens), n, 1, None, logits.ctypes.data))
        assert np.isfinite(logits).all()
        return logits

    for pos in (65, 4093):
        d.check(lib.ms_reset(p))
        for start in range(0, pos, d.max_batch):
            n = min(d.max_batch, pos-start)
            d.check(lib.ms_batch(p, (ct.c_int*n)(*range(100, 100+n)), n, 0, None, None))
        d.check(lib.ms_snapshot(p, 0))
        trunk = [37, 1013, 999, 123, 24, 298, 500, 501]
        for width in (8, 16):
            verify_width(d, kv, pos, width, run, trunk)


def verify_width(d, kv, pos, width, run, trunk):
    lib, p = d.lib, d.p
    tokens = trunk + list(range(700, 700 + width-8))
    for slot, depth in enumerate(DensePolicy.depths[:width-4], 4):
        assert d.check(lib.ms_restore(p, 0)) == pos
        branch = run(tokens, True)[slot]
        d.check(lib.ms_dense_leaf(p, slot))
        d.check(lib.ms_commit(p, depth+1))
        next_branch = run([127, 234, 1015, 317])
        assert d.check(lib.ms_restore(p, 0)) == pos
        straight = run(trunk[:depth]+[tokens[slot]]+[19]*(3-depth))[depth]
        d.check(lib.ms_commit(p, depth+1))
        next_straight = run([127, 234, 1015, 317])
        np.testing.assert_array_equal(branch, straight)
        np.testing.assert_array_equal(next_branch, next_straight)
        print("OK", kv, pos, width, slot, depth, d.max_batch, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path)
    parser.add_argument("--draft", type=Path, default=Path("bin/muse-dflash2-v1.gguf"))
    parser.add_argument("--dll", type=Path)
    args = parser.parse_args()
    check_tiles()
    if args.model:
        for kv in ("q8", "f16"):
            dec = MuseDecoder(args.model, context=8192, draft=args.draft, dll_path=args.dll,
                              extra_env={"WIZZA_MUSE_KV": kv})
            try:
                assert dec.has_draft and dec.dense_api
                assert dec.kv_mode == ("q8_0" if kv == "q8" else "f16"), dec.kv_mode
                check_gpu(dec, kv)
            finally:
                dec.close()
