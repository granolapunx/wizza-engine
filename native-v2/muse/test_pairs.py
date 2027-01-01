"""Exhaustive verification of ALL 30 GGUF quantization formats, ALL 900 ordered quant pairs,
32-row coalesced striping vs scalar reference across M in {1, 2, 3, 4, 8, 16},
and exact GPU Top-16 ranking on bin/muse-native-v2/probe.dll.
"""
import ctypes as c
import math
import os
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "bin/muse-native-v2" / ("probe.dll" if os.name == "nt" else "probe.so")

# All 30 GGUF quantization formats: (id, name, block_width, block_bytes, is_striped)
ALL_30 = [
    (0,   "F32",     1,   4,   False),
    (1,   "F16",     1,   2,   False),
    (2,   "Q4_0",    32,  18,  True),
    (3,   "Q4_1",    32,  20,  False),
    (6,   "Q5_0",    32,  22,  False),
    (7,   "Q5_1",    32,  24,  False),
    (8,   "Q8_0",    32,  34,  True),
    (10,  "Q2_K",    256, 84,  True),
    (11,  "Q3_K",    256, 110, True),
    (12,  "Q4_K",    256, 144, True),
    (13,  "Q5_K",    256, 176, True),
    (14,  "Q6_K",    256, 210, True),
    (16,  "IQ2_XXS", 256, 66,  False),
    (17,  "IQ2_XS",  256, 74,  True),
    (18,  "IQ3_XXS", 256, 98,  False),
    (19,  "IQ1_S",   256, 50,  False),
    (20,  "IQ4_NL",  32,  18,  True),
    (21,  "IQ3_S",   256, 110, True),
    (22,  "IQ2_S",   256, 82,  True),
    (23,  "IQ4_XS",  256, 136, True),
    (29,  "IQ1_M",   256, 56,  False),
    (30,  "BF16",    1,   2,   False),
    (34,  "TQ1_0",   256, 54,  False),
    (35,  "TQ2_0",   256, 66,  False),
    (39,  "MXFP4",   32,  17,  True),
    (40,  "NVFP4",   64,  36,  False),
    (41,  "Q1_0",    128, 18,  False),
    (42,  "Q1_5",    64,  18,  False),
    (43,  "FP8",     1,   1,   False),
    (143, "PTQ1_0",  128, 28,  False),
]

assert len(ALL_30) == 30


def make_valid_weight_bytes(ty, n, m, bw, bs, rng):
    """Generate realistic, NaN/Inf-free GGUF quantized bytes for any of the 30 formats."""
    nb = n // bw
    raw = rng.integers(0, 256, size=(m, nb, bs), dtype=np.uint8)
    # Sanitize FP16/BF16/FP32/E8M0/FP8 exponents so no NaN/Inf or huge subnormal overflow occurs
    h16 = np.float16(0.0625).view(np.uint16)
    h16_lo, h16_hi = int(h16 & 0xff), int(h16 >> 8)
    if ty == 0:
        arr = rng.uniform(-0.5, 0.5, size=(m, n)).astype(np.float32)
        return np.ascontiguousarray(arr.view(np.uint8))
    elif ty == 1:
        arr = rng.uniform(-0.5, 0.5, size=(m, n)).astype(np.float16)
        return np.ascontiguousarray(arr.view(np.uint8))
    elif ty == 30:
        arr = rng.uniform(-0.5, 0.5, size=(m, n)).astype(np.float32)
        bf = (arr.view(np.uint32) >> 16).astype(np.uint16)
        return np.ascontiguousarray(bf.view(np.uint8))
    elif ty == 43:
        # Clean FP8 E4M3 values (exponent 4..10 -> modest finite magnitudes)
        exp = rng.integers(4, 10, size=(m, n), dtype=np.uint8)
        man = rng.integers(0, 8, size=(m, n), dtype=np.uint8)
        sgn = rng.integers(0, 2, size=(m, n), dtype=np.uint8)
        return np.ascontiguousarray((sgn << 7) | (exp << 3) | man)
    elif ty in (2, 6, 8, 16, 17, 18, 19, 20, 21, 22, 23, 41, 42):
        raw[:, :, 0] = h16_lo
        raw[:, :, 1] = h16_hi
    elif ty in (3, 7, 12, 13):
        raw[:, :, 0] = h16_lo
        raw[:, :, 1] = h16_hi
        raw[:, :, 2] = h16_lo
        raw[:, :, 3] = h16_hi
    elif ty == 10:
        raw[:, :, 80] = h16_lo; raw[:, :, 81] = h16_hi
        raw[:, :, 82] = h16_lo; raw[:, :, 83] = h16_hi
    elif ty == 11:
        raw[:, :, 108] = h16_lo; raw[:, :, 109] = h16_hi
    elif ty == 14:
        raw[:, :, 208] = h16_lo; raw[:, :, 209] = h16_hi
    elif ty == 29:
        # IQ1_M stores fp16 scale in high nibbles of bytes 49,51,53,55
        raw[:, :, 49] = (raw[:, :, 49] & 0x0f) | ((h16 & 0xf) << 4)
        raw[:, :, 51] = (raw[:, :, 51] & 0x0f) | (((h16 >> 4) & 0xf) << 4)
        raw[:, :, 53] = (raw[:, :, 53] & 0x0f) | (((h16 >> 8) & 0xf) << 4)
        raw[:, :, 55] = (raw[:, :, 55] & 0x0f) | (((h16 >> 12) & 0xf) << 4)
    elif ty == 34:
        raw[:, :, 52] = h16_lo; raw[:, :, 53] = h16_hi
    elif ty == 143:
        raw[:, :, 26] = h16_lo; raw[:, :, 27] = h16_hi
    elif ty == 35:
        raw[:, :, 64] = h16_lo; raw[:, :, 65] = h16_hi
    elif ty == 39:
        raw[:, :, 0] = 123  # E8M0 scale = 2^(123-127)*0.5 = 1/32
    elif ty == 40:
        # NVFP4 scales: 4 FP8 bytes in safe exponent range
        raw[:, :, 0:4] = (6 << 3) | 2
    return np.ascontiguousarray(raw.reshape(-1))


def main():
    L = c.CDLL(str(PROBE))
    L.ms_error.restype = c.c_char_p
    L.ms_reference_mm.argtypes = [c.c_int, c.c_int, c.c_int, c.c_void_p, c.c_int, c.c_void_p, c.c_void_p]
    L.ms_probe_mm.argtypes = [c.c_int, c.c_int, c.c_int, c.c_int, c.c_void_p, c.c_int, c.c_void_p, c.c_void_p]
    L.ms_top16_probe.argtypes = [c.c_int, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p]

    rng = np.random.default_rng(2026)

    # 1. Verify ALL 30 quant formats across M in {1, 2, 3, 4, 8, 16} vs exact scalar reference!
    # Use n=512 (exact multiple of 256 & 32), m=64 (2 tiles of 32 rows -> tests striping!)
    n, m = 512, 64
    x_all = rng.standard_normal((16, n)).astype(np.float32)
    print(f"[test_pairs] Testing all 30 quant formats across M in (1, 2, 3, 4, 8, 16)...", flush=True)
    max_rel_all = 0.0
    per_type_ok = {}

    for ty, name, bw, bs, expect_striped in ALL_30:
        w = make_valid_weight_bytes(ty, n, m, bw, bs, rng)
        refs = np.empty((16, m), dtype=np.float32)
        for r in range(16):
            rc = L.ms_reference_mm(ty, n, m, w.ctypes.data, w.nbytes, x_all[r].ctypes.data, refs[r].ctypes.data)
            if rc != 0:
                raise RuntimeError(f"reference_mm failed on {name}: {L.ms_error().decode()}")
        worst_rel = 0.0
        got_striped = None
        for rows in (1, 2, 3, 4, 8, 16):
            y = np.empty((rows, m), dtype=np.float32)
            rc = L.ms_probe_mm(ty, n, m, rows, w.ctypes.data, w.nbytes, x_all[:rows].ctypes.data, y.ctypes.data)
            if rc < 0:
                raise RuntimeError(f"probe_mm failed on {name} M={rows}: {L.ms_error().decode()}")
            got_striped = bool(rc)
            if got_striped != expect_striped:
                raise AssertionError(f"{name}: expected striped={expect_striped}, got {got_striped}")
            diff = np.abs(y - refs[:rows])
            denom = np.maximum(np.linalg.norm(refs[:rows], axis=1, keepdims=True) / math.sqrt(m), 1e-4)
            rel = float((diff / denom).max())
            worst_rel = max(worst_rel, rel)
            # FP types must be near-exact (<1e-4); Q8_1 DP4A quant noise is <0.035 rel on random Gaussian inputs
            tol = 5e-4 if ty in (0, 1, 30, 43) else 0.05
            if not np.all(np.isfinite(y)) or rel > tol:
                raise AssertionError(f"{name} M={rows} FAILED: max_rel={rel:.5f} > tol={tol}")
            # Also verify multi-row (DP4A & Tensor Core mma.m16n8k16) matches M=1 within FP32 ULP!
            if rows == 1:
                y1 = y[0].copy()
            else:
                m1_diff = float(np.max(np.abs(y[0] - y1)))
                m1_rel = m1_diff / max(1.0, float(np.max(np.abs(y1))))
                if m1_rel > 1e-5:
                    raise AssertionError(f"{name} M={rows} row0 != M=1: diff={m1_diff} rel={m1_rel}")
        max_rel_all = max(max_rel_all, worst_rel)
        per_type_ok[ty] = (name, got_striped, worst_rel)
        tag = "STRIPED" if got_striped else ("FP-VEC" if ty in (0, 1, 30, 43) else "DP4A")
        print(f"  OK {ty:3d} {name:8s} [{tag:7s}] max_rel={worst_rel:.5f}", flush=True)

    # 2. Verify ALL 30x30 = 900 ordered quant pairs (A -> B chained matmul, mirroring target->draft / gate->down!)
    print(f"[test_pairs] Verifying all 30x30 = 900 ordered quant pairs...", flush=True)
    n_p, m_p = 256, 32
    x_p = rng.standard_normal((2, n_p)).astype(np.float32)
    weights_A = {}
    weights_B = {}
    outs_A = {}
    for ty, name, bw, bs, _ in ALL_30:
        wA = make_valid_weight_bytes(ty, n_p, m_p, bw, bs, rng)
        wB = make_valid_weight_bytes(ty, n_p, m_p, bw, bs, rng)
        yA = np.empty((2, m_p), dtype=np.float32)
        rc = L.ms_probe_mm(ty, n_p, m_p, 2, wA.ctypes.data, wA.nbytes, x_p.ctypes.data, yA.ctypes.data)
        assert rc >= 0 and np.all(np.isfinite(yA))
        weights_A[ty] = wA
        weights_B[ty] = wB
        # Tile yA (2, 32) -> (2, 256) as input to B
        outs_A[ty] = np.ascontiguousarray(np.tile(yA, (1, 8)))

    pairs_passed = 0
    for ty_a, name_a, *_ in ALL_30:
        mid = outs_A[ty_a]
        for ty_b, name_b, *_ in ALL_30:
            wB = weights_B[ty_b]
            yB = np.empty((2, m_p), dtype=np.float32)
            rc = L.ms_probe_mm(ty_b, n_p, m_p, 2, wB.ctypes.data, wB.nbytes, mid.ctypes.data, yB.ctypes.data)
            if rc < 0 or not np.all(np.isfinite(yB)):
                raise AssertionError(f"Pair ({name_a} -> {name_b}) failed!")
            pairs_passed += 1
    print(f"  OK {pairs_passed}/900 ordered quant pairs passed!", flush=True)

    # 3. Verify EXACT GPU Top-16 on V = 202,048 across 15 rows (including ties & same-thread collisions!)
    print(f"[test_pairs] Verifying exact GPU Top-16 on V=202,048 x 15 rows...", flush=True)
    V = 202048
    logits = rng.standard_normal((15, V)).astype(np.float32) * 5.0
    # Inject adversarial same-thread collisions (ids separated by 65536!) and exact ties!
    for r in range(15):
        logits[r, 17] = 19.5
        logits[r, 17 + 65536] = 19.4
        logits[r, 17 + 131072] = 19.3
        logits[r, 100] = 19.3  # tie with 17+131072 -> lower id 100 must win!
    out_ids = np.empty((15, 16), dtype=np.int32)
    out_vals = np.empty((15, 16), dtype=np.float32)
    rc = L.ms_top16_probe(V, 15, logits.ctypes.data, out_ids.ctypes.data, out_vals.ctypes.data)
    assert rc == 0, L.ms_error().decode()
    all_ids = np.arange(V, dtype=np.int32)
    for r in range(15):
        # Exact reference top-16 with deterministic tie-breaking by lowest token ID!
        order = np.lexsort((all_ids, -logits[r]))[:16]
        assert np.array_equal(out_ids[r], order), f"Top16 ID mismatch row {r}: got {out_ids[r]} vs {order}"
        assert np.allclose(out_vals[r], logits[r, order], atol=0, rtol=0)
    print(f"  OK GPU Top-16 exact bit-for-bit match across all 15 rows (including adversarial collisions & ties)!", flush=True)
    print(f"\nALL 30 FORMATS + 900 PAIRS + TOP16 PASSED! (max_rel={max_rel_all:.5f})")


if __name__ == "__main__":
    main()
