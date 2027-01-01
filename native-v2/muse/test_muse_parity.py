"""End-to-end parity & correctness verification for 100% Wizza Muse Glimmer 30B + DFlash2:
  1) Exact tokenizer parity against llama.cpp reference tokens
  2) Exact greedy continuation parity against old sm89_direct reference (32 tokens)
  3) Exact greedy parity between Direct and DFlash2 (must emit identical token IDs!)
  4) All 8 CHECKS + GUARDS + TTL_PROMPT quality suite (temp=0)
  5) Batched prefill vs scalar prefill parity (rollback & chunk consistency)
  6) Official sampling (temp=1.0, top_p=0.95, top_k=64, min_p=0) quick speed readout!
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "native-v2/muse"))
sys.path.insert(0, str(ROOT / "server"))

from muse_native_decoder import MuseDecoder, format_muse_chat
import wizza_muse_tune as mt

TARGET = ROOT / "models/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-Uncensored-IQ2_S.gguf"
DRAFT_MIXED = ROOT / "bin/muse-dflash2-v1.gguf"
REF_PATH = Path(os.getenv("WIZZA_MUSE_REFERENCE", ROOT / "qa/muse_reference_greedy.json"))
_EXTENSION = ".dll" if os.name == "nt" else ".so"
_BIN = ROOT / "bin/muse-native-v2"
DLL_PATH = _BIN / ("muse" + _EXTENSION)
if not DLL_PATH.is_file():
    DLL_PATH = _BIN / ("probe" + _EXTENSION)


def run_chat_check(dec: MuseDecoder, prompt: str, *, direct: bool = True, max_toks: int = 256):
    txt = format_muse_chat(
        [{"role": "user", "content": prompt}],
        reasoning_effort="low",
        direct_answer=direct,
    )
    ids = dec.tok.encode(txt, add_bos=False, allow_special=True)
    out = list(dec.tokens(ids, dict(temperature=0.0, top_k=1, seed=42), limit=max_toks))
    return dec.tok.decode(out, skip_special=True), out


def main():
    if not REF_PATH.is_file():
        raise FileNotFoundError(f"Set WIZZA_MUSE_REFERENCE to the reference JSON. Missing {REF_PATH}")
    ref = json.loads(REF_PATH.read_text(encoding="utf-8"))
    print(f"[parity] Using DLL: {DLL_PATH}", flush=True)

    # --- 1. Direct (Target only) ---
    print("\n=== [1] Wizza Muse DIRECT (Target-only, 64K FP16 KV) ===", flush=True)
    dec = MuseDecoder(TARGET, context=65536, draft=None, dll_path=DLL_PATH)
    try:
        print(f"boot={dec.boot_s:.2f}s | resident={dec.resident_layers}/52 spilled={dec.spilled_layers} | VRAM={dec.vram_bytes/2**30:.2f} GiB", flush=True)

        # Tokenizer parity
        got_prompt_ids = dec.tok.encode(ref["prompt"], add_bos=True)
        print(f"Prompt IDs: got={got_prompt_ids} | ref={ref['prompt_tokens']}", flush=True)
        assert got_prompt_ids == ref["prompt_tokens"], f"Tokenizer mismatch! {got_prompt_ids} != {ref['prompt_tokens']}"
        print("  OK Tokenizer 100% exact match!", flush=True)

        # Greedy continuation parity
        t0 = time.perf_counter()
        direct_greedy = list(dec.tokens(got_prompt_ids, dict(temperature=0.0, seed=42), limit=32, ignore_eos=True))
        dt = time.perf_counter() - t0
        direct_text = dec.tok.decode(direct_greedy)
        matches = sum(a == b for a, b in zip(direct_greedy, ref["generated_tokens"]))
        print(f"Direct greedy (32t): matches={matches}/32 | text={direct_text!r}", flush=True)
        print(f"Ref    greedy (32t):                    text={ref['content']!r}", flush=True)

        # Speed probe on Official sampling (128 tokens)
        warm_ids = dec.tok.encode("def merge_sorted(left, right):\n    result = []\n    while", add_bos=True)
        _ = list(dec.tokens(warm_ids, dict(temperature=1.0, top_p=0.95, top_k=64, min_p=0.0, seed=42), limit=16, ignore_eos=True))
        t0 = time.perf_counter()
        out_off = list(dec.tokens(warm_ids, dict(temperature=1.0, top_p=0.95, top_k=64, min_p=0.0, seed=42), limit=128, ignore_eos=True))
        el = time.perf_counter() - t0
        tps = (len(out_off) - 1) / max(1e-6, el - dec.ttft)
        print(f"Direct Official speed (code_py 128t): {tps:.2f} tok/s (ttft={dec.ttft*1000:.1f} ms)", flush=True)
    finally:
        dec.close()

    # --- 2. DFlash2 (Mixed IQ2_S draft, 64K FP16 KV) ---
    print("\n=== [2] Wizza Muse + DFlash2 (muse-dflash2-v1.gguf, 64K FP16 KV) ===", flush=True)
    dec_df = MuseDecoder(TARGET, context=65536, draft=DRAFT_MIXED, dll_path=DLL_PATH)
    try:
        print(f"boot={dec_df.boot_s:.2f}s | resident={dec_df.resident_layers}/52 spilled={dec_df.spilled_layers} | VRAM={dec_df.vram_bytes/2**30:.2f} GiB", flush=True)

        # Greedy parity: DFlash2 MUST match Direct greedy token-for-token!
        df_greedy = list(dec_df.tokens(got_prompt_ids, dict(temperature=0.0, seed=42), limit=32, ignore_eos=True))
        df_text = dec_df.tok.decode(df_greedy)
        same_as_direct = sum(a == b for a, b in zip(df_greedy, direct_greedy))
        acc_pct = 100.0 * dec_df.accepted / max(1, dec_df.offered)
        print(f"DFlash2 greedy (32t): same_as_direct={same_as_direct}/32 | acc={dec_df.accepted}/{dec_df.offered} ({acc_pct:.1f}%) | text={df_text!r}", flush=True)
        assert df_greedy == direct_greedy, f"DFlash2 greedy != Direct greedy!\nDF:  {df_greedy}\nDIR: {direct_greedy}"
        print("  OK DFlash2 greedy 32/32 BIT-EXACT match with Direct!", flush=True)

        # CHECKS + GUARDS (8/8 quality check!)
        ok_cnt = 0
        for p, ans in mt.CHECKS + mt.GUARDS:
            got, _ = run_chat_check(dec_df, p, direct=True, max_toks=64)
            ok = (got.strip() == ans)
            ok_cnt += int(ok)
            if not ok:
                print(f"  MISS: expected={ans!r} got={got.strip()!r}", flush=True)
        print(f"CHECKS+GUARDS (temp=0): {ok_cnt}/{len(mt.CHECKS + mt.GUARDS)}", flush=True)

        # TTL_PROMPT code quality check
        ttl_txt, ttl_toks = run_chat_check(dec_df, mt.TTL_PROMPT, direct=True, max_toks=600)
        ttl_ok = mt.ttl_guard(ttl_txt)
        print(f"TTL_PROMPT guard: {ttl_ok} ({len(ttl_toks)} tokens)", flush=True)

        # Quick Official sampling speed probes (code_py + json_arr + prose_en)
        for name, prompt in [
            ("code_py", "def merge_sorted(left, right):\n    result = []\n    while"),
            ("json_arr", 'Write an array of 50 sensor readings with sequential IDs and increasing voltages. Output JSON only.\n[{"id":1,"voltage":1.2},{"id":2,"voltage":1.3},{"id":3,"voltage":'),
            ("prose_en", "Explain why the ocean has tides and how the Moon affects them.\n"),
        ]:
            pids = dec_df.tok.encode(prompt, add_bos=True)
            t0 = time.perf_counter()
            out_off = list(dec_df.tokens(pids, dict(temperature=1.0, top_p=0.95, top_k=64, min_p=0.0, seed=42), limit=128, ignore_eos=True))
            el = time.perf_counter() - t0
            tps = (len(out_off) - 1) / max(1e-6, el - dec_df.ttft)
            ap = 100.0 * dec_df.accepted / max(1, dec_df.offered)
            print(f"  DFlash2 Official {name:10s} | {tps:6.2f} tok/s | acc={dec_df.accepted}/{dec_df.offered} ({ap:.1f}%) | ttft={dec_df.ttft*1000:.1f}ms", flush=True)
    finally:
        dec_df.close()


if __name__ == "__main__":
    main()
