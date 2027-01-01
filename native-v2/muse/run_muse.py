"""Standalone CLI runner for 100% Wizza Muse Glimmer 1.5 30B + DFlash2 CUDA engine."""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from muse_native_decoder import MuseDecoder, format_muse_chat


def main():
    ap = argparse.ArgumentParser(description="Run 100% Wizza Muse Glimmer CUDA engine directly.")
    ap.add_argument("--target", default=str(ROOT / "models/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-Uncensored-IQ2_S.gguf"))
    ap.add_argument("--draft", default=str(ROOT / "bin/muse-dflash2-v1.gguf"))
    ap.add_argument("--no-draft", action="store_true")
    ap.add_argument("--context", type=int, default=65536)
    ap.add_argument("--prompt", default="Explain FlashAttention in 3 concise bullet points.")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--direct", action="store_true", help="Skip reasoning channel (direct answer)")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    draft = None if args.no_draft else args.draft
    dec = MuseDecoder(args.target, context=args.context, draft=draft)
    try:
        chat = format_muse_chat(
            [{"role": "user", "content": args.prompt}],
            reasoning_effort=args.effort,
            direct_answer=args.direct,
        )
        ids = dec.tok.encode(chat, add_bos=False, allow_special=True)
        params = dict(temperature=args.temp, top_p=args.top_p, top_k=args.top_k, min_p=args.min_p, seed=args.seed)
        t0 = time.perf_counter()
        out = []
        for tok in dec.tokens(ids, params, limit=args.max_tokens):
            out.append(tok)
            if tok not in dec.tok.special_ids:
                sys.stdout.write(dec.tok.piece(tok).decode("utf-8", "replace"))
                sys.stdout.flush()
        el = time.perf_counter() - t0
        tps = max(0, len(out) - 1) / max(1e-6, el - dec.ttft)
        acc = f" | acc={dec.accepted}/{dec.offered} ({100*dec.accepted/max(1,dec.offered):.1f}%)" if dec.has_draft else ""
        print(f"\n\n[wizza-muse] {len(out)} tok @ {tps:.2f} tok/s | ttft={dec.ttft*1000:.1f}ms{acc}", flush=True)
    finally:
        dec.close()


if __name__ == "__main__":
    main()
