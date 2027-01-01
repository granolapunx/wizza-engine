"""Direct entry to Wizza Nano, without HTTP, the launcher or an external worker."""
import argparse
import codecs
import sys
import time
from nemo_native_decoder import Decoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", help="NemoChonk Nano GGUF or its first shard")
    parser.add_argument("prompt", help="Use - to read UTF-8 text on stdin")
    parser.add_argument("--context", type=int, default=65536)
    parser.add_argument("--effort", choices=("low", "high", "max"), default="low")
    parser.add_argument("--draft", help="pack or a matching DFlash2 GGUF")
    parser.add_argument("--verify-pack", action="store_true", help="Only use an existing, verified pack")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()
    prompt = sys.stdin.buffer.read().decode("utf8") if args.prompt == "-" else args.prompt
    if not prompt.strip():
        parser.error("An input prompt is required")
    d = Decoder(args.target, args.context, args.draft, verify_pack=args.verify_pack)
    try:
        if args.draft:
            d.confidence = True
            d.window = 3
        ids = d.encode(prompt, args.effort)
        stream = codecs.getincrementaldecoder("utf8")("replace")
        count = 0
        start = time.perf_counter()
        for token in d.tokens(ids, dict(seed=args.seed, temperature=args.temperature)):
            count += 1
            print(stream.decode(d.t.piece(token)), end="", flush=True)
        print(stream.decode(b"", final=True))
        elapsed = time.perf_counter() - start
        speed = max(0,count-1) / max(1e-9,elapsed-d.ttft)
        print(f"Wizza Nano | {d.finish} | {count} tokens | {speed:.2f} tok/s | "
              f"draft {d.accepted}/{d.offered}", file=sys.stderr)
    finally:
        d.close()


if __name__ == "__main__":
    main()
