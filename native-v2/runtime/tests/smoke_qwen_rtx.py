"""Short, sequential inference checks using seven local website request fixtures."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
MODELS = {"qwen4": ("qwen4-35b-a3b-iq4-xs-atomic", 40),
          "flashnext": ("flash-sc117-iq2_xs-ef24ae017eff", 48)}
EXPECTED = {"qwen4": [90, 158, 172, 128, 80, 68, 15901],
            "flashnext": [80, 148, 162, 118, 70, 58, 15891]}


def run(args):
    sys.path[:0] = [str(ROOT / "server"), str(ROOT / "native-v2/qwen4")]
    from wizza_library import library
    import qwen4_native_decoder as q

    family = args.family
    flash = family == "flashnext"
    name, layers = MODELS[family]
    model = library(ROOT) / name
    pack = model / "pack"
    target, = model.glob("*00001-of-*.gguf")
    for filename in ("index.txt", "dense.bin"):
        if not (pack / filename).is_file():
            raise FileNotFoundError(pack / filename)
    q.NATIVE_REL = args.bin / "qwen4-native-v2" / ("qwen4.dll" if os.name == "nt" else "qwen4.so")
    os.environ.update(WIZZA_AUTOPACK="0", WIZZA_Q4_LEGACY_CORE="0", WIZZA_Q4_LEARN="0", WIZZA_Q4_PIPELINE="0")
    log = args.results / family
    log.mkdir(parents=True, exist_ok=False)
    os.chdir(log)
    engine = q.Qwen4Decoder(target, max_context=16384, pack_dir=pack, log_dir=log, enable_draft=True)
    try:
        if not engine._hc_active or engine.n_layers != layers or not engine.has_draft:
            raise RuntimeError(f"{family} requires HyperCore {layers}L and DFlash2")
        with (log / "cases.jsonl").open("x", encoding="utf-8") as report:
            for case, expected in enumerate(EXPECTED[family], 1):
                request = json.loads((args.fixtures / f"{case}.json").read_bytes())["request"]
                chat = q.format_qwen4_chat(request["messages"], family=family,
                                           reasoning_effort="off" if flash else "high", direct_answer=flash)
                prompt = engine.tok.encode(chat)
                if len(prompt) != expected:
                    raise RuntimeError(f"Case {case} input changed: {len(prompt)} vs {expected}")
                options = {k: request[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty",
                                                  "repeat_penalty", "seed") if k in request}
                options.update(no_reuse=True, direct_answer=flash)
                tokens = list(engine.tokens(prompt, options, 12))
                done = engine._hc_last_done
                if not 0 < len(tokens) <= 12 or not done or done.state != 1:
                    raise RuntimeError(f"Case {case} did not complete")
                if any(t < 0 or t >= engine.vocab_size for t in tokens):
                    raise ValueError(f"Invalid token on case {case}")
                row = dict(family=family, case=case, layers=layers, dflash2=engine.has_draft,
                           prompt=len(prompt), generated=len(tokens), state=done.state,
                           windows=done.decode_windows, offered=done.draft_offered, accepted=done.draft_accepted)
                print(json.dumps(row), file=report, flush=True)
                print(f"{family} case {case}: {len(prompt)} in, {len(tokens)} out", flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bin", type=Path, default=ROOT / "bin")
    cli.add_argument("--fixtures", type=Path, required=True)
    cli.add_argument("--results", type=Path, required=True, help="New output folder outside the model library")
    cli.add_argument("--family", choices=MODELS)
    args = cli.parse_args()
    args.bin, args.fixtures, args.results = (p.resolve() for p in (args.bin, args.fixtures, args.results))
    if args.family:
        run(args)
    else:
        for family in MODELS:
            subprocess.run([sys.executable, "-B", __file__, *sys.argv[1:], "--family", family], check=True)

