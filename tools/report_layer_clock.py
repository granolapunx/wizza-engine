"""Summarize WIZZA_LAYER_CLOCK=1 GPU stream intervals. Durations include waits."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

STAGES = ("read0", "mixer", "output", "read1", "router", "plan_publish",
          "shared_quant", "cached_experts", "wait_for_misses", "combine")


def samples(lines, layers):
    """A head marker closes a complete sample. Window IDs can restart."""
    rows = []
    for line in lines:
        if line.startswith("wizza layer ns "):
            window, width, layer, attn, *times = map(int, line.split()[3:])
            if layer == 0:
                rows = []
            if (len(times) != len(STAGES) or min(times) < 0 or layer != len(rows)
                    or (rows and (window, width) != rows[0][:2])):
                rows = []
                continue
            rows.append((window, width, layer, attn, times))
        elif line.startswith("wizza head ns "):
            window, width, head = map(int, line.split()[3:])
            if (len(rows) == layers and rows[0][:2] == (window, width)
                    and head > 0 and all(sum(r[4]) > 0 for r in rows)):
                yield width, rows, head
            rows = []


def summarize(data, layers):
    for layer in range(layers):
        records = [rows[layer] for _, rows, _ in data]
        times = list(zip(*(r[4] for r in records)))
        yield dict(layer=layer, kind="QSA" if records[0][3] else "GDN", samples=len(records),
                   total_us=round(mean(sum(r[4]) for r in records) / 1000, 3),
                   **{k: round(mean(t) / 1000, 3) for k, t in zip(STAGES, times)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--width", type=int)
    args = parser.parse_args()
    if args.layers < 1 or args.log.resolve() == args.csv.resolve():
        parser.error("Check layer count and use a separate output file")
    with args.log.open(encoding="utf-8", errors="replace") as log:
        data = [s for s in samples(log, args.layers) if args.width is None or s[0] == args.width]
    if not data:
        parser.error("No complete layer samples match the supplied filters")
    rows = list(summarize(data, args.layers))
    with args.csv.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    ms = {k: round(sum(r[k] for r in rows) / 1000, 4) for k in STAGES}
    ms["head"] = round(mean(head for _, _, head in data) / 1e6, 4)
    print(json.dumps(dict(samples=len(data), stage_ms=ms, total_ms=round(sum(ms.values()), 4))))


if __name__ == "__main__":
    main()
