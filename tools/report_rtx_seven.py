"""Summarize matched runs from rtx_seven.py without loading the engine."""
import argparse
import csv
import json
import statistics
import math
from pathlib import Path

TASKS = ("Coding", "Structured JSON", "Math", "Reasoning", "Explanation", "Writing", "Long prompt")
FIELDS = ("case", "input", "input_sha", "cap", "tokens", "output_sha", "wall", "first",
          "prompt_ms", "decode_ms", "decode", "prefill", "accepted", "offered", "reuse")


def measure(rows):
    return {
        "jobs": len(rows),
        "mean_decode": statistics.mean(r["decode"] for r in rows),
        "mean_prefill": statistics.mean(r["prefill"] for r in rows),
        "pooled_decode": sum(r["tokens"] - 1 for r in rows) / sum(r["wall"] - r["first"] for r in rows),
        "pooled_prefill": 1000 * sum(r["input"] for r in rows) / sum(r["prompt_ms"] for r in rows),
        "median_decode": statistics.median(r["decode"] for r in rows),
        "median_prefill": statistics.median(r["prefill"] for r in rows),
        "outputs_at_cap": sum(r["tokens"] == r["cap"] for r in rows)
    }


def load(root, model, labels, match):
    jobs = []
    if len(set(labels)) != len(labels):
        raise ValueError(f"Repeated labels for {model}")
    for label in labels:
        for case, name in enumerate(TASKS, 1):
            path = root / label / model / f"{case}.json"
            row = json.loads(path.read_bytes())
            contract = [row[k] for k in ("input", "input_sha", "options", "cap")]
            # Older recordings have token hashes but no raw fixture digest.
            for key in ("fixture_sha", "context"):
                if key in row and match.setdefault((model, case, key), row[key]) != row[key]:
                    raise ValueError(f"Changed {key} at {path}")
            if row["case"] != case or row["reuse"] or match.setdefault((model, case), contract) != contract:
                raise ValueError(f"Unmatched prompt, sampler, limit or cached prefix at {path}")
            if not (1 < row["tokens"] <= row["cap"] and 0 < row["first"] < row["wall"] and row["prompt_ms"] > 0):
                raise ValueError(f"Invalid timing or output count at {path}")
            for key, expected in [("decode", (row["tokens"] - 1) / (row["wall"] - row["first"])),
                                  ("prefill", row["input"] * 1000 / row["prompt_ms"])]:
                if not math.isfinite(expected) or not math.isclose(row[key], expected, rel_tol=1e-6):
                    raise ValueError(f"Inconsistent {key} at {path}")
            record = {k: row[k] for k in FIELDS}
            record.update(task=name, run=label, model=model, sampling=json.dumps(row["options"], sort_keys=True))
            jobs.append(record)
    return jobs


def write(path, records):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--baseline", nargs="+", default=["allbit", "repeat-allbit"])
    parser.add_argument("--candidate", nargs="+", default=["release", "release2"])
    parser.add_argument("--before", default="base")
    parser.add_argument("--extra-pair", nargs=3, action="append", default=[],
                        metavar=("MODEL", "ALLBIT", "WIZZA"), help="Additional paired trial for one model")
    args = parser.parse_args()
    for model, old, new in args.extra_pair:
        if model not in ("qwen4", "flashnext"):
            parser.error(f"No Allbit baseline for {model}")
    if len(args.candidate) != len(args.baseline):
        parser.error("Use paired runs")
    match, all_rows, summaries, rounds, comparisons = {}, [], [], [], []
    full_pairs = []
    for model in ("qwen4", "flashnext", "muse", "nemo"):
        before = load(args.root, model, [args.before], match)
        all_rows.extend(before)
        if model in ("muse", "nemo"):
            summaries.append(dict(model=model, variant="unchanged", **measure(before)))
            continue
        extra = [(a, b) for m, a, b in args.extra_pair if m == model]
        baselines = args.baseline + [a for a, _ in extra]
        candidates = args.candidate + [b for _, b in extra]
        if set(baselines) & set(candidates) or args.before in baselines + candidates:
            parser.error("Use distinct run labels")
        old = load(args.root, model, baselines, match)
        new = load(args.root, model, candidates, match)
        for index, (a, b) in enumerate(zip(baselines, candidates), 1):
            for variant, label, rows in [("allbit", a, old), ("wizza", b, new)]:
                rounds.append(dict(model=model, pair=index, variant=variant, run=label,
                                   **measure([r for r in rows if r["run"] == label])))
        for case, task in enumerate(TASKS, 1):
            pair = dict(model=model, task=task, pairs=len(baselines))
            for key in ("decode", "prefill"):
                rates = [[r[key] for r in group if r["case"] == case] for group in (old, new)]
                a, b = map(statistics.mean, rates)
                pair.update({f"allbit_{key}": a, f"wizza_{key}": b,
                             f"pct_{key}": 100 * (b / a - 1),
                             f"wins_{key}": sum(y > x for x, y in zip(*rates))})
            comparisons.append(pair)
        all_rows.extend(old + new)
        # Report sensitivity to early completion while preserving the full sample.
        full = [(a,b) for a,b in zip(old,new) if a["tokens"] == b["tokens"] == a["cap"]]
        if full:
            for index, variant in enumerate(("allbit", "wizza")):
                full_pairs.append(dict(model=model, variant=variant,
                                       **measure([pair[index] for pair in full])))
        for label, rows in (("before", before), ("allbit", old), ("wizza", new)):
            summaries.append(dict(model=model, variant=label, **measure(rows)))
        for key in ("decode", "prefill"):
            wins = sum(a[key] > b[key] for a, b in zip(new, old))
            print(model, key, "wins", wins, "/", len(old))
    args.dest.mkdir(parents=True, exist_ok=True)
    write(args.dest / "jobs.csv", all_rows)
    write(args.dest / "summary.csv", summaries)
    write(args.dest / "rounds.csv", rounds)
    write(args.dest / "tasks.csv", comparisons)
    if full_pairs:
        write(args.dest / "at-cap.csv", full_pairs)
    for row in summaries:
        print(row["model"], row["variant"], *(round(v, 2) for v in list(row.values())[3:7]))


if __name__ == "__main__":
    main()

