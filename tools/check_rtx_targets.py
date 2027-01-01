"""Inspect Wizza Native release thresholds using report_rtx_seven outputs."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

TARGET = {"qwen4": 200, "flashnext": 100}


def read(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def evaluate(folder):
    summary = read(folder, "summary.csv")
    rounds = read(folder, "rounds.csv")
    tasks = read(folder, "tasks.csv")
    result = {}
    for model, limit in TARGET.items():
        variants = {r["variant"]: r for r in summary if r["model"] == model}
        cases = [r for r in tasks if r["model"] == model]
        models = [r for r in rounds if r["model"] == model]
        if len(cases) != 7 or len(set(r["task"] for r in cases)) != 7:
            raise ValueError(f"Expected seven tasks for {model}")
        if set(variants) != {"before","allbit","wizza"}:
            raise ValueError(f"Incomplete summary for {model}")
        totals = {k: int(v["jobs"]) for k,v in variants.items()}
        if totals["wizza"] != totals["allbit"] or totals["wizza"] != len(models)*7//2:
            raise ValueError(f"Inconsistent job counts for {model}")
        data = {"requested_decode":limit,
                "above_requested_decode":float(variants["wizza"]["mean_decode"])>limit}
        for metric in ("decode", "prefill"):
            scores = {}
            for agg in ("mean", "pooled"):
                k = f"{agg}_{metric}"
                current = float(variants["wizza"][k])
                scores[agg] = dict(tok_s=current)
                for other in ("before","allbit"):
                    reference = float(variants[other][k])
                    scores[agg][f"pct_vs_{other}"] = 100*(current/reference-1)
            by_case = [(r["task"],float(r["wizza_"+metric]),float(r["allbit_"+metric])) for r in cases]
            scores["wins"] = sum(int(r["wins_"+metric]) for r in cases)
            scores["pairs"] = totals["wizza"]
            scores["faster_tasks"] = [name for name,w,a in by_case if w>a]
            scores["slower_tasks"] = [name for name,w,a in by_case if w<a]
            scores["above_requested_rate_tasks"] = [name for name,w,a in by_case if w>limit] if metric=="decode" else []
            # Sensitivity to workload mix, not an estimate of measurement error.
            scores["pct_vs_allbit_excluding_one_task"] = {
                omit:100*(mean(w for name,w,a in by_case if name!=omit)/
                          mean(a for name,w,a in by_case if name!=omit)-1)
                for omit,_,_ in by_case}
            data[metric] = scores
        data["both_means_above_allbit"] = all(data[k]["mean"]["pct_vs_allbit"]>0 for k in ("decode","prefill"))
        result[model] = data
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--require-targets", action="store_true")
    args=parser.parse_args()
    result=evaluate(args.folder)
    (args.folder/"targets.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    for name,row in result.items():
        print(name, "decode goal exceeded", row["above_requested_decode"],
              "both means above Allbit",row["both_means_above_allbit"])
    if args.require_targets:
        raise SystemExit(int(not all(row["above_requested_decode"] and row["both_means_above_allbit"]
                                     for row in result.values())))

