"""Offline admission check for Qwen4 / Flash Next native pipeline builds.

Inputs are paired runs of the same fixed JSON fixture and same machine.
This tool has no authority to replace installed libraries.
"""
import json
import math
from pathlib import Path
import statistics
import argparse


def evaluate(reference, candidate):
    if not reference or len(reference) != len(candidate):
        raise ValueError("paired runs required")
    errors = set()
    for a,b in zip(reference, candidate):
        for k in ("family","context","settings","input","max_tokens"):
            if a[k] != b[k] or a[k] != reference[0][k]:
                errors.add("different "+k)
        if a["answer_sha256"] != b["answer_sha256"]:
            errors.add("visible answer changed")
        if a["sequence_sha"] != b["sequence_sha"]:
            errors.add("token sequence changed")
        for r, origin in ((a,reference[0]),(b,candidate[0])):
            if r["library_sha256"] != origin["library_sha256"]:
                errors.add("mixed library revisions")
            if r["finish"]!="stop" or r["reused"] or r["score"]!=64 or r["verify"]<=0:
                errors.add("incomplete, reused, unverified or wrong answer")
            if any(not math.isfinite(r[k]) or r[k]<=0 for k in ("decode","ttft","elapsed","output")):
                raise ValueError("invalid measurement")
    results = {}
    for key in ("decode","ttft","elapsed"):
        left,right = [statistics.median(r[key] for r in runs) for runs in (reference,candidate)]
        results[key] = [left,right]
        if (right<=left if key=="decode" else right>left):
            errors.add(key+" regression")
    return dict(family=reference[0]["family"], samples=len(candidate), eligible=not errors,
                reasons=sorted(errors), medians=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("reference","candidate"):
        p.add_argument("--"+key,nargs="+",type=Path,required=True)
    args=p.parse_args()
    report=evaluate(*[[json.loads(f.read_text("utf8")) for f in group]
                      for group in (args.reference,args.candidate)])
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if report["eligible"] else 1)
