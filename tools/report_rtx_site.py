"""Read-only analysis of 3218 card snapshots and complete rtx_seven --website runs."""
import argparse
import ast
import re
import csv
import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from check_rtx_json import validate
from report_rtx_windows import verify


def read(path):
    return json.loads(path.read_bytes())


def emit(path, records):
    if not records:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def pooled(items, field, elapsed):
    if not items or any(not isfinite(x[elapsed]) or x[elapsed] <= 0 for x in items):
        raise ValueError("Missing native phase times")
    return 1000 * sum(x[field] for x in items) / sum(x[elapsed] for x in items)


def summarize(label, model, items):
    if len(items) != 7 or any(x["reused"] for x in items):
        raise ValueError("Expected seven uncached requests")
    return dict(run=label, model=model, jobs=len(items),
                read=sum(x["read"] for x in items), output=sum(x["output"] for x in items),
                decode_ms=sum(x["decodeMs"] for x in items), prefill_ms=sum(x["prefillMs"] for x in items),
                pooled_decode=pooled(items, "output", "decodeMs"),
                pooled_prefill=pooled(items, "read", "prefillMs"),
                mean_decode=mean(1000*x["output"]/x["decodeMs"] for x in items),
                mean_prefill=mean(1000*x["read"]/x["prefillMs"] for x in items),
                at_cap=sum(x.get("at_cap",False) for x in items),
                json64="", wall_decode="", overall="", sha256="")


def inspect_output(job, text):
    visible = text.removesuffix("<|im_end|>").split("</think>")[-1].strip()
    if not visible:
        return "empty"
    if job == 1:
        # Treat all generated code as data. This checks structure only.
        fences = list(re.finditer(r"(?m)^\s*[\x60]{3}(?:python|py)?[ \t]*\r?$",visible))
        if len(fences) % 2:
            return "unclosed code block"
        for block in re.findall(r"(?is)[\x60]{3}(?:python|py)?\s+(.*?)[\x60]{3}",visible):
            try:
                module = ast.parse(block)
            except (SyntaxError,ValueError):
                continue
            for cls in ast.walk(module):
                if isinstance(cls,ast.ClassDef) and cls.name=="LRUCache":
                    methods = {x.name for x in cls.body if isinstance(x,ast.FunctionDef)}
                    if {"get","put","delete","stats"} <= methods:
                        return "parsed LRUCache with four methods"
        return "inspect code manually"
    if job == 3:
        normalized = re.sub(r"[,\s\\{}]","",visible)
        return "math markers " + str(sum(key in normalized for key in
                                          ("3744","30","123","0.71828"))) + "/4"
    if job == 7:
        return "list items " + str(len(re.findall(r"(?m)^[ \t]*(?:[-*•]|(?:\*{2})?\d+[.)](?:\*{2})?)\s+",visible)))
    return "visible words " + str(len(visible.split()))


def collect(root, models, labels, out, flash_extra=False, qwen_extra=False):
    cards = {x["id"]: x for x in read(root/"benchmarks.json")}
    results, detail, windows = [], [], []
    for model in models:
        card = cards["flash" if model=="flashnext" else model]
        if card["firstInPrefill"]:
            raise ValueError("Wrong first-token convention")
        baseline = card["runs"]
        results.append(summarize("3218", model, baseline))
        signatures = {}
        profiles = list(labels)
        if flash_extra and model=="flashnext" and "fixed" not in profiles:
            profiles.append("fixed")
        if qwen_extra and model=="qwen4" and "matched" not in profiles:
            profiles.append("matched")
        for label in profiles:
            folder = root/label/model
            settings = read(folder/"settings.json")
            if label != "reference":
                windows.extend(verify(folder, list(range(1,8))))
            rows = []
            for index, original in enumerate(baseline, 1):
                case = read(folder/f"{index}.json")
                spec = (case["input_sha"],case["message_sha"],case["options"],case["cap"],case["context"])
                if (case["case"] != index or not case["website"] or
                        case["input"] != original["read"] or signatures.setdefault(index,spec) != spec):
                    raise ValueError(f"Request mismatch {folder} job {index}")
                generated = case["engine_tokens"]
                if not 0 < generated <= case["cap"] or generated-case["tokens"] not in (0,1):
                    raise ValueError(f"Invalid token count at {folder} job {index}")
                status = ""
                if index == 2:
                    # The CLI streams the stop token. Remove only a terminal
                    # protocol marker for syntax checks, never from timings.
                    answer = case["answer"].removesuffix("<|im_end|>")
                    try:
                        validate(answer)
                        status = "PASS"
                    except ValueError as exc:
                        status = "FAIL " + str(exc)
                item = dict(run=label, model=model, job=index, task=original["task"],
                            read=case["input"], output=generated, reused=case["reuse"],
                            prefillMs=case["prompt_ms"], decodeMs=case["decode_ms"],
                            prefill=case["engine_prefill"], decode=case["engine_decode"],
                            site_decode=1000*original["output"]/original["decodeMs"],
                            site_prefill=1000*original["read"]/original["prefillMs"],
                            site_output=original["output"], wall=case["wall"], first=case["first"],
                            streamed=case["tokens"], at_cap=generated==case["cap"],
                            accepted=case["accepted"], offered=case["offered"], json64=status,
                            input_sha=case["input_sha"], message_sha=case["message_sha"],
                            output_sha=case["output_sha"], structural_check=inspect_output(index,case["answer"]))
                detail.append(item)
                rows.append(item)
            summary = summarize(label, model, rows)
            summary.update(json64=rows[1]["json64"], sha256=settings["sha256"],
                           wall_decode=sum(r["streamed"]-1 for r in rows)/sum(r["wall"]-r["first"] for r in rows),
                           overall=sum(r["streamed"] for r in rows)/sum(r["wall"] for r in rows))
            results.append(summary)
    out.mkdir(exist_ok=True,parents=True)
    emit(out/"summary.csv",results)
    emit(out/"jobs.csv",detail)
    emit(out/"windows.csv",windows)
    (out/"site.sha256").write_text(hashlib.sha256((root/"benchmarks.json").read_bytes()).hexdigest()+"\n")
    for entry in results:
        print(entry["run"],entry["model"],*(round(entry[k],2) for k in
              ("pooled_decode","pooled_prefill","mean_decode")),entry["json64"],entry["at_cap"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--labels",nargs="+",default=["reference","full","cold"])
    parser.add_argument("--models",nargs="+",default=["qwen4","flashnext"])
    parser.add_argument("--flash-extra",action="store_true",help="Include the additional fixed Flash profile")
    parser.add_argument("--qwen-extra",action="store_true",help="Include Qwen4 with draft confidence 0.30")
    args = parser.parse_args()
    collect(args.root,args.models,args.labels,args.out,args.flash_extra,args.qwen_extra)
