"""Check requested, captured and committed CUDA windows against local job records."""
import argparse
import csv
import json
from pathlib import Path
import re

CAP = re.compile(r"wizza target capacity=(\d+) draft=(\d+) compiled=(\d+)")
ROWS = re.compile(r"wizza target M(\d+) groups=(\d+) windows=(\d+) accepted=(\d+) full=(\d+)")
COMMIT = re.compile(r"wizza serve: prompt (\d+) tokens = (\d+) reused .*?, (\d+) generated in ")
LAYERS = ("qwen4", "flashnext")


def verify(folder, expected_cases):
    model = folder.name
    log = folder / f"{model}-hypercore.log"
    capacity = None
    counts = {}
    jobs = []
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        info = CAP.search(line)
        if info:
            capacity = tuple(map(int, info.groups()))
            if capacity[0] > capacity[2] or capacity[1] > 8:
                raise ValueError(f"Invalid DFlash2 capacity at {log}")
        tally = ROWS.search(line)
        if tally:
            width, groups, windows, accepted, full = map(int, tally.groups())
            if not capacity or width > capacity[0] or groups != 1 or width in counts:
                raise ValueError(f"Unexpected target group at {log}: {tally.group()}")
            if not (0 <= full <= windows and full*(width-1) <= accepted <= windows*(width-2)+full):
                raise ValueError(f"Invalid accept counters: {tally.group()}")
            counts[width] = (windows, accepted, full)
        completed = COMMIT.search(line)
        if not completed:
            continue
        index = len(jobs)
        if index > len(expected_cases):
            raise ValueError(f"Extra request at {log}")
        case = 0 if not index else expected_cases[index-1]
        data = json.loads((folder/f"{case}.json").read_bytes())
        actual = tuple(map(int, completed.groups()))
        # The native decoder may withhold a final stop ID from the stream.
        # Record this delta, and never allow an extra token at the limit.
        stop_delta=actual[2]-data["tokens"]
        if (actual[:2] != (data["input"], data["reuse"]) or not capacity
                or actual[2] != data.get("engine_tokens", actual[2])
                or stop_delta not in (0,1) or actual[2]>data["cap"]):
            raise ValueError(f"Inconsistent request {case} at {log}")
        if data["case"] != case or data["reuse"]:
            raise ValueError(f"Wrong fixture or cached request at {log}")
        record = dict(run=folder.parent.name, model=model, case=case, capacity=capacity[0],
                      neural=capacity[1], compiled=capacity[2], tokens=data["tokens"], unstreamed=stop_delta, copy_characters="")
        for width in (*range(2, 9), 12, 16):
            for key, value in zip(("windows", "accepted", "full"), counts.pop(width, (0,0,0))):
                record[f"m{width}_{key}"] = value
        if counts:
            raise ValueError(f"Unexpected widths {counts} at {log}")
        jobs.append(record)
    if len(jobs) != 1 + len(expected_cases) or counts:
        raise ValueError(f"Incomplete request records at {log}")
    return jobs[1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--labels", nargs="*", default=["b1","b2"])
    parser.add_argument("--models", nargs="+", choices=LAYERS, default=list(LAYERS))
    args = parser.parse_args()
    evidence = []
    for model in args.models:
        folder = args.root / "proof" / model
        proof = verify(folder, [1])
        expected = (args.root/"copy-cases/expected.txt").read_text(encoding="utf-8")
        sample = json.loads((folder/"1.json").read_bytes())
        answer = sample["answer"]
        if model=="qwen4" and "</think>" in answer:
            answer=answer.partition("</think>")[2]
        valid = bool(answer) and expected.startswith(answer)
        if not valid:
            raise ValueError(f"Incorrect copy prefix from {model}")
        proof[0]["copy_characters"]=len(answer)
        print(model, "copy prefix", valid, proof)
        evidence.extend(proof)
        for label in args.labels:
            evidence.extend(verify(args.root/label/model, list(range(1,8))))
    with args.out.open("w", newline="", encoding="utf-8-sig") as report:
        writer = csv.DictWriter(report, fieldnames=list(evidence[0]))
        writer.writeheader()
        writer.writerows(evidence)


if __name__ == "__main__":
    main()

