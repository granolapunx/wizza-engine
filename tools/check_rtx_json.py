"""Check the Structured JSON website task. Read local benchmark output only."""
import argparse
import json
from pathlib import Path


def strict_object(pairs):
    item = dict(pairs)
    if len(item) != len(pairs):
        raise ValueError("duplicate fields")
    return item


def validate(answer):
    output = answer.strip()
    if output.startswith("[THINK]"):
        _, closing, output = output.partition("[/THINK]")
        if not closing:
            raise ValueError("unterminated Nemo reasoning")
    elif "</think>" in output:
        # Qwen4's chat template may have already supplied the opening tag.
        output = output.partition("</think>")[2]
    output = output.strip()
    records = json.loads(output, object_pairs_hook=strict_object)
    if not isinstance(records, list) or len(records) != 64:
        raise ValueError("expected a 64-element JSON array")
    for index, item in enumerate(records):
        n = index + 1
        expected = dict(
            id=n,
            node=f"gpu-{n:02d}",
            region=("us-east", "eu-west", "ap-south", "us-west")[index % 4],
            vram_gb=(12, 16, 24, 32)[index % 4],
            active=bool(n % 2),
            latency_ms=3*n,
        )
        if not isinstance(item, dict) or list(item) != list(expected):
            raise ValueError(f"wrong fields or order at record {n}")
        for name, value in expected.items():
            if type(item[name]) is not type(value) or item[name] != value:
                raise ValueError(f"wrong value for {name} at record {n}")
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    checks = []
    seen = {}
    for path in args.paths:
        model = path.parent.name
        row = json.loads(path.read_bytes())
        if row["case"] != 2 or row["reuse"] or row["input_sha"] != seen.setdefault(model, row["input_sha"]):
            raise ValueError(f"unmatched test at {path}")
        check = dict(model=model, run=path.parent.parent.name, cap=row["cap"],
                     tokens=row["tokens"], input_sha=row["input_sha"], output_sha=row["output_sha"])
        try:
            check.update(valid_64=True, records=validate(row["answer"]))
        except ValueError as err:
            check.update(valid_64=False, error=str(err))
        print(model, check["run"], check["cap"], check["tokens"], check.get("error", "PASS"))
        checks.append(check)
    if args.out:
        args.out.write_text(json.dumps(checks, indent=2), encoding="utf8")
    return int(any(not item["valid_64"] for item in checks))


if __name__ == "__main__":
    raise SystemExit(main())
