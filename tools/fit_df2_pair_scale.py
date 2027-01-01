"""Estimate DFlash2 selector pair scales from disjoint calibration prompts.

Collect fresh, unmodified proposals as in df2_proposal_calibration.md. Use the
same positive request temperature throughout. The log only records reached
rows with multiple candidates, after top-p. Offline estimates therefore hold
the recorded support and prefix fixed. The live CUDA selector scales before
top-p, so always verify acceptance, speed and answer quality separately.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from fit_df2_proposals import read_rows


def fit_row(position, samples, temperature):
    q = np.zeros((len(samples), 32))
    p = np.zeros_like(q)
    pair = np.zeros_like(q)
    train = np.zeros(len(samples), dtype=bool)
    for i, (in_train, event) in enumerate(samples):
        train[i] = in_train
        n = len(event)
        q[i, :n], p[i, :n], pair[i, :n] = event.T
    if min(train.sum(), (~train).sum()) < 25:
        raise ValueError(f"too few examples at position {position}")
    # q is proportional to exp((unary + pair) / T) on the saved candidates.
    # Use log space to avoid numerical overflow when pair scores vary widely.
    with np.errstate(divide="ignore"):
        log_q = np.log(q)

    def overlap(scale, mask):
        scores = log_q[mask] + ((scale - 1.0) / temperature) * pair[mask]
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        return float(np.minimum(p[mask], weights).sum(axis=1).mean())

    # Deterministic grid. Prefer the unmodified selector on a tie.
    scale = max((i / 100 for i in range(100, 49, -1)), key=lambda a: overlap(a, train))
    base = overlap(1.0, ~train)
    gain = overlap(scale, ~train) - base
    fit_gain = overlap(scale, train) - overlap(1.0, train)
    return dict(position=position, fit_rows=int(train.sum()), validation_rows=int((~train).sum()),
                scale=scale, fit_gain_pp=round(100 * fit_gain, 5),
                validation_gain_pp=round(100 * gain, 5), base_overlap=base,
                fit_overlap=base + gain, usable=fit_gain > 0 and gain > 0.0001)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--fit-count", type=int, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.temperature) or args.temperature < 1e-5:
        parser.error("use a finite calibration temperature >= 1e-5")
    data = read_rows(args.log, args.skip, args.fit_count)
    rows = [fit_row(i + 1, examples, args.temperature) for i, examples in enumerate(data)]
    scales = [r["scale"] if r["usable"] else 1.0 for r in rows]
    print(json.dumps(dict(temperature=args.temperature, fixed_support=True, rows=rows,
                          WIZZA_DF2_PAIR_SCALE=",".join(f"{x:.2f}" for x in scales)), indent=2))


if __name__ == "__main__":
    main()
