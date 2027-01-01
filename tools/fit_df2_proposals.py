"""Fit a bounded correction to the first three proposal distributions.

Run DFlash2 on prompts separate from the benchmark, with WIZZA_DF2_PREFIX=1,
WIZZA_DF2_RANK=1, WIZZA_DF2_OVERLAP=1, WIZZA_DF2_FIT_LOG=1 and
WIZZA_DECODE_TIMING=1. Leave joint verification and prior fits disabled.
Each complete timing group must represent one request. Keep prompt groups
disjoint between the fit and validation sets. The log contains model
probabilities. Use only local data you're authorized to process.

Usage with one warmup, 4 fit requests and 4 validation requests
  python tools/fit_df2_proposals.py engine.log --skip 1 --fit-count 4

Requires NumPy and SciPy. Read the output before enabling a profile.
This calibration measures overlap conditional on reaching a row and holding
its context fixed. Measure actual acceptance, quality and speed separately.
"""
from pathlib import Path
import argparse
import json
import re

import numpy as np
from scipy.optimize import minimize


def read_rows(path, skip, fit_count):
    groups = path.read_text(encoding="utf8", errors="replace").split("wizza decode timing:")
    if skip < 0 or fit_count < 1 or skip + fit_count >= len(groups) - 1:
        raise ValueError("need separate completed fit and validation requests")
    if "wizza fit " in groups[-1]:
        raise ValueError("incomplete final request")
    obs = [[], [], []]
    for i, group in enumerate(groups[skip:-1]):
        for depth, values in re.findall(r"^wizza fit ([0-2]) ([^\n]+)", group, re.M):
            f = np.array([float(v) for v in values.split()]).reshape(-1, 3)
            q, p, _ = f.T
            if not (np.isfinite(f).all() and abs(q.sum() - 1) < 1e-4 and
                    (p >= 0).all() and (q > 0).all() and p.sum() < 1.0001 and 2 <= len(q) <= 32):
                raise ValueError("invalid target or proposal distribution")
            obs[int(depth)].append((i < fit_count, f))
    return obs


def fit_depth(depth, events):
    n = len(events)
    q = np.zeros((n, 32))
    p = np.zeros_like(q)
    x = np.zeros((3, n, 32))
    train = np.zeros(n, dtype=bool)
    for k, (is_fit, f) in enumerate(events):
        train[k] = is_fit
        m = len(f)
        q[k, :m], p[k, :m] = f[:, 0], f[:, 1]
        x[0, k, :m] = np.log(f[:, 0] / f[0, 0])
        x[1, k, :m] = f[:, 2] - f[0, 2]
        x[2, k, 0] = 1
    if min(train.sum(), (~train).sum()) < 25:
        raise ValueError(f"not enough rows to calibrate position {depth + 1}")

    def predict(u):
        adj = np.clip(x[0] * u[0] + x[1] * u[1] + x[2] * u[2], -1.5, 1.5)
        w = q * np.exp(adj)
        return w / w.sum(axis=1, keepdims=True)

    def overlap(u, mask):
        return np.minimum(p, predict(u)).sum(axis=1)[mask].mean()

    def cost(u):
        return -overlap(u, train) + .002 * float(u @ u)

    base = np.zeros(3)
    est = minimize(cost, base, method="Powell", bounds=[(-.55, .55)] * 3,
                   options={"xtol": 1e-5, "ftol": 1e-9})
    par = est.x.round(6)
    if not est.success or not np.isfinite(par).all():
        raise ValueError("optimization failed")
    train_gain = overlap(par, train) - overlap(base, train)
    gain = overlap(par, ~train) - overlap(base, ~train)
    use = bool(train_gain > 0 and gain > .0001)
    return dict(position=depth+1, fit_rows=int(train.sum()), validation_rows=int((~train).sum()),
                coef=par.tolist(), use=use, fit_gain_pp=round(train_gain*100, 5),
                validation_gain_pp=round(gain*100, 5), base_overlap=overlap(base, ~train),
                fit_overlap=overlap(par, ~train), changed_top=int(sum(predict(par)[~train].argmax(axis=1) != 0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--fit-count", type=int, required=True)
    args = parser.parse_args()
    groups = read_rows(args.log, args.skip, args.fit_count)
    rows = [fit_depth(i, events) for i, events in enumerate(groups)]
    params = [x for row in rows for x in (row["coef"] if row["use"] else [0.] * 3)]
    print(json.dumps(dict(rows=rows, WIZZA_DF2_FIT_Q=",".join(f"{x:.6f}" for x in params)
                          if any(params) else None), indent=2))


if __name__ == "__main__":
    main()
