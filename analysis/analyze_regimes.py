#!/usr/bin/env python3
"""Split the second campaign by realisability regime (r < M against r >= M).

Reads the per-seed ``final_summary.csv`` of every distinct problem (the 47 of
``problem_method_means.csv``) from a results tree and reports, per regime:
average ranks of the ten methods on each yardstick, and paired comparisons of
PSHI-J against MARS, nominal qNEHVI and PSHI-E (problems won, significant
wins and losses by a Wilcoxon signed-rank test at 5%, median relative
difference of the seed means). The significance counts printed here are
unadjusted; the Holm-adjusted counts of Table 4 come from pairwise_holm.py.

    python analyze_regimes.py --results <results_dir>

<results_dir> holds pshi_<name>/final_summary.csv, one folder per configuration.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METHODS = ["pshi_jcvar", "pshi_cvar", "pshi_jvar", "pshi_mvar", "pshi_union", "mars",
           "worstcase_nehvi", "pshi_e", "expectation_nehvi", "qnehvi_nominal"]
METRICS = {"indep": "final_ehvr_realized_cvar", "common": "final_ehvr_realized_cvar_common",
           "union": "final_ehvr_union_mvar_hv"}
OBJECTIVES = {"gmm3": 3, "gmm4": 4, "penicillin": 3, "vehicle_safety": 3, "car_side_impact": 4}
INPUTS = {"toy": 1, "gmm2": 2, "gmm3": 2, "gmm4": 2, "bc": 2, "branin_currin": 2, "bnh": 2, "srn": 2,
          "constr": 2, "disc_brake": 4, "welded_beam": 4, "penicillin": 7, "vehicle_safety": 5,
          "car_side_impact": 7}
SUFFIXES = ("_soft", "_hetero", "_corr", "_noise2x", "_noise4x", "_a07", "_a08")


def base_name(stem):
    for s in SUFFIXES:
        stem = stem.replace(s, "")
    return stem


def regime(stem):
    base = base_name(stem)
    return "r<M" if INPUTS.get(base, 6) < OBJECTIVES.get(base, 2) else "r>=M"


def average_ranks(frame, metric):
    cols = []
    for _, g in frame.groupby("problem"):
        m = g.groupby("method")[metric].mean().reindex(METHODS).dropna()
        if len(m) < len(METHODS) or m.max() <= 0:
            continue
        cols.append((-m).rank())
    ranks = pd.concat(cols, axis=1)
    return ranks.mean(axis=1), ranks.shape[1]


def paired(frame, metric, a, b):
    won = plus = minus = n = 0
    rel = []
    for _, g in frame.groupby("problem"):
        x = g[g.method == a].sort_values("seed")[metric].to_numpy()
        y = g[g.method == b].sort_values("seed")[metric].to_numpy()
        if len(x) != len(y) or len(x) == 0 or (np.all(x == 0) and np.all(y == 0)):
            continue
        n += 1
        won += x.mean() > y.mean()
        rel.append((x.mean() - y.mean()) / abs(y.mean()) if y.mean() != 0 else np.nan)
        try:
            p = wilcoxon(x, y).pvalue
        except ValueError:          # identical samples
            p = 1.0
        if p < 0.05:
            plus += x.mean() > y.mean()
            minus += x.mean() < y.mean()
    return won, n, plus, minus, float(np.nanmedian(rel)) * 100


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--results", required=True)
    ap.add_argument("--means", default=os.path.join(here, "..", "..", "figure_code", "data", "problem_method_means.csv"))
    a = ap.parse_args()
    stems = sorted(pd.read_csv(a.means)["problem"].unique())
    frames = []
    for s in stems:
        path = os.path.join(a.results, f"pshi_{s}", "final_summary.csv")
        if not os.path.exists(path):
            print("missing", path); continue
        f = pd.read_csv(path); f["problem"] = s; frames.append(f)
    D = pd.concat(frames)
    D["regime"] = D.problem.map(regime)
    for reg, sub in D.groupby("regime"):
        print(f"\n=== {reg}: {sub.problem.nunique()} problems ===")
        for k, met in METRICS.items():
            r, n = average_ranks(sub, met)
            print(f"{k:7s} ({n} problems): " + ", ".join(f"{m} {v:.1f}" for m, v in r.items()))
        for other in ("mars", "qnehvi_nominal", "pshi_e"):
            for k in ("indep", "common"):
                won, n, plus, minus, med = paired(sub, METRICS[k], "pshi_jcvar", other)
                print(f"  PSHI-J vs {other:18s} {k:6s}: better {won}/{n}, significant +{plus} -{minus}, median {med:+.1f}%")


if __name__ == "__main__":
    main()
