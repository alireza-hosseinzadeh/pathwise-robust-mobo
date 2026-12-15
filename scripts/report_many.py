#!/usr/bin/env python3
"""Read-out of the many-objective study (v2.10.0, v2.11.0), every family, from the merged summaries.

    python scripts/report_many.py --results <dir> --out many_report

``<dir>`` holds one folder per configuration with its ``final_summary.csv`` (the folders the
collect step zips: pshi_*, abl_pshi_*, pilot_factor_*, reg_*, clamp_*), and
``many_manifest.json`` from the campaign folder next to it or under ``--manifest``. pandas and
scipy only, so it runs on a laptop. The conventions are the paper's (stage3_tables.py): seed
means, ranks within a problem by the seed mean (larger is better, ties share the mean rank),
two-sided Wilcoxon signed-rank per problem paired by seed, Holm adjustment over the problems of
one comparison and yardstick, 5%. A comparison where both sides are zero on every seed is left
out. Written to ``--out``:

  field_means.csv      seed mean of every method on every main problem and yardstick, with minutes
  field_ranks.csv      average rank of every method over the main problems, per yardstick
  pairs_pshi_j.csv     PSHI-J against every other method of the field, per yardstick
  common.csv           PSHI-J_cs (abl_pshi_common_*) against PSHI-J and the field
  norm.csv             PSHI-J with PSHI_NORMALIZE (abl_pshi_norm_*, v2.11.0) against PSHI-J and the field
  ablation.csv         every PSHI ablation, capped and factor variant against PSHI-J on its problem
  regime.csv           the controlled realizability test: the ten methods at every noise rank
  nw_sweep.csv         the input-perturbation comparators against n_w, with minutes
  problems.csv         M, d, the regime (r < M when d < M), the rank case of the theorems (r < M - 1,
                       r = M - 1 or r >= M) and the number of seeds per main problem
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

YARDS = {"indep": "final_ehvr_realized_cvar", "common": "final_ehvr_realized_cvar_common",
         "factor": "final_ehvr_realized_cvar_factor", "union": "final_ehvr_union_mvar_hv",
         "mean": "final_ehvr_realized_mean"}
MAIN = "pshi_jcvar"
TIME = "wallclock_total_method_time"


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj, run = np.empty(m), 0.0
    for j, i in enumerate(o):
        run = max(run, (m - j) * p[i])
        adj[i] = min(1.0, run)
    return adj


def read(results, stem):
    f = os.path.join(results, stem, "final_summary.csv")
    return pd.read_csv(f) if os.path.isfile(f) else None


def paired(A: pd.Series, B: pd.Series):
    """(mean difference, relative difference in %, p) of A - B paired by seed, or None."""
    i = A.index.intersection(B.index)
    A, B = A.loc[i].astype(float), B.loc[i].astype(float)
    if len(A) < 3 or (np.all(A == 0) and np.all(B == 0)):
        return None
    x = (A - B).values
    p = stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0
    return float(x.mean()), float(100 * x.mean() / max(abs(B.mean()), 1e-300)), float(p), int(len(A))


def series(d, method, col):
    return d[d.method == method].drop_duplicates("seed").set_index("seed")[col]


def compare(rows_in, label):
    """rows_in: [(problem, yardstick, comparison, A, B)] -> Holm-adjusted table."""
    out = []
    for (comp, y), grp in pd.DataFrame(rows_in, columns=["problem", "yardstick", "comparison", "A", "B"]).groupby(["comparison", "yardstick"]):
        rows = []
        for _, r in grp.iterrows():
            res = paired(r.A, r.B)
            if res is not None:
                rows.append(dict(problem=r.problem, diff=res[0], rel=res[1], p=res[2], seeds=res[3]))
        if not rows:
            continue
        for r, q in zip(rows, holm([r["p"] for r in rows])):
            out.append(dict(family=label, comparison=comp, yardstick=y, **r, q=q,
                            win=bool(r["diff"] > 0 and q < 0.05), loss=bool(r["diff"] < 0 and q < 0.05)))
    return pd.DataFrame(out)


def summarise(df, title):
    if df.empty:
        return
    print(f"\n== {title}")
    g = df.groupby(["comparison", "yardstick"])
    s = g.agg(problems=("problem", "size"), ahead=("diff", lambda x: int((x > 0).sum())),
              holm_wins=("win", "sum"), holm_losses=("loss", "sum"), median_rel=("rel", "median")).reset_index()
    with pd.option_context("display.width", 200, "display.max_rows", 400):
        print(s.to_string(index=False, float_format=lambda v: f"{v:+.1f}"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="many_report")
    ap.add_argument("--manifest", default="")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    mpath = a.manifest or next((p for p in (os.path.join(a.results, "many_manifest.json"), "many_manifest.json")
                                if os.path.isfile(p)), "")
    if not mpath:
        raise SystemExit("many_manifest.json not found: copy it from the campaign folder or pass --manifest")
    man = json.load(open(mpath))
    probs = man["problems"]

    # ---- the field on the main problems (and the variants and soft problems, as the paper's suite)
    main_stems = sorted(os.path.basename(os.path.dirname(f))[len("pshi_"):]
                        for f in glob.glob(os.path.join(a.results, "pshi_*", "final_summary.csv")))
    main_stems = [s for s in main_stems if not re.search(r"_nw\d+$|_s\d+$", s)]
    if not main_stems:
        raise SystemExit(f"no pshi_*/final_summary.csv under {a.results}")
    D = {s: read(a.results, f"pshi_{s}") for s in main_stems}
    info = []
    for s in main_stems:
        base = s if s in probs else next((p for p in probs if s.startswith(p + "_")), s)
        M, d = probs.get(base, {}).get("M"), probs.get(base, {}).get("d")
        case = ("r < M - 1" if d < M - 1 else ("r = M - 1" if d == M - 1 else "r >= M")) if (M and d) else ""
        info.append(dict(problem=s, base=base, M=M, d=d, regime=("r < M" if (M and d and d < M) else "r >= M"),
                         rank_case=case, seeds=int(D[s].seed.nunique()), methods=int(D[s].method.nunique())))
    pd.DataFrame(info).to_csv(os.path.join(a.out, "problems.csv"), index=False)
    means, ranks = [], []
    for s, d in D.items():
        g = d.groupby("method")
        m = g[[c for c in YARDS.values() if c in d]].mean()
        if TIME in d:
            m["minutes"] = g[TIME].mean() / 60
        m = m.reset_index().assign(problem=s)
        means.append(m)
        for y, c in YARDS.items():
            if c in m:
                ranks.append(m[["method"]].assign(problem=s, yardstick=y, rank=m[c].rank(ascending=False, method="average")))
    means = pd.concat(means, ignore_index=True)
    means.to_csv(os.path.join(a.out, "field_means.csv"), index=False)
    R = pd.concat(ranks, ignore_index=True)
    avg = R.pivot_table(index="method", columns="yardstick", values="rank", aggfunc="mean")
    avg["problems"] = R[R.yardstick == "indep"].groupby("method").size()
    avg = avg.sort_values("indep")
    avg.to_csv(os.path.join(a.out, "field_ranks.csv"))
    print(f"{len(D)} problems with the field: {', '.join(main_stems)}")
    print("\n== average rank over the problems (1 = best), by yardstick")
    print(avg.to_string(float_format=lambda v: f"{v:.1f}"))

    # ---- PSHI-J against every other method of the field
    rows = []
    for s, d in D.items():
        if MAIN not in set(d.method):
            continue
        for other in sorted(set(d.method) - {MAIN}):
            for y, c in YARDS.items():
                if c in d:
                    rows.append((s, y, f"PSHI-J vs {other}", series(d, MAIN, c), series(d, other, c)))
    pj = compare(rows, "field")
    pj.to_csv(os.path.join(a.out, "pairs_pshi_j.csv"), index=False)
    summarise(pj[pj.yardstick.isin(["indep", "common", "factor", "union"])], "PSHI-J against the field (problems, ahead, Holm wins and losses, median %)")

    # ---- PSHI-J_cs on every problem
    rows = []
    for s, d in D.items():
        c_ = read(a.results, f"abl_pshi_common_{s}")
        if c_ is None or MAIN not in set(c_.method):
            continue
        for other in [MAIN] + sorted(set(d.method) - {MAIN}):
            for y, c in YARDS.items():
                if c in d and c in c_:
                    rows.append((s, y, f"PSHI-J_cs vs {other}", series(c_, MAIN, c), series(d, other, c)))
    cs = compare(rows, "common")
    cs.to_csv(os.path.join(a.out, "common.csv"), index=False)
    summarise(cs[cs.comparison.isin(["PSHI-J_cs vs pshi_jcvar", "PSHI-J_cs vs ergo2_mv", "PSHI-J_cs vs mars",
                                     "PSHI-J_cs vs path_ehvi_cs", "PSHI-J_cs vs qnehvi_nominal"])
                 & cs.yardstick.isin(["indep", "common", "factor"])], "PSHI-J_cs (common shock in the acquisition)")

    # ---- PSHI-J on rescaled outcomes (v2.11.0) on every problem
    rows = []
    for s, d in D.items():
        n_ = read(a.results, f"abl_pshi_norm_{s}")
        if n_ is None or MAIN not in set(n_.method):
            continue
        for other in [MAIN] + sorted(set(d.method) - {MAIN}):
            for y, c in YARDS.items():
                if c in d and c in n_:
                    rows.append((s, y, f"PSHI-J_norm vs {other}", series(n_, MAIN, c), series(d, other, c)))
    if rows:
        nm = compare(rows, "norm")
        nm.to_csv(os.path.join(a.out, "norm.csv"), index=False)
        summarise(nm[nm.comparison.isin(["PSHI-J_norm vs pshi_jcvar", "PSHI-J_norm vs mars", "PSHI-J_norm vs qnehvi_nominal"])
                     & nm.yardstick.isin(["indep", "common", "factor"])], "PSHI-J_norm (rescaled outcomes in the direction average)")

    # ---- ablations, PSHI-tau and PSHI-F: each against PSHI-J on its problem
    rows = []
    for f in sorted(glob.glob(os.path.join(a.results, "abl_pshi_*", "final_summary.csv"))
                    + glob.glob(os.path.join(a.results, "pilot_factor_*", "final_summary.csv"))):
        stem = os.path.basename(os.path.dirname(f))
        if stem.startswith(("abl_pshi_common_", "abl_pshi_norm_")):
            continue
        prob = next((s for s in sorted(D, key=len, reverse=True) if stem.endswith("_" + s)), None)
        if prob is None or MAIN not in set(D[prob].method):
            continue
        variant = stem[: -len(prob) - 1]
        v = pd.read_csv(f)
        for meth in sorted(set(v.method)):
            for y, c in YARDS.items():
                if c in v and c in D[prob]:
                    rows.append((prob, y, f"{variant}:{meth} vs PSHI-J", series(v, meth, c), series(D[prob], MAIN, c)))
    ab = compare(rows, "variants")
    ab.to_csv(os.path.join(a.out, "ablation.csv"), index=False)
    summarise(ab[ab.yardstick.isin(["indep", "common", "factor", "union"])], "ablation, PSHI-tau and PSHI-F variants against PSHI-J")

    # ---- the controlled realizability test
    reg = []
    for f in sorted(glob.glob(os.path.join(a.results, "reg_*_r*", "final_summary.csv"))):
        stem = os.path.basename(os.path.dirname(f))
        m = re.fullmatch(r"reg_(.+)_r(\d+)", stem)
        prob, r = m.group(1), int(m.group(2))
        for arm, d in ((r, pd.read_csv(f)), ("full", D.get(prob))):
            if d is None:
                continue
            g = d.groupby("method")[[c for c in YARDS.values() if c in d]].mean().reset_index()
            for y, c in YARDS.items():
                if c in g:
                    g[f"rank_{y}"] = g[c].rank(ascending=False, method="average")
            reg.append(g.assign(problem=prob, rank_r=arm))
    if reg:
        reg = pd.concat(reg, ignore_index=True).drop_duplicates(["problem", "rank_r", "method"])
        reg.to_csv(os.path.join(a.out, "regime.csv"), index=False)
        print("\n== controlled realizability test: rank of PSHI-J among the ten, by noise rank (indep / common / union)")
        for (prob, arm), g in reg[reg.method == MAIN].groupby(["problem", "rank_r"], sort=False):
            print(f"  {prob} r={arm}: " + " / ".join(f"{g.iloc[0].get(f'rank_{y}', float('nan')):.0f}" for y in ("indep", "common", "union")))

    # ---- the n_w sweep
    nw = []
    for f in sorted(glob.glob(os.path.join(a.results, "pshi_*_nw*", "final_summary.csv"))):
        stem = os.path.basename(os.path.dirname(f))[len("pshi_"):]
        m = re.fullmatch(r"(.+)_nw(\d+)", stem)
        if m is None or m.group(1) not in D:
            continue
        base, k = D[m.group(1)], int(m.group(2))
        for d, n_w in ((pd.read_csv(f), k), (base, 32)):
            for meth, g in d.groupby("method"):
                if meth in ("mars", "expectation_nehvi", "worstcase_nehvi"):
                    nw.append(dict(problem=m.group(1), method=meth, n_w=n_w, cvar=g[YARDS["indep"]].mean(),
                                   cvar_common=g[YARDS["common"]].mean(),
                                   minutes=(g[TIME].mean() / 60 if TIME in g else np.nan)))
        pj_ = base[base.method == MAIN]
        if len(pj_):
            nw.append(dict(problem=m.group(1), method=MAIN, n_w=0, cvar=pj_[YARDS["indep"]].mean(),
                           cvar_common=pj_[YARDS["common"]].mean(), minutes=(pj_[TIME].mean() / 60 if TIME in pj_ else np.nan)))
    if nw:
        nw = pd.DataFrame(nw).drop_duplicates(["problem", "method", "n_w"]).sort_values(["problem", "method", "n_w"])
        nw.to_csv(os.path.join(a.out, "nw_sweep.csv"), index=False)
        print("\n== n_w sweep (n_w = 0 marks PSHI-J, which does not use n_w)")
        print(nw.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\nwritten to {a.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
