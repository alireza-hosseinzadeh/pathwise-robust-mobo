#!/usr/bin/env python3
"""Paired comparisons with the Holm adjustment across problems.

Same pairs, problems and tests as analyse_second_campaign.py (two-sided
Wilcoxon signed-rank test per problem, paired by seed), with the Holm
step-down adjustment applied to the p-values of one comparison on one
yardstick (the family is the set of problems on which that comparison is
made). Prints every count quoted in Section 10 of the paper and writes
tab_vsmars_rows.tex (Table S6) and pairs_holm.csv.

    python pairwise_holm.py --results <results_dir>

<results_dir> holds pshi_<name>/final_summary.csv, one folder per configuration.
"""
import argparse, glob, hashlib, collections, os
import numpy as np, pandas as pd
from scipy import stats

ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
D = {f.split("/")[-2].replace("pshi_", ""): pd.read_csv(f) for f in sorted(glob.glob(f"{a.results}/pshi_*/final_summary.csv"))}
FAM = ["pshi_jcvar", "pshi_jvar", "pshi_mvar", "pshi_union"]
def sig(d):
    s = d[d.method.isin(FAM)].sort_values(["method", "seed"])[["method", "seed", "final_ehvr_realized_cvar"]]
    return hashlib.md5(s.round(10).to_csv(index=False).encode()).hexdigest()
groups = collections.defaultdict(list)
for k, d in D.items(): groups[sig(d)].append(k)
DISTINCT = sorted(min(v, key=len) for v in groups.values())
WITH_MARS = [k for k in DISTINCT if "mars" in D[k].method.unique()]
LOW = ["toy", "gmm3", "gmm3_a08", "gmm3_a07", "gmm4", "gmm4_a08"]
HIGH = [k for k in WITH_MARS if k not in LOW]
M = {"cvar": "final_ehvr_realized_cvar", "cvar_c": "final_ehvr_realized_cvar_common", "union": "final_ehvr_union_mvar_hv"}
LABEL = {"pshi_jcvar": r"\PSHI-J", "pshi_cvar": r"\PSHI-CVaR", "pshi_jvar": r"\PSHI-J (VaR)", "pshi_mvar": r"\PSHI-MVaR", "pshi_union": r"\PSHI-U",
         "worstcase_nehvi": "worst-case NEHVI", "pshi_e": r"\PSHI-E", "expectation_nehvi": "expectation NEHVI", "qnehvi_nominal": "nominal qNEHVI"}

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for j, i in enumerate(o):
        run = max(run, (m - j) * p[i]); adj[i] = min(1.0, run)
    return adj

def compare(a_, b_, col, problems):
    rows = []
    for k in problems:
        d = D[k]; A = d[d.method == a_].set_index("seed")[col]; B = d[d.method == b_].set_index("seed")[col]
        i = A.index.intersection(B.index); A, B = A.loc[i].astype(float), B.loc[i].astype(float)
        if len(A) < 3 or (np.all(A == 0) and np.all(B == 0)): continue
        x = (A - B).values; p = stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0
        rows.append(dict(problem=k, better=bool(x.mean() > 0), p=p, rel=100 * x.mean() / max(abs(B.mean()), 1e-12)))
    if not rows: return None
    adj = holm([r["p"] for r in rows])
    for r, q in zip(rows, adj): r["p_holm"] = q
    n = len(rows); nb = sum(r["better"] for r in rows)
    return dict(n=n, better=nb, raw_plus=sum(r["better"] and r["p"] < .05 for r in rows), raw_minus=sum((not r["better"]) and r["p"] < .05 for r in rows),
                holm_plus=sum(r["better"] and r["p_holm"] < .05 for r in rows), holm_minus=sum((not r["better"]) and r["p_holm"] < .05 for r in rows),
                median=float(np.median([r["rel"] for r in rows])), sign_p=stats.binomtest(nb, n).pvalue)

out, tex = [], []
print(f"distinct {len(DISTINCT)}, with MARS {len(WITH_MARS)}")
for m in ["pshi_jcvar", "pshi_cvar", "pshi_jvar", "pshi_mvar", "pshi_union", "worstcase_nehvi", "pshi_e", "expectation_nehvi", "qnehvi_nominal"]:
    cells = []
    for y in ["cvar", "cvar_c", "union"]:
        r = compare(m, "mars", M[y], WITH_MARS); out.append(dict(a=m, b="mars", yardstick=y, problems="with MARS", **r))
        cells.append(f"{r['better']}/{r['n']} & {r['holm_plus']} & {r['holm_minus']}")
    tex.append(f"{LABEL[m]} & " + " & ".join(cells) + r" \\")
open(os.path.join(HERE, "tab_vsmars_rows.tex"), "w").write("\n".join(tex) + "\n")
def show(a_, b_, problems, label):
    for y in ["cvar", "cvar_c", "union"]:
        r = compare(a_, b_, M[y], problems)
        if r is None: continue
        out.append(dict(a=a_, b=b_, yardstick=y, problems=label, **r))
        print(f"{a_:>16} vs {b_:<17} {y:7s} [{label:14s}] better {r['better']:2d}/{r['n']:<2d} raw +{r['raw_plus']:2d}/-{r['raw_minus']:<2d} Holm +{r['holm_plus']:2d}/-{r['holm_minus']:<2d} median {r['median']:+6.1f}% sign p={r['sign_p']:.3f}")
show("pshi_jcvar", "mars", WITH_MARS, "with MARS")
show("pshi_jcvar", "mars", LOW, "r<M")
show("pshi_jcvar", "mars", HIGH, "r>=M with MARS")
show("pshi_jcvar", "pshi_e", DISTINCT, "all")
show("pshi_jcvar", "qnehvi_nominal", DISTINCT, "all")
show("pshi_jcvar", "pshi_cvar", DISTINCT, "all")
show("pshi_jcvar", "pshi_union", DISTINCT, "all")
show("pshi_jcvar", "qnehvi_nominal", LOW, "r<M")
pd.DataFrame(out).to_csv(os.path.join(HERE, "pairs_holm.csv"), index=False)
print("wrote tab_vsmars_rows.tex, pairs_holm.csv")

# ---- regime split with the adjustment made over the whole family of each comparison, then counted by block
def per_problem(a_, b_, col, problems):
    rows = []
    for k in problems:
        d = D[k]; A = d[d.method == a_].set_index("seed")[col]; B = d[d.method == b_].set_index("seed")[col]
        i = A.index.intersection(B.index); A, B = A.loc[i].astype(float), B.loc[i].astype(float)
        if len(A) < 3 or (np.all(A == 0) and np.all(B == 0)): continue
        x = (A - B).values; rows.append(dict(problem=k, better=bool(x.mean() > 0), p=stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0))
    adj = holm([r["p"] for r in rows])
    for r, q in zip(rows, adj): r["q"] = q
    return rows
print("\nregime split, Holm over the whole family of each comparison and yardstick:")
regime_rows = []
for b_, fam, name in [("mars", WITH_MARS, r"\MARS"), ("qnehvi_nominal", DISTINCT, "nominal qNEHVI"), ("pshi_e", DISTINCT, r"\PSHI-E")]:
    for y, ylab in [("cvar", "indep.\\ "), ("cvar_c", "common")]:
        rows = per_problem("pshi_jcvar", b_, M[y], fam)
        cells = []
        for block, blab in [(LOW, "r<M"), ([k for k in fam if k not in LOW], "r>=M")]:
            R = [r for r in rows if r["problem"] in block]
            nb = sum(r["better"] for r in R); sp = sum(r["better"] and r["q"] < .05 for r in R); sm = sum((not r["better"]) and r["q"] < .05 for r in R)
            print(f"  PSHI-J vs {b_:15s} {y:6s} {blab:5s}: better {nb}/{len(R)}, Holm +{sp}/-{sm}")
            cells.append((nb, len(R), sp, sm))
        regime_rows.append((name, ylab, cells))
print("regime table rows (better/n (Holm +/-)):")
for name, ylab, cells in regime_rows:
    print(f"  {name}, {ylab}: " + " | ".join(f"{nb}/{n} ({sp}/{sm})" for nb, n, sp, sm in cells))
