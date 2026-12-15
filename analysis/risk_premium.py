#!/usr/bin/env python3
"""Risk premium theta(X) = 1 - J_CVaR(X) / V_E(X) of the final collections of a campaign.

    python risk_premium.py --results <results_dir>

<results_dir> holds pshi_<name>/final_summary.csv, one folder per configuration, with
one row per method and seed. Duplicate configurations (identical results of the PSHI
family) are collapsed to one distinct problem. Prints the quantiles of the premium over
all final collections, its per-problem medians, and the premium of the PSHI-J and
PSHI-E collections; these are the numbers quoted in the remark after Theorem R.4 of
the note on risk-averse guarantees.
"""
import argparse, collections, glob, hashlib, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); a = ap.parse_args()
D = {os.path.basename(os.path.dirname(f)).replace("pshi_", "", 1): pd.read_csv(f)
     for f in sorted(glob.glob(os.path.join(a.results, "pshi_*", "final_summary.csv")))}
FAMILY = ["pshi_jcvar", "pshi_jvar", "pshi_mvar", "pshi_union"]
groups = collections.defaultdict(list)
for name, d in D.items():
    s = d[d.method.isin(FAMILY)].sort_values(["method", "seed"])[["method", "seed", "final_ehvr_realized_cvar"]]
    groups[hashlib.md5(s.round(10).to_csv(index=False).encode()).hexdigest()].append(name)
distinct = sorted(min(v, key=len) for v in groups.values())
rows = []
for name in distinct:
    d = D[name]
    ok = d.final_ehvr_realized_mean > 0
    for _, r in d[ok].iterrows():
        rows.append(dict(problem=name, method=r["method"], seed=r["seed"],
                         theta=1 - r["final_ehvr_realized_cvar"] / r["final_ehvr_realized_mean"]))
R = pd.DataFrame(rows)
q = R.theta.quantile([.5, .75, .9, 1.0]).values
print(f"{len(R)} final collections on {R.problem.nunique()} distinct problems")
print(f"theta: median {q[0]:.3f}, upper quartile {q[1]:.3f}, 90th percentile {q[2]:.3f}, max {q[3]:.3f}")
pp = R.groupby("problem").theta.median().sort_values(ascending=False)
print(f"per-problem median below 0.10 on {(pp < 0.10).sum()} of {len(pp)} problems; equal to 1 on: {', '.join(pp[pp >= 0.999].index)}")
for m in ["pshi_jcvar", "pshi_e"]:
    qm = R[R.method == m].theta.quantile([.5, .9]).values
    print(f"{m}: median {qm[0]:.3f}, 90th percentile {qm[1]:.3f}")
