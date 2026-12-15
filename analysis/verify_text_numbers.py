#!/usr/bin/env python3
"""Numbers quoted in the text that no table carries, recomputed from the
per-seed summaries, so that each has a script behind it.

    python verify_text_numbers.py --results <results_dir> [--optimiser optimiser.json]

<results_dir> holds pshi_<name>/final_summary.csv, one folder per configuration;
optimiser.json is the output of the optimizer check of
prmobo/prototype_numpy/run_diagnostics.py.

Prints, in order: the count of problems on which all ten methods run (abstract,
contributions, highlight 5); PSHI-J against PSHI-CVaR per problem (Section 10,
fourth finding); the union-MVaR ranks by regime (sixth finding, conclusion);
the ranks behind "more than four ranks" (conclusion); the three r >= M problems
with M >= 3 ("within 2%"); the direction-law ratios (Section 6); the optimizer
check (Section 10, opening).
"""
import argparse, glob, hashlib, collections, json, os
import numpy as np, pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--optimiser", default="optimiser.json")
a = ap.parse_args()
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
METHODS = ["pshi_jcvar", "pshi_cvar", "pshi_jvar", "pshi_mvar", "pshi_union", "mars", "worstcase_nehvi", "pshi_e", "expectation_nehvi", "qnehvi_nominal"]
CV, CVC, UN = "final_ehvr_realized_cvar", "final_ehvr_realized_cvar_common", "final_ehvr_union_mvar_hv"
print(f"distinct problems: {len(DISTINCT)}; with all ten methods (MARS runs): {len(WITH_MARS)}")

def paired(a_, b_, col, problems):
    won = plus = minus = n = 0
    for k in problems:
        d = D[k]; A = d[d.method == a_].set_index("seed")[col]; B = d[d.method == b_].set_index("seed")[col]
        i = A.index.intersection(B.index); x = (A.loc[i] - B.loc[i]).astype(float).values
        if len(x) < 3 or (np.all(A.loc[i] == 0) and np.all(B.loc[i] == 0)): continue
        n += 1; p = stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0
        won += x.mean() > 0; plus += (x.mean() > 0) and p < .05; minus += (x.mean() < 0) and p < .05
    return f"better {won}/{n}, significant +{plus} / -{minus} (raw 5% Wilcoxon)"
for name, col in (("independent", CV), ("common shock", CVC)):
    print(f"PSHI-J vs PSHI-CVaR, {name}: {paired('pshi_jcvar', 'pshi_cvar', col, DISTINCT)}")

LOW = ["toy", "gmm3", "gmm3_a08", "gmm3_a07", "gmm4", "gmm4_a08"]
def ranks(problems, col):
    cols = {}
    for k in problems:
        m = D[k].groupby("method")[col].mean().reindex(METHODS)
        if m.isna().any() or m.max() <= 0: continue
        cols[k] = (-m).rank()
    return pd.DataFrame(cols)
R = ranks(LOW, UN)
print(f"union-MVaR yardstick, r<M ({R.shape[1]} configurations): MARS mean rank {R.loc['mars'].mean():.1f}, PSHI-J {R.loc['pshi_jcvar'].mean():.1f}; "
      f"MARS first on {int((R.loc['mars'] == 1).sum())}, ahead of PSHI-J on {int((R.loc['mars'] < R.loc['pshi_jcvar']).sum())}")
HIGH = [k for k in WITH_MARS if k not in LOW]; R2 = ranks(HIGH, UN)
print(f"union-MVaR yardstick, r>=M ({R2.shape[1]} problems): " + ", ".join(f"{m} {v:.1f}" for m, v in R2.mean(axis=1).sort_values().head(3).items()))
for name, col in (("independent", CV), ("common shock", CVC)):
    n = ranks(HIGH, col).shape[1]; print(f"r>=M problems with MARS on the path-wise CVaR, {name}: {n}")
Rc = ranks(LOW, CVC).mean(axis=1)
print(f"common shock, r<M: PSHI-J {Rc['pshi_jcvar']:.1f}, MARS {Rc['mars']:.1f}, nominal qNEHVI {Rc['qnehvi_nominal']:.1f}")
for k in ("penicillin", "vehicle_safety", "car_side_impact"):
    f = D[k]; out = []
    for name, col in (("independent", CV), ("common shock", CVC)):
        x, y = f[f.method == "pshi_jcvar"][col].mean(), f[f.method == "mars"][col].mean(); out.append(f"{name} {100 * (x - y) / abs(y):+.2f}%")
    print(f"{k}: PSHI-J against MARS, " + ", ".join(out))

d = pd.read_csv(os.path.join(HERE, "..", "..", "figure_code", "data", "direction_law_results.csv"))
r = d[(d.L == 64) & (d.M == 3)].pivot_table(index="front", columns="estimator", values="rmse")
for fr in ("linear", "convex"):
    print(f"direction law, M=3, {fr}, L=64: RMSE of the weighted law is 1/{r.loc[fr, 'sphere'] / r.loc[fr, 'simplex_stick_iw']:.1f} of the i.i.d. sphere law, 1/{r.loc[fr, 'sphere_sobol'] / r.loc[fr, 'simplex_stick_iw']:.1f} of the Sobol sphere law")
c = d[(d.estimator == "chebyshev") & (d.L == 256)].ratio
print(f"degree-one Chebyshev average over the hypervolume, L=256: {c.min():.3f} to {c.max():.3f}")
if os.path.isfile(a.optimiser):
    o = json.load(open(a.optimiser))
    for key in ("pshi_e_gap_rel", "pshi_cvar_gap_rel"):
        v = np.array([s[key] for s in o]); pos = v[v > 1e-4]          # within 0.01% counts as reaching the grid value
        print(f"optimizer check, {key}: {int((v <= 1e-4).sum())} of {len(v)} states at the grid value (to 0.01%); shortfall at the others {100 * pos.min():.1f}% to {100 * pos.max():.1f}%")
else:
    print("optimizer check: file not found", a.optimiser)
