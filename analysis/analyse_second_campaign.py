#!/usr/bin/env python3
"""Second-campaign analysis on distinct problems: average ranks, Friedman
tests, agreement between yardsticks, cost, and unadjusted paired comparisons.

    python analyse_second_campaign.py <campaign_dir> <out_dir>

<campaign_dir> holds output/pshi_<name>/final_summary.csv. Duplicate
configurations (identical results for the PSHI family: the batch-size copies,
the n_w sweep, which the plain-surrogate methods ignore, and the toy-based
copies) are collapsed to one representative. Writes pairs.csv, ranks.csv and
prints every number the paper quotes.
"""
import glob, hashlib, os, sys, collections
import numpy as np, pandas as pd
from scipy import stats

root, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
D = {f.split("/")[-2].replace("pshi_", ""): pd.read_csv(f) for f in sorted(glob.glob(f"{root}/output/pshi_*/final_summary.csv"))}

# ---- distinct problems: one representative per group of identical PSHI results
FAM = ["pshi_jcvar", "pshi_jvar", "pshi_mvar", "pshi_union"]
def sig(d):
    s = d[d.method.isin(FAM)].sort_values(["method", "seed"])[["method", "seed", "final_ehvr_realized_cvar"]]
    return hashlib.md5(s.round(10).to_csv(index=False).encode()).hexdigest()
groups = collections.defaultdict(list)
for k, d in D.items(): groups[sig(d)].append(k)
DISTINCT = sorted(min(v, key=len) for v in groups.values())
WITH_MARS = [k for k in DISTINCT if "mars" in D[k].method.unique()]
print(f"distinct problems: {len(DISTINCT)} ({len(WITH_MARS)} with MARS; {len(DISTINCT)-len(WITH_MARS)} feasibility-weighted, MARS unavailable)")

M = {"cvar": "final_ehvr_realized_cvar", "cvar_c": "final_ehvr_realized_cvar_common",
     "union": "final_ehvr_union_mvar_hv", "mean": "final_ehvr_realized_mean", "mean_c": "final_ehvr_realized_mean_common",
     "joint": "final_ehvr_joint_mvar_hv", "ehvr": "final_ehvr"}
NAMES = {"cvar": "J_CVaR (independent)", "cvar_c": "J_CVaR (common shock)", "union": "union-MVaR (Daulton et al.)",
         "mean": "V_E (independent)", "mean_c": "V_E (common shock)"}
ROBUST = ["pshi_cvar", "pshi_jcvar", "pshi_jvar", "pshi_mvar", "pshi_union", "mars", "worstcase_nehvi"]
STOCH = ["pshi_e", "expectation_nehvi", "qnehvi_nominal"]

def paired(d, a, b, col):
    A = d[d.method == a].set_index("seed")[col]; B = d[d.method == b].set_index("seed")[col]
    i = A.index.intersection(B.index); A, B = A.loc[i].astype(float), B.loc[i].astype(float)
    if len(A) < 3 or (np.all(A == 0) and np.all(B == 0)): return None
    x = (A - B).values
    p = stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0
    return dict(n=len(A), rel=100 * x.mean() / max(abs(B.mean()), 1e-12), better=bool(x.mean() > 0), p=p)

def table(pairs_of, problems, metrics, title):
    print(f"\n=== {title} ===")
    print(f"{'comparison':<30}" + "".join(f"{NAMES[m]:>34}" for m in metrics))
    rows = []
    for a, b in pairs_of:
        line = f"{a+' vs '+b:<30}"
        for m in metrics:
            R = [r for k in problems if (r := paired(D[k], a, b, M[m]))]
            nb = sum(r["better"] for r in R); sp = sum(r["better"] and r["p"] < .05 for r in R); sm = sum((not r["better"]) and r["p"] < .05 for r in R)
            med = np.median([r["rel"] for r in R]) if R else np.nan
            sign_p = stats.binomtest(nb, len(R)).pvalue if R else np.nan
            line += f"{nb:>6}/{len(R):<3}+{sp:<3}-{sm:<3} med{med:>+6.1f}% sgn p{sign_p:>6.3f}"
            rows.append(dict(a=a, b=b, metric=m, problems=len(R), better=nb, sig_plus=sp, sig_minus=sm, median_rel=med, sign_p=sign_p))
        print(line)
    return rows

allrows = []
allrows += table([(m, "mars") for m in ["pshi_cvar", "pshi_jcvar", "pshi_jvar", "pshi_mvar", "pshi_union", "worstcase_nehvi", "pshi_e", "expectation_nehvi", "qnehvi_nominal"]],
                 WITH_MARS, ["cvar", "cvar_c", "union"], "against the reference MARS (better/problems, +sig, -sig, median rel., sign-test p)")
allrows += table([("pshi_cvar", "pshi_e"), ("pshi_jcvar", "pshi_e"), ("pshi_cvar", "qnehvi_nominal"), ("pshi_jcvar", "qnehvi_nominal"), ("pshi_jcvar", "pshi_cvar"), ("pshi_union", "pshi_jcvar")],
                 DISTINCT, ["cvar", "cvar_c", "union"], "robust against stochastic, and between PSHI forms (all distinct problems)")
pd.DataFrame(allrows).to_csv(f"{out}/pairs.csv", index=False)

# ---- average ranks per yardstick (1 = best), Friedman test, on problems with MARS
print("\n=== average rank across problems with MARS (1 = best; means over 20 seeds; ties averaged) ===")
methods = ["pshi_cvar", "pshi_jcvar", "pshi_jvar", "pshi_mvar", "pshi_union", "mars", "worstcase_nehvi", "pshi_e", "expectation_nehvi", "qnehvi_nominal"]
rk = {}
for m in ["cvar", "cvar_c", "union", "mean"]:
    T = pd.DataFrame({k: D[k].groupby("method")[M[m]].mean().reindex(methods) for k in WITH_MARS}).T
    T = T[(T.abs().sum(axis=1) > 0)]
    R = T.rank(axis=1, ascending=False); rk[m] = R.mean()
    fr = stats.friedmanchisquare(*[T[c].values for c in methods]).pvalue
    print(f"{NAMES[m]:<30} problems {len(T):>2}  Friedman p {fr:.1e}  | " + "  ".join(f"{c}:{R[c].mean():.1f}" for c in methods))
pd.DataFrame(rk).to_csv(f"{out}/ranks.csv")

# ---- yardstick disagreement, per problem
taus, same = [], 0
for k in WITH_MARS:
    a = D[k].groupby("method")[M["cvar"]].mean().reindex(methods); b = D[k].groupby("method")[M["union"]].mean().reindex(methods)
    if a.abs().sum() == 0 or b.abs().sum() == 0: continue
    taus.append(stats.kendalltau(a, b).statistic); same += int(a.idxmax() == b.idxmax())
print(f"\nyardstick agreement, J_CVaR vs union-MVaR: median Kendall tau {np.median(taus):.2f} over {len(taus)} problems; same winner on {same}/{len(taus)}")

# ---- cost
cost = pd.concat([D[k].groupby("method").wallclock_total_method_time.mean() / 60 for k in WITH_MARS], axis=1).median(axis=1).round(0)
print("\nmedian minutes per run:", cost.to_dict())
