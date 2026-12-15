#!/usr/bin/env python3
"""Does the tail risk buy a margin where the risk premium is large? (Discussion of the paper.)

The common-shock form PSHI-J_cs optimizes the common-shock CVaR of the realized-front
hypervolume, and the path-wise EHVI with a common shock optimizes its mean (the risk-neutral
V_E under one shared draw). If the tail risk mattered to the optimizer, PSHI-J_cs should gain
on the EHVI where the problem's risk premium under the common shock is large. This script
relates, over the problems on which both ran,

  * the relative difference of PSHI-J_cs to the common-shock EHVI on the common-shock
    path-wise CVaR, 100 (mean A - mean B) / |mean B| over the 20 seeds, with the two-sided
    Wilcoxon signed-rank test paired by seed and the Holm adjustment over the problems, and
  * the problem's premium theta_cs = 1 - J_CVaR^cs / V_E^cs, clipped at 1, as the median over
    every final collection of the campaign on that problem (the replacement rules of
    stage3_tables.py applied: the het_<k> runs, the clamped RMOBO-IU variant, and the
    single-path forms with fixed draws in place of those with position draws).

As in the paper's tables, the difference to an EHVI that scores zero on every seed (MW7) counts as
the largest; a problem on which both score zero is left out.
Prints the Spearman correlation and, on the problems above the median premium, the count of
problems on which PSHI-J_cs is better and its Holm-significant wins and losses; writes the
per-problem table to <out>/theta_cs_vs_pathcs.csv and the summary to <out>/premium_vs_rival.json.

    python premium_vs_rival.py --results <results>/output --out <dir>
"""
import argparse, glob, json, os
import numpy as np, pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
JC, VC = "final_ehvr_realized_cvar_common", "final_ehvr_realized_mean_common"
REALIZED = ["pshi_jcvar", "pshi_jvar", "pshi_cvar", "pshi_mvar", "pshi_e", "path_ehvi"]
CRN = {"expectation_nehvi_1path_crn": "expectation_nehvi_1path", "mvar_nehvi_1path_crn": "mvar_nehvi_1path"}


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for j, i in enumerate(o):
        run = max(run, (m - j) * p[i]); adj[i] = min(1.0, run)
    return adj


def campaign(k):
    """The final collections of problem k after the replacement rules of stage3_tables.py."""
    d = pd.read_csv(f"{a.results}/pshi_{k}/final_summary.csv")
    for pre, methods in (("het_", REALIZED), ("clamp_", ["rmobo_iu"]), ("clamp_iu_", ["rmobo_iu"])):
        f = f"{a.results}/{pre}{k}/final_summary.csv"
        if os.path.exists(f):
            r = pd.read_csv(f); r = r[r.method.isin(methods)].drop_duplicates(["method", "seed"])
            if len(r):
                d = pd.concat([d[~d.method.isin(set(r.method))], r], ignore_index=True)
    for new, old in CRN.items():
        if new in set(d.method):
            d = pd.concat([d[(d.method != old) & (d.method != new)], d[d.method == new].assign(method=old)], ignore_index=True)
    return d


rows = []
for f in sorted(glob.glob(f"{a.results}/abl_pshi_common_*/final_summary.csv")):
    k = os.path.basename(os.path.dirname(f))[len("abl_pshi_common_"):]
    if not os.path.exists(f"{a.results}/pshi_{k}/final_summary.csv"):
        continue
    d = campaign(k)
    if "path_ehvi_cs" not in set(d.method):
        continue
    cs = pd.read_csv(f); cs = cs[cs.method == "pshi_jcvar"].set_index("seed")[JC]
    pe = d[d.method == "path_ehvi_cs"].set_index("seed")[JC]
    i = cs.index.intersection(pe.index); A, B = cs.loc[i].astype(float), pe.loc[i].astype(float)
    if B.mean() == 0 and A.mean() == 0:
        print(f"{k}: both score zero, left out"); continue
    x = (A - B).to_numpy()
    theta = (1 - d[JC] / d[VC].replace(0, np.nan)).clip(upper=1.0)
    # as in the paper's tables, a difference to a comparator at zero on every seed counts as the largest
    rel = 100 * x.mean() / abs(B.mean()) if B.mean() != 0 else np.sign(x.mean()) * np.inf
    rows.append(dict(problem=k, rel=rel, p=stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0,
                     won=int((x > 0).sum()), seeds=len(x), theta_all=float(theta.median())))
T = pd.DataFrame(rows).sort_values("theta_all")
T["q"] = holm(T.p.values)
T.to_csv(f"{a.out}/theta_cs_vs_pathcs.csv", index=False)
rho = stats.spearmanr(T.rel, T.theta_all)
hi = T[T.theta_all > T.theta_all.median()]
S = dict(problems=len(T), spearman=round(float(rho.correlation), 2), spearman_p=round(float(rho.pvalue), 2),
         above_median=len(hi), cs_better=int((hi.rel > 0).sum()),
         holm_plus=int(((hi.rel > 0) & (hi.q < .05)).sum()), holm_minus=int(((hi.rel < 0) & (hi.q < .05)).sum()),
         raw_plus=int(((hi.rel > 0) & (hi.p < .05)).sum()), raw_minus=int(((hi.rel < 0) & (hi.p < .05)).sum()),
         median_rel_above=round(float(hi.rel.median()), 1), zero_rival=sorted(T.problem[np.isinf(T.rel)].tolist()))
json.dump(S, open(f"{a.out}/premium_vs_rival.json", "w"), indent=1)
print(f"{S['problems']} problems; Spearman {S['spearman']} (p = {S['spearman_p']}); on the {S['above_median']} above the median premium "
      f"PSHI-J_cs is better on {S['cs_better']} (Holm {S['holm_plus']}/{S['holm_minus']}, unadjusted {S['raw_plus']}/{S['raw_minus']}), "
      f"median {S['median_rel_above']:+.1f}%")
