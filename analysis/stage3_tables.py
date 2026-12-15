#!/usr/bin/env python3
"""Every table and number of the stage-3 results, from the per-seed final summaries.

Stage 3 extends the second campaign to 54 distinct problems and 32 methods,
with the ten methods of the second campaign unchanged (their rows are the same
runs). This script recomputes, with the definitions of
analyse_second_campaign.py and pairwise_holm.py (two-sided Wilcoxon signed-rank
test per problem, paired by seed; Holm step-down over the problems of one
comparison on one yardstick; relative difference 100 (mean A - mean B) / |mean B|,
median over problems; ranks among the methods present on a problem, averaged
over the problems where not every method scores zero), and writes LaTeX rows
for the paper's tables and a JSON of every number quoted in the text.

    python stage3_tables.py --results <results_dir> --out <out_dir> [--campaign2 <results_dir_of_campaign_2>]

<results_dir> holds pshi_<name>/final_summary.csv and abl_pshi_<variant>_<name>/final_summary.csv,
one folder per configuration (the layout of the campaign zips). Written to <out_dir>:
  tab_ranks_rows.tex          Table 4 (ten methods, problems with MARS, six yardsticks, minutes)
  tab_regime_rows.tex         Table 5 (ranks by regime; PSHI-J against three comparators by regime, Holm)
  tab_ranks_all_rows.tex      supplement: all 32 methods, three yardsticks and minutes
  tab_vsj_rows.tex            supplement: every method against PSHI-J (better/n, Holm +/-, median)
  tab_perproblem_rows.tex     supplement: per-problem means of the ten methods, independent and common shock
  tab_ablation_rows.tex       ablation table (variant x problem: relative difference, seeds won, Wilcoxon p)
  tab_noise_rows.tex          noise sweep on GMM2 (sigma, 2 sigma, 4 sigma)
  text_numbers.json           the numbers of Section 10 and the supplement
  problem_method_means.csv    per-problem means of every method (the input of Figures 2 and S6), replacement rules applied
"""
import argparse, collections, glob, hashlib, json, os, re
import numpy as np, pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--campaign2", default="", help="the second campaign's results, for the n_w sweep configurations (not in stage 3)")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

D = {os.path.basename(os.path.dirname(f)).replace("pshi_", "", 1): pd.read_csv(f)
     for f in sorted(glob.glob(f"{a.results}/pshi_*/final_summary.csv"))
     if not re.search(r"_nw\d+$|_s\d+$", os.path.basename(os.path.dirname(f)))}     # the n_w sweep copies are read by nw_sweep.py; per-seed folders are not configurations
# v2.9.8: runs that replace the stage runs of a method, by rules fixed before those runs, once they are complete
# (every problem and seed on which the method ran): the heteroscedastic check runs (het_<k>, repeated under v2.9.8)
# for the realized-front forms on the three heteroscedastic problems, and the clamped runs of the RMOBO-IU variant
# (clamp_<k> on the eight problems of the clamp check, clamp_iu_<k> on the others), whose clamp check met its rule.
def _replace_from(prefixes, methods, label):
    found = {}
    for k in D:
        for pre in prefixes:
            f = f"{a.results}/{pre}{k}/final_summary.csv"
            if os.path.exists(f):
                r = pd.read_csv(f); r = r[r.method.isin(methods)]
                if len(r): found[k] = pd.concat([found[k], r], ignore_index=True) if k in found else r
    needed = {k for k, d in D.items() if set(d.method) & set(methods)}
    complete = {k for k in found if all(set(found[k].loc[found[k].method == m, "seed"]) >= set(D[k].loc[D[k].method == m, "seed"])
                                        for m in methods if m in set(D[k].method))}
    if label == "het":
        needed = needed & set(found)                       # the check runs cover the three heteroscedastic problems only
    if needed and needed <= complete:
        for k in needed:
            d = D[k]; r = found[k].drop_duplicates(["method", "seed"])
            D[k] = pd.concat([d[~d.method.isin(set(r.method))], r], ignore_index=True)
        print(f"{label}: replacement runs used on {len(needed)} problems")
    elif found:
        print(f"{label}: replacement runs complete on {len(complete & needed)} of {len(needed)} problems; not used yet")
_replace_from(["het_"], ["pshi_jcvar", "pshi_jvar", "pshi_cvar", "pshi_mvar", "pshi_e", "path_ehvi"], "het")
_replace_from(["clamp_", "clamp_iu_"], ["rmobo_iu"], "clamp (RMOBO-IU variant)")
# v2.9.7, fixed before the runs: the expectation and MVaR single-path forms with one fixed
# set of perturbations for every design (SINGLE_PATH_DRAWS="crn") replace the campaign's
# forms, which drew each candidate's perturbations by its position in the batch, in every
# table, once they have run on every problem and seed where those ran (single_path.py).
for _new, _old in {"expectation_nehvi_1path_crn": "expectation_nehvi_1path", "mvar_nehvi_1path_crn": "mvar_nehvi_1path"}.items():
    _with_old = {k for k, d in D.items() if _old in set(d.method)}
    _with_new = {k for k, d in D.items() if _new in set(d.method)
                 and set(d.loc[d.method == _new, "seed"]) >= set(d.loc[d.method == _old, "seed"])}
    if _with_new and _with_old <= _with_new:
        for k in _with_old | _with_new:
            d = D[k]
            D[k] = pd.concat([d[(d.method != _old) & (d.method != _new)], d[d.method == _new].assign(method=_old)], ignore_index=True)
        print(f"{_old}: the runs of {_new} replace it on {len(_with_new)} problems")
    elif _with_new or any(_new in set(d.method) for d in D.values()):
        print(f"{_new}: complete on {len(_with_new)} of the {len(_with_old)} problems of {_old}; not replacing it yet")
FAM = ["pshi_jcvar", "pshi_jvar", "pshi_mvar", "pshi_union"]
def sig(d):
    s = d[d.method.isin(FAM)].sort_values(["method", "seed"])[["method", "seed", "final_ehvr_realized_cvar"]]
    return hashlib.md5(s.round(10).to_csv(index=False).encode()).hexdigest()
groups = collections.defaultdict(list)
for k, d in D.items(): groups[sig(d)].append(k)
DISTINCT = sorted(min(v, key=len) for v in groups.values())
WITH_MARS = [k for k in DISTINCT if "mars" in D[k].method.unique()]
SOFT = [k for k in DISTINCT if k.endswith("_soft")]
LOW = ["toy", "gmm3", "gmm3_a08", "gmm3_a07", "gmm4", "gmm4_a08"]
HIGH = [k for k in WITH_MARS if k not in LOW]
M = {"cvar": "final_ehvr_realized_cvar", "cvar_c": "final_ehvr_realized_cvar_common", "union": "final_ehvr_union_mvar_hv",
     "var": "final_ehvr_realized_var", "joint": "final_ehvr_joint_mvar_hv", "mean": "final_ehvr_realized_mean"}
# per-problem means of every method (the input of Figures 2 and S6 and of analyze_regimes.py), from the same tables as
# every number below, replacement rules included; the format of problem_method_means.py
_PMM = ["final_ehvr_realized_cvar", "final_ehvr_realized_cvar_common", "final_ehvr_union_mvar_hv",
        "final_ehvr_realized_mean", "final_ehvr_realized_mean_common", "wallclock_total_method_time"]
pd.concat([D[k].groupby("method")[_PMM].mean().reset_index().assign(problem=k) for k in DISTINCT], ignore_index=True)[["problem", "method"] + _PMM] \
    .to_csv(f"{a.out}/problem_method_means.csv", index=False)
TEN = ["pshi_jcvar", "pshi_cvar", "pshi_jvar", "pshi_mvar", "pshi_union", "mars", "worstcase_nehvi", "pshi_e", "expectation_nehvi", "qnehvi_nominal"]
LABEL = {"pshi_jcvar": r"\PSHI-J", "pshi_cvar": r"\PSHI-CVaR", "pshi_jvar": r"\PSHI-J (VaR)", "pshi_mvar": r"\PSHI-MVaR", "pshi_union": r"\PSHI-U (union rule)",
         "mars": r"\MARS", "worstcase_nehvi": "worst-case NEHVI", "pshi_e": r"\PSHI-E", "expectation_nehvi": "expectation NEHVI", "qnehvi_nominal": "nominal qNEHVI",
         "mars_ts": r"\MARS-TS variant", "mars_ucb": r"\MARS-UCB variant", "mars_ts_path": r"\MARS-TS", "mars_ucb_chv": r"\MARS-UCB", "mars_multi": r"\MARS, $L=4$ raw Chebyshev", "mars_hv_multi": r"\MARS, $L=4$ hypervolume",
         "mars_multi_norm": r"\MARS, $L=4$",
         "ivar_nehvi": "independent-VaR NEHVI", "qnparego_nominal": "nominal qNParEGO", "exp_qnparego": "expectation qNParEGO", "random": "Sobol",
         "sparego": "sParEGO variant", "rmobo_iu": "RMOBO-IU variant", "ergo_mv": "ERGO", "ergo2_mv": "shared-draw moment NEHVI", "ergo2_ehvi": "ERGO-II", "mv_parego": "mean--deviation ParEGO", "bbox_inatsu": "bounding-box variant",
         "sparego_norm": "sParEGO", "rmobo_iu_al": "RMOBO-IU", "bbox_inatsu_mm": "bounding box", "path_ehvi_cs": "path-wise EHVI, common shock",
         "path_ehvi": "path-wise EHVI", "nehvi_1path": "NEHVI, one path", "expectation_nehvi_1path": "expectation NEHVI, one path",
         "mvar_nehvi_1path": "MVaR-NEHVI, one path", "nsga2": "NSGA-II (oracle)", "nsga2_nominal": "NSGA-II (nominal)", "cma_es": "CMA-ES (oracle)", "diff_evolution": "DE (oracle)",
         # v2.9.8 (pilot; not run in the campaigns read here unless their rows are present)
         "pshi_jcvar_factor": r"\PSHI-F", "pshi_jcvar_robust": r"\PSHI-J (coupling-robust)",
         "ergo2_mv_scalar": "scalar-shock moment NEHVI", "ergo2_mv_tail": "lower-tail moment NEHVI"}
# v2.9.7: the literature block holds the re-implementations and, beside them, the campaign
# variants and stand-ins (named so in the labels); "ours" is the last row of its own block.
GROUPS = [("robust", ["pshi_jcvar", "pshi_jcvar_factor", "pshi_jcvar_robust", "pshi_cvar", "pshi_jvar", "pshi_mvar", "pshi_union", "mars", "mars_ts_path", "mars_ts", "mars_ucb_chv", "mars_ucb", "mars_multi", "mars_multi_norm", "mars_hv_multi", "worstcase_nehvi", "ivar_nehvi", "mvar_nehvi_1path"]),
          ("stochastic or nominal", ["pshi_e", "expectation_nehvi", "expectation_nehvi_1path", "exp_qnparego", "qnehvi_nominal", "nehvi_1path", "qnparego_nominal", "random"]),
          ("literature", ["sparego_norm", "sparego", "rmobo_iu_al", "rmobo_iu", "ergo_mv", "ergo2_ehvi", "mv_parego", "bbox_inatsu_mm", "bbox_inatsu", "path_ehvi", "path_ehvi_cs"]),
          ("ours", ["ergo2_mv", "ergo2_mv_scalar", "ergo2_mv_tail"]),
          ("derivative-free references", ["nsga2", "nsga2_nominal", "cma_es", "diff_evolution"])]
# a method that has not run yet (ergo2_ehvi before its campaign) is dropped from every table, and the field is what ran
_present = set().union(*[set(d.method.unique()) for d in D.values()])
GROUPS = [(g, [m for m in ms if m in _present]) for g, ms in GROUPS]
GROUPS = [(g, ms) for g, ms in GROUPS if ms]
ALL = [m for _, ms in GROUPS for m in ms]
missing = sorted(m for m in LABEL if m not in _present and m not in ("rep_ehvi",))
if missing: print("not in the results (skipped):", ", ".join(missing))
NUM = {}

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for j, i in enumerate(o):
        run = max(run, (m - j) * p[i]); adj[i] = min(1.0, run)
    return adj

def per_problem(a_, b_, col, problems):
    rows = []
    for k in problems:
        d = D[k]
        if a_ not in set(d.method) or b_ not in set(d.method): continue
        A = d[d.method == a_].set_index("seed")[col]; B = d[d.method == b_].set_index("seed")[col]
        i = A.index.intersection(B.index); A, B = A.loc[i].astype(float), B.loc[i].astype(float)
        if len(A) < 3 or (np.all(A == 0) and np.all(B == 0)): continue
        x = (A - B).values; p = stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0
        # a comparator at zero on every seed (MARS on MW7 and SRN under masking) gives an infinite relative
        # difference, which the median places above every finite one; `zero` flags it for the text
        rows.append(dict(problem=k, better=bool(x.mean() > 0), p=p, rel=100 * x.mean() / max(abs(B.mean()), 1e-12), won=int((x > 0).sum()), n_seeds=len(x),
                         zero=bool((B == 0).all())))
    if rows:
        for r, q in zip(rows, holm([r["p"] for r in rows])): r["q"] = q
    return rows

def summarize(rows):
    if not rows: return None
    n = len(rows); nb = sum(r["better"] for r in rows)
    return dict(n=n, better=nb, raw_plus=sum(r["better"] and r["p"] < .05 for r in rows), raw_minus=sum((not r["better"]) and r["p"] < .05 for r in rows),
                holm_plus=sum(r["better"] and r["q"] < .05 for r in rows), holm_minus=sum((not r["better"]) and r["q"] < .05 for r in rows),
                median=float(np.median([r["rel"] for r in rows])), sign_p=float(stats.binomtest(nb, n).pvalue))

def compare(a_, b_, col, problems): return summarize(per_problem(a_, b_, col, problems))

def ranks(methods, problems, col):
    cols = {}
    for k in problems:
        m = D[k].groupby("method")[col].mean().reindex(methods)
        present = m.dropna()
        if present.empty or present.max() <= 0: continue
        cols[k] = (-present).rank().reindex(methods)
    return pd.DataFrame(cols)

def nemenyi_cd(k, n):
    # q_0.05 / sqrt(2): Demsar's (2006) table value for k = 10; for other k (his table stops at
    # k = 10; the field of 32 and a field that grows as v2.9.7's methods arrive) the studentized
    # range with large df, 3.780 for k = 32
    q = {10: 3.164}.get(k)
    if q is None:
        q = float(stats.studentized_range.ppf(0.95, k, 1e5) / np.sqrt(2.0))
    return q * np.sqrt(k * (k + 1) / (6.0 * n))

# minutes per run: the median over the problems that admit MARS of each problem's mean minutes per run
minutes = pd.concat([D[k].groupby("method").wallclock_total_method_time.mean() / 60 for k in WITH_MARS], axis=1).median(axis=1)
# the cost of MARS relative to PSHI-J depends on the statistic: the ratio of the medians above is the most
# favourable to PSHI-J; the ratio of total compute and the median of the per-problem ratios are lower
_mean_min = pd.concat([D[k].groupby("method").wallclock_total_method_time.mean() / 60 for k in WITH_MARS], axis=1)
_tot = pd.concat([D[k].groupby("method").wallclock_total_method_time.sum() for k in WITH_MARS], axis=1).sum(axis=1)
NUM["cost_mars_over_J"] = dict(ratio_of_medians=float(minutes["mars"] / minutes["pshi_jcvar"]),
                               total_compute=float(_tot["mars"] / _tot["pshi_jcvar"]),
                               median_of_problem_ratios=float((_mean_min.loc["mars"] / _mean_min.loc["pshi_jcvar"]).median()))

# ---------------------------------------------------------------- Table 4: field ranks (among all methods present) of the ten methods and the five strongest additions
NUM["distinct"] = len(DISTINCT); NUM["with_mars"] = len(WITH_MARS); NUM["soft"] = len(SOFT)
NUM["runs"] = int(sum(len(D[k]) for k in DISTINCT))
NUM["methods"] = len(ALL)
_rc = ranks(ALL, WITH_MARS, M["cvar_c"]).mean(axis=1)                         # the five best added comparators under the common shock
ADDED = [m for m in _rc.sort_values().index if m not in TEN][:5]
SHOW = TEN + ADDED
rkF, friedF, nprobF = {}, {}, {}
for y in ["cvar", "cvar_c", "var", "joint", "union", "mean"]:
    R = ranks(ALL, WITH_MARS, M[y]); rkF[y] = R.mean(axis=1); nprobF[y] = R.shape[1]
    full = [k for k in R.columns if k != "car_side_impact"]                     # every method present
    T = pd.DataFrame({k: D[k].groupby("method")[M[y]].mean().reindex(ALL) for k in full}).T
    friedF[y] = float(stats.friedmanchisquare(*[T[c].values for c in ALL]).pvalue)
NUM["ranks_field"] = {y: {m: round(float(v), 1) for m, v in rkF[y].items()} for y in rkF}
NUM["ranks_field_problems"] = nprobF; NUM["friedman_field"] = friedF
NUM["nemenyi_cd_field"] = {y: round(float(nemenyi_cd(len(ALL), nprobF[y])), 1) for y in nprobF}
NUM["field_order"] = {y: list(rkF[y].sort_values().index) for y in rkF}
rows = []
blocks = [("robust", ["pshi_jcvar", "pshi_cvar", "pshi_jvar", "pshi_mvar", "pshi_union", "mars", "worstcase_nehvi"]),
          ("stochastic", ["pshi_e", "expectation_nehvi", "qnehvi_nominal"]),
          ("added in", ADDED)]
NUM["added_shown"] = ADDED
for bi, (lead, ms) in enumerate(blocks):
    for j, m in enumerate(ms):
        cells = []
        for y in ["cvar", "cvar_c", "var", "joint", "union", "mean"]:
            v = rkF[y][m]; best = rkF[y][SHOW].idxmin() == m                      # bold: best of the rows shown
            cells.append(rf"\textbf{{{v:.1f}}}" if best else f"{v:.1f}")
        first = {0: ["robust", "", "", "", "", "", ""], 1: ["stochastic", "or nominal", ""], 2: ["added in the", "third campaign", "", "", ""]}[bi][j]
        rows.append(f"{first} & {LABEL[m]} & " + " & ".join(cells) + f" & {minutes[m]:.0f} \\\\")
    if bi < 2: rows.append(r"\midrule")
open(f"{a.out}/tab_ranks_rows.tex", "w").write("\n".join(rows) + "\n")
# the ten-method ranks (the second campaign's comparison), for the record and the supplement
rk, fried, nprob = {}, {}, {}
for y in ["cvar", "cvar_c", "var", "joint", "union", "mean"]:
    R = ranks(TEN, WITH_MARS, M[y]); rk[y] = R.mean(axis=1); nprob[y] = R.shape[1]
    T = pd.DataFrame({k: D[k].groupby("method")[M[y]].mean().reindex(TEN) for k in R.columns}).T
    fried[y] = float(stats.friedmanchisquare(*[T[c].values for c in TEN]).pvalue)
NUM["ranks10"] = {y: {m: round(float(v), 1) for m, v in rk[y].items()} for y in rk}
NUM["ranks10_problems"] = nprob; NUM["friedman10"] = fried
NUM["nemenyi_cd10"] = {y: round(float(nemenyi_cd(10, nprob[y])), 2) for y in nprob}
rows = []
for m in TEN:
    cells = [rf"\textbf{{{rk[y][m]:.1f}}}" if rk[y].idxmin() == m else f"{rk[y][m]:.1f}" for y in ["cvar", "cvar_c", "var", "joint", "union", "mean"]]
    rows.append(f"{LABEL[m]} & " + " & ".join(cells) + f" & {minutes[m]:.0f} \\\\")
    if m == "worstcase_nehvi": rows.append(r"\midrule")
open(f"{a.out}/tab_ranks10_rows.tex", "w").write("\n".join(rows) + "\n")
# field ranks for the figure
pd.DataFrame({y: rkF[y] for y in rkF}).to_csv(f"{a.out}/field_ranks.csv", index_label="method")

# yardstick agreement
taus, same, nk = [], 0, 0
for k in WITH_MARS:
    x = D[k].groupby("method")[M["cvar"]].mean().reindex(TEN); u = D[k].groupby("method")[M["union"]].mean().reindex(TEN)
    if x.abs().sum() == 0 or u.abs().sum() == 0: continue
    taus.append(stats.kendalltau(x, u).statistic); same += int(x.idxmax() == u.idxmax()); nk += 1
NUM["kendall_median"] = round(float(np.median(taus)), 2); NUM["same_winner"] = [same, nk]
# the same over the whole field of the problem (every method that ran on it)
taus, same, nk = [], 0, 0
for k in WITH_MARS:
    x = D[k].groupby("method")[M["cvar"]].mean(); u = D[k].groupby("method")[M["union"]].mean()
    if x.abs().sum() == 0 or u.abs().sum() == 0: continue
    taus.append(stats.kendalltau(x, u).statistic); same += int(x.idxmax() == u.idxmax()); nk += 1
NUM["kendall_median_field"] = round(float(np.median(taus)), 2); NUM["same_winner_field"] = [same, nk]

# ---------------------------------------------------------------- pairwise comparisons quoted in the text
P = {}
for name, (a_, b_, fam) in {"J_vs_mars": ("pshi_jcvar", "mars", WITH_MARS), "J_vs_e": ("pshi_jcvar", "pshi_e", DISTINCT), "J_vs_q": ("pshi_jcvar", "qnehvi_nominal", DISTINCT),
                            "J_vs_cvar": ("pshi_jcvar", "pshi_cvar", DISTINCT), "J_vs_u": ("pshi_jcvar", "pshi_union", DISTINCT), "U_vs_J": ("pshi_union", "pshi_jcvar", DISTINCT),
                            "e_vs_mars": ("pshi_e", "mars", WITH_MARS), "q_vs_mars": ("qnehvi_nominal", "mars", WITH_MARS), "x_vs_mars": ("expectation_nehvi", "mars", WITH_MARS),
                            "mars_vs_J": ("mars", "pshi_jcvar", WITH_MARS)}.items():
    P[name] = {y: compare(a_, b_, M[y], fam) for y in ["cvar", "cvar_c", "union"]}
NUM["pairs"] = P
NUM["minutes"] = {m: round(float(minutes[m])) for m in minutes.index}

# "shared noise moves the ranking": the relative difference of PSHI-J to a comparator rises from independent to common-shock noise
def standing(b_, fam):
    up = n = 0
    for k in fam:
        d = D[k]
        if b_ not in set(d.method): continue
        ri = rc = None
        for col in (M["cvar"], M["cvar_c"]):
            A = d[d.method == "pshi_jcvar"].set_index("seed")[col]; B = d[d.method == b_].set_index("seed")[col]
            i = A.index.intersection(B.index); A, B = A.loc[i].astype(float), B.loc[i].astype(float)
            if len(A) < 3 or (np.all(A == 0) and np.all(B == 0)) or abs(B.mean()) < 1e-12: break
            val = (A.mean() - B.mean()) / abs(B.mean())
            if col == M["cvar"]: ri = val
            else: rc = val
        if ri is None or rc is None: continue
        n += 1; up += int(rc > ri)
    return dict(up=up, n=n, sign_p=float(stats.binomtest(up, n).pvalue))
NUM["standing"] = {"q": standing("qnehvi_nominal", DISTINCT), "e": standing("pshi_e", DISTINCT), "mars": standing("mars", WITH_MARS)}

# ---------------------------------------------------------------- Table 5: regime split (field ranks of the fifteen methods; PSHI-J against four comparators)
reg_rows = []
rk_blk = {}
for blk, block in (("low", LOW), ("high", HIGH)):
    for y in ["cvar", "cvar_c", "union"]:
        rk_blk[(blk, y)] = ranks(ALL, block, M[y]).mean(axis=1)
for bi, (lead, ms) in enumerate(blocks):
    for m in ms:
        cells = []
        for blk in ("low", "high"):
            for y in ["cvar", "cvar_c", "union"]:
                R = rk_blk[(blk, y)]; v = R[m]
                cells.append(rf"\textbf{{{v:.1f}}}" if R[SHOW].idxmin() == m else f"{v:.1f}")   # bold: best of the rows shown
        reg_rows.append(f"{LABEL[m]} & " + " & ".join(cells) + r" \\")
    if bi < 2: reg_rows.append(r"\midrule")
open(f"{a.out}/tab_regime_ranks_rows.tex", "w").write("\n".join(reg_rows) + "\n")   # the rank block alone (supplement)
reg_rows.append(r"\midrule")
reg_rows.append(r"\PSHI-J against & \multicolumn{3}{c}{better (Holm $+$/$-$), median} & \multicolumn{3}{c}{better (Holm $+$/$-$), median} \\")
reg_rows.append(r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}")
pair_rows = []                                                                            # the paired rows alone (main text)
NUM["regime"] = {}
for b_, fam, name in [("mars", WITH_MARS, r"\MARS"), ("ergo2_mv", WITH_MARS, "shared-draw NEHVI"), ("qnehvi_nominal", DISTINCT, "nominal qNEHVI"), ("pshi_e", DISTINCT, r"\PSHI-E")]:
    for y, ylab in [("cvar", "indep.\\ "), ("cvar_c", "common")]:
        rows_ = per_problem("pshi_jcvar", b_, M[y], fam)          # Holm over the whole family, counted by block
        cells = []
        for blk, block in (("low", LOW), ("high", [k for k in fam if k not in LOW])):
            R = [r for r in rows_ if r["problem"] in block]
            nb = sum(r["better"] for r in R); sp = sum(r["better"] and r["q"] < .05 for r in R); sm = sum((not r["better"]) and r["q"] < .05 for r in R)
            med = float(np.median([r["rel"] for r in R])) if R else float("nan")
            Rnz = [r for r in R if not r["zero"]]                              # the median without the zero comparators
            med_nz = float(np.median([r["rel"] for r in Rnz])) if Rnz else float("nan")
            cells.append(rf"\multicolumn{{3}}{{c}}{{{nb}/{len(R)} ({sp}/{sm}), ${med:+.1f}\%$}}")
            NUM["regime"][f"{b_}|{y}|{blk}"] = dict(better=nb, n=len(R), holm_plus=sp, holm_minus=sm, median=round(med, 1),
                                                     median_nonzero=round(med_nz, 1), zero_comparator=sorted(r["problem"] for r in R if r["zero"]))
        reg_rows.append(f"{name}, {ylab} & " + " & ".join(cells) + r" \\")
        pair_rows.append(f"{name}, {ylab} & " + " & ".join(c.replace(r"\multicolumn{3}{c}{", "").rstrip("}") for c in cells) + r" \\")
open(f"{a.out}/tab_regime_rows.tex", "w").write("\n".join(reg_rows) + "\n")
open(f"{a.out}/tab_regime_pairs_rows.tex", "w").write("\n".join(pair_rows) + "\n")
NUM["regime_field_best"] = {f"{blk}|{y}": [str(R.idxmin()), round(float(R.min()), 1), str(R[SHOW].idxmin()), round(float(R[SHOW].min()), 1)]
                            for (blk, y), R in rk_blk.items()}
NUM["regime_ranks_field"] = {f"{y}|{blk}": {m: round(float(v), 1) for m, v in rk_blk[(blk, y)].items() if not np.isnan(v)} for (blk, y) in rk_blk}
NUM["regime_ranks10"] = {f"{y}|{blk}": {m: round(float(v), 1) for m, v in ranks(TEN, block, M[y]).mean(axis=1).items()}
                         for y in ["cvar", "cvar_c", "union"] for blk, block in (("low", LOW), ("high", HIGH))}
NUM["regime_problems"] = {f"{y}|{blk}": int(ranks(TEN, block, M[y]).shape[1]) for y in ["cvar", "cvar_c", "union"] for blk, block in (("low", LOW), ("high", HIGH))}
NUM["m3_full_rank"] = {}
for k in ("penicillin", "vehicle_safety", "car_side_impact", "dtlz1_m3", "dtlz2_m3", "dtlz3_m3", "dtlz4_m3", "dtlz5_m3", "dtlz7_m3"):
    f = D[k]; NUM["m3_full_rank"][k] = {y: round(100 * (f[f.method == "pshi_jcvar"][M[y]].mean() - f[f.method == "mars"][M[y]].mean()) / abs(f[f.method == "mars"][M[y]].mean()), 1)
                                        for y in ["cvar", "cvar_c"]}
# ERGO-II against PSHI-J on every problem, for the text
NUM["ergo_vs_J"] = {y: compare("ergo2_mv", "pshi_jcvar", M[y], WITH_MARS) for y in ["cvar", "cvar_c", "union"]}      # the shared-draw moment NEHVI (registry name ergo2_mv)
NUM["ergo_vs_mars"] = {y: compare("ergo2_mv", "mars", M[y], WITH_MARS) for y in ["cvar", "cvar_c", "union"]}
if "ergo2_ehvi" in ALL:                                                                                                   # ERGO-II itself, once it has run
    NUM["ergo2_ehvi_vs_J"] = {y: compare("ergo2_ehvi", "pshi_jcvar", M[y], WITH_MARS) for y in ["cvar", "cvar_c", "union"]}
    NUM["ergo2_ehvi_vs_sharedraw"] = {y: compare("ergo2_ehvi", "ergo2_mv", M[y], WITH_MARS) for y in ["cvar", "cvar_c", "union"]}

# ---------------------------------------------------------------- supplement: all 32 methods
rows = []; rk_all = {}
for y in ["cvar", "cvar_c", "union"]:
    rk_all[y] = ranks(ALL, WITH_MARS, M[y]).mean(axis=1)
present = pd.concat([D[k].groupby("method").size() for k in WITH_MARS], axis=1).notna().sum(axis=1)
for gname, ms in GROUPS:
    for j, m in enumerate(ms):
        if m not in present.index: continue
        cells = [rf"\textbf{{{rk_all[y][m]:.1f}}}" if rk_all[y].idxmin() == m else f"{rk_all[y][m]:.1f}" for y in ["cvar", "cvar_c", "union"]]
        rows.append(f"{gname if j == 0 else ''} & {LABEL[m]} & " + " & ".join(cells) + f" & {minutes[m]:.0f} & {int(present[m])} \\\\")
    rows.append(r"\midrule")
rows.pop()
open(f"{a.out}/tab_ranks_all_rows.tex", "w").write("\n".join(rows) + "\n")
NUM["ranks32"] = {y: {m: round(float(rk_all[y][m]), 1) for m in ALL if m in rk_all[y].index and not np.isnan(rk_all[y][m])} for y in rk_all}
NUM["ranks32_order_common"] = list(rk_all["cvar_c"].sort_values().index)
NUM["ranks32_order_indep"] = list(rk_all["cvar"].sort_values().index)
NUM["ranks32_order_union"] = list(rk_all["union"].sort_values().index)
NUM["nemenyi_cd32"] = round(float(nemenyi_cd(32, len(WITH_MARS))), 2)

# every method against PSHI-J
rows = []; NUM["vsJ"] = {}
for gname, ms in GROUPS:
    first = True
    for m in ms:
        if m == "pshi_jcvar": continue
        fam = WITH_MARS if m not in D["bc_soft"].method.unique() else DISTINCT
        cells = []
        for y in ["cvar", "cvar_c", "union"]:
            r = compare(m, "pshi_jcvar", M[y], fam)
            if r is None: cells.append("--- & --- & ---"); continue
            cells.append(f"{r['better']}/{r['n']} & {r['holm_plus']}/{r['holm_minus']} & ${r['median']:+.1f}$")
            NUM["vsJ"][f"{m}|{y}"] = r
        rows.append(f"{gname if first else ''} & {LABEL[m]} & " + " & ".join(cells) + r" \\"); first = False
    rows.append(r"\midrule")
rows.pop()
open(f"{a.out}/tab_vsj_rows.tex", "w").write("\n".join(rows) + "\n")

# single-path forms against their exact-surrogate counterparts
NUM["single_path"] = {}
for a_, b_ in [("nehvi_1path", "qnehvi_nominal"), ("expectation_nehvi_1path", "expectation_nehvi"), ("mvar_nehvi_1path", "mars")]:
    NUM["single_path"][f"{a_}|{b_}"] = {y: compare(a_, b_, M[y], DISTINCT) for y in ["cvar", "cvar_c", "union"]}
# the multi-weight MARS forms against MARS
NUM["multi_mars"] = {m: {y: compare(m, "mars", M[y], WITH_MARS) for y in ["cvar", "cvar_c", "union"]} for m in ["mars_multi", "mars_hv_multi", "mars_ts", "mars_ucb"]}
# the literature re-implementations and the derivative-free references: best of each group against PSHI-J under the common shock
# (the rows of tab_vsj carry the detail)

# ---------------------------------------------------------------- per-problem table (ten methods)
def pname(k):
    return k.replace("_", r"\_")
ABL_NAME = {"toy": "ToyRobust", "gmm3": "GMM$_3$", "gmm4": "GMM$_4$", "gmm2": "GMM$_2$", "gmm2_noise4x": r"GMM$_2$, $4\sigma$", "dtlz4": "DTLZ4", "penicillin": "Penicillin", "bc": "c-Branin--Currin"}
rows = []
for y in ["cvar", "cvar_c"]:
    for k in DISTINCT:
        m = D[k].groupby("method")[M[y]].mean().reindex(TEN)
        best = m.idxmax() if m.notna().any() and m.max() > 0 else None
        cells = []
        for meth in TEN:
            v = m[meth]
            if pd.isna(v): cells.append("---")
            else:
                s = f"{v:.3g}" if abs(v) >= 1e5 or abs(v) < 1 else (f"{v:.0f}" if abs(v) >= 100 else (f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}"))
                cells.append(rf"\textbf{{{s}}}" if meth == best else s)
        rows.append(("I" if y == "cvar" else "C", f"{pname(k)} & " + " & ".join(cells) + r" \\"))
open(f"{a.out}/tab_perproblem_rows.tex", "w").write("\n".join(f"% {t}\n{r}" for t, r in rows) + "\n")
open(f"{a.out}/tab_perproblem_indep_rows.tex", "w").write("\n".join(r for t, r in rows if t == "I") + "\n")
open(f"{a.out}/tab_perproblem_common_rows.tex", "w").write("\n".join(r for t, r in rows if t == "C") + "\n")

# ---------------------------------------------------------------- commutation on the campaign's collections: U_VaR <= Q_VaR <= J_VaR
allruns = pd.concat([D[k].assign(problem=k) for k in DISTINCT])
ok = allruns[(allruns[M["union"]] > 0) & (allruns[M["joint"]] > 0) & (allruns[M["var"]] > 0)]
m3 = ok[ok.problem.str.contains("gmm3|gmm4|penicillin|vehicle|car_side|_m3")]
NUM["commutation_M3"] = dict(runs=int(len(m3)), U_le_Q=float((m3[M["union"]] <= m3[M["joint"]] * (1 + 1e-9)).mean()), Q_le_J=float((m3[M["joint"]] <= m3[M["var"]] * (1 + 1e-9)).mean()),
                             credit_QU_median_pct=float((100 * (m3[M["joint"]] - m3[M["union"]]) / m3[M["union"]]).median()))
# with two objectives the union score is exact (union_mvar_hv_exact_2d) and Q is the radial estimate on sampled
# directions, so Q's Monte Carlo error can put it below U; with three or more both use the same directions
m2 = ok[~ok.problem.str.contains("gmm3|gmm4|penicillin|vehicle|car_side|_m3")]
_v = m2[m2[M["union"]] > m2[M["joint"]] * (1 + 1e-9)]
NUM["commutation_M2"] = dict(runs=int(len(m2)), U_gt_Q=int(len(_v)), U_gt_Q_share=float(len(_v) / max(len(m2), 1)),
                             median_excess_pct=float((100 * (_v[M["union"]] / _v[M["joint"]] - 1)).median()) if len(_v) else 0.0)
NUM["commutation"] = dict(runs=int(len(allruns)), positive=int(len(ok)),
                          U_le_Q=float((ok[M["union"]] <= ok[M["joint"]] * (1 + 1e-9)).mean()),
                          Q_le_J=float((ok[M["joint"]] <= ok[M["var"]] * (1 + 1e-9)).mean()),
                          credit_QU_median_pct=float((100 * (ok[M["joint"]] - ok[M["union"]]) / ok[M["union"]]).median()),
                          credit_JQ_median_pct=float((100 * (ok[M["var"]] - ok[M["joint"]]) / ok[M["joint"]]).median()))

# ---------------------------------------------------------------- noise sweep: GMM2 at sigma, 2 sigma, 4 sigma
def one(a_, b_, col, stem):
    r = per_problem(a_, b_, col, [stem])
    return r[0] if r else dict(rel=float("nan"), won=0, n_seeds=0, p=float("nan"))
rows = []; NUM["noise"] = {}
for stem, lab in [("gmm2", r"$\sigma$"), ("gmm2_noise2x", r"$2\sigma$"), ("gmm2_noise4x", r"$4\sigma$")]:
    d = D[stem]
    qi, q = one("pshi_jcvar", "qnehvi_nominal", M["cvar"], stem), one("pshi_jcvar", "qnehvi_nominal", M["cvar_c"], stem)
    w, wc = one("pshi_cvar", "worstcase_nehvi", M["cvar"], stem), one("pshi_cvar", "worstcase_nehvi", M["cvar_c"], stem)
    jm, jmi = one("pshi_jcvar", "mars", M["cvar_c"], stem), one("pshi_jcvar", "mars", M["cvar"], stem)
    prem = (1 - d[M["cvar"]] / d[M["mean"]].replace(0, np.nan)).clip(upper=1.0)
    NUM["noise"][stem] = dict(J_vs_q_indep=qi, J_vs_q_common=q, cvar_vs_wc_indep=w, cvar_vs_wc_common=wc, J_vs_mars_indep=jmi, J_vs_mars_common=jm,
                             premium_median=float(prem.median()), premium_by_method={m: float(prem[d.method == m].median()) for m in TEN},
                             means={m: {y: float(d[d.method == m][M[y]].mean()) for y in ["cvar", "cvar_c", "union", "mean"]} for m in TEN})
    def cell(r): return f"${r['rel']:+.1f}$ ({r['won']}/{r['n_seeds']})" + (r"$^{*}$" if r['p'] < .05 else "")
    rows.append(f"{lab} & {prem.median():.3f} & {cell(qi)} & {cell(q)} & {cell(jmi)} & {cell(jm)} & {cell(w)} & {cell(wc)} \\\\")
open(f"{a.out}/tab_noise_rows.tex", "w").write("\n".join(rows) + "\n")

# ---------------------------------------------------------------- ablations: every variant against the campaign's PSHI-J, by seed
VAR = [("L1", "$L=1$"), ("cheb", "Chebyshev degree one"), ("simplex", "simplex directions"), ("dirichlet", "Dirichlet directions"), ("simplex_iw", "weighted simplex"), ("common", "common-shock acquisition")]
ABL_PROBLEMS = ["toy", "gmm3", "gmm4", "gmm2", "gmm2_noise4x", "dtlz4", "penicillin", "bc"]
ABL_LOW = ["toy", "gmm3", "gmm4"]
abl = {}
for f in glob.glob(f"{a.results}/abl_pshi_*/final_summary.csv"):
    stem = os.path.basename(os.path.dirname(f))
    m = re.match(r"abl_pshi_(L1|cheb|simplex_iw|simplex|dirichlet|common|capped(?:_q|_m2)?)_(.+)$", stem)
    if m: abl[(m.group(1), m.group(2))] = pd.read_csv(f)
rows = []; NUM["ablation"] = {}
for v, vlab in VAR:
    cells = []
    for k in ABL_PROBLEMS:
        if (v, k) not in abl or k not in D: cells.append("---"); continue
        A = abl[(v, k)]; A = A[A.method == "pshi_jcvar"].set_index("seed"); B = D[k][D[k].method == "pshi_jcvar"].set_index("seed")
        i = A.index.intersection(B.index)
        res = {}
        for y in ["cvar", "union"]:
            x = (A.loc[i, M[y]] - B.loc[i, M[y]]).astype(float).values
            p = stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0
            res[y] = dict(rel=100 * x.mean() / max(abs(B.loc[i, M[y]].mean()), 1e-12), won=int((x > 0).sum()), n=len(x), p=float(p))
        NUM["ablation"][f"{v}|{k}"] = res
        r = res["cvar"]; mark = r"^{*}" if r["p"] < .05 else ""
        cells.append(f"${r['rel']:+.1f}{mark}$ ({r['won']})")
    rows.append(f"{vlab} & " + " & ".join(cells) + r" \\")
open(f"{a.out}/tab_ablation_rows.tex", "w").write("\n".join(rows) + "\n")
# the union-yardstick version of the same table
rows = []
for v, vlab in VAR:
    cells = []
    for k in ABL_PROBLEMS:
        r = NUM["ablation"].get(f"{v}|{k}", {}).get("union")
        if r is None: cells.append("---"); continue
        mark = r"^{*}" if r["p"] < .05 else ""
        cells.append(f"${r['rel']:+.1f}{mark}$ ({r['won']})")
    rows.append(f"{vlab} & " + " & ".join(cells) + r" \\")
open(f"{a.out}/tab_ablation_union_rows.tex", "w").write("\n".join(rows) + "\n")
NUM["ablation_regime"] = {}
for v, _ in VAR:
    lo = [NUM["ablation"][f"{v}|{k}"]["cvar"]["rel"] for k in ABL_LOW if f"{v}|{k}" in NUM["ablation"]]
    hi = [NUM["ablation"][f"{v}|{k}"]["cvar"]["rel"] for k in ABL_PROBLEMS if k not in ABL_LOW and f"{v}|{k}" in NUM["ablation"]]
    sig_lo = sum(NUM["ablation"][f"{v}|{k}"]["cvar"]["p"] < .05 and NUM["ablation"][f"{v}|{k}"]["cvar"]["rel"] < 0 for k in ABL_LOW if f"{v}|{k}" in NUM["ablation"])
    sig_hi = sum(NUM["ablation"][f"{v}|{k}"]["cvar"]["p"] < .05 and NUM["ablation"][f"{v}|{k}"]["cvar"]["rel"] < 0 for k in ABL_PROBLEMS if k not in ABL_LOW and f"{v}|{k}" in NUM["ablation"])
    NUM["ablation_regime"][v] = dict(low_median=float(np.median(lo)) if lo else None, high_median=float(np.median(hi)) if hi else None,
                                     low_losses=int(sum(x < 0 for x in lo)), high_losses=int(sum(x < 0 for x in hi)), low_sig=int(sig_lo), high_sig=int(sig_hi),
                                     low_n=len(lo), high_n=len(hi))

# ---------------------------------------------------------------- the common-shock acquisition against the field, on the ablation problems
NUM["common_variant"] = {}
rows = []
for k in ABL_PROBLEMS:
    if ("common", k) not in abl: continue
    Av = abl[("common", k)]; Av = Av[Av.method == "pshi_jcvar"].set_index("seed")
    cells = []
    for other in ["pshi_jcvar", "ergo2_mv", "bbox_inatsu", "mars_ucb", "rmobo_iu", "mars", "qnehvi_nominal"]:
        B = D[k][D[k].method == other].set_index("seed"); i = Av.index.intersection(B.index)
        res = {}
        for y in ["cvar_c", "cvar"]:
            x = (Av.loc[i, M[y]] - B.loc[i, M[y]]).astype(float).values
            p = stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0
            res[y] = dict(rel=100 * x.mean() / max(abs(B.loc[i, M[y]].mean()), 1e-12), won=int((x > 0).sum()), n=len(x), p=float(p))
        NUM["common_variant"][f"{k}|{other}"] = res
        r = res["cvar_c"]; ri = res["cvar"]
        cells.append(f"${r['rel']:+.0f}{'^{*}' if r['p'] < .05 else ''}$ / ${ri['rel']:+.0f}{'^{*}' if ri['p'] < .05 else ''}$")
    rows.append(f"{ABL_NAME.get(k, pname(k))} & " + " & ".join(cells) + r" \\")
open(f"{a.out}/tab_common_rows.tex", "w").write("\n".join(rows) + "\n")
# the ablation table under the common-shock yardstick as well
rows = []
for v, vlab in VAR:
    cells = []
    for k in ABL_PROBLEMS:
        if (v, k) not in abl: cells.append("---"); continue
        A_ = abl[(v, k)]; A_ = A_[A_.method == "pshi_jcvar"].set_index("seed"); B = D[k][D[k].method == "pshi_jcvar"].set_index("seed"); i = A_.index.intersection(B.index)
        x = (A_.loc[i, M["cvar_c"]] - B.loc[i, M["cvar_c"]]).astype(float).values; p = stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0
        NUM["ablation"][f"{v}|{k}"]["cvar_c"] = dict(rel=100 * x.mean() / max(abs(B.loc[i, M["cvar_c"]].mean()), 1e-12), won=int((x > 0).sum()), n=len(x), p=float(p))
        r = NUM["ablation"][f"{v}|{k}"]["cvar_c"]
        cells.append(f"${r['rel']:+.1f}{'^{*}' if r['p'] < .05 else ''}$ ({r['won']})")
    rows.append(f"{vlab} & " + " & ".join(cells) + r" \\")
open(f"{a.out}/tab_ablation_common_rows.tex", "w").write("\n".join(rows) + "\n")

# ---------------------------------------------------------------- risk premium of the final collections
allruns = pd.concat([D[k].assign(problem=k) for k in DISTINCT])
theta = 1 - allruns[M["cvar"]] / allruns[M["mean"]].replace(0, np.nan)
theta = theta.clip(upper=1.0)
per_problem_med = theta.groupby(allruns.problem).median()
NUM["premium"] = dict(collections=int(theta.notna().sum()), median=float(theta.median()), upper_quartile=float(theta.quantile(.75)), p90=float(theta.quantile(.9)),
                      below_010=int((per_problem_med < 0.10).sum()), problems=int(per_problem_med.notna().sum()), equal_one=sorted(per_problem_med[per_problem_med >= 0.999].index.tolist()),
                      pshi_jcvar_median=float(theta[allruns.method == "pshi_jcvar"].median()), pshi_e_median=float(theta[allruns.method == "pshi_e"].median()))
# where the per-problem median premium is 1: the share of final collections whose worst tenth of builds scores zero
NUM["premium"]["tail_zero_share"] = {k: float((D[k][M["cvar"]] == 0).mean()) for k in NUM["premium"]["equal_one"]}
# the premium under the common shock (supplement Section S4.6): theta_cs = 1 - J_CVaR / V_E, both under one shared draw
if "final_ehvr_realized_mean_common" in allruns:
    theta_c = (1 - allruns[M["cvar_c"]] / allruns["final_ehvr_realized_mean_common"].replace(0, np.nan)).clip(upper=1.0)
    ppc = theta_c.groupby(allruns.problem).median()
    NUM["premium_common"] = dict(collections=int(theta_c.notna().sum()), median=float(theta_c.median()),
                                 below_010=int((ppc < 0.10).sum()), problems=int(ppc.notna().sum()),
                                 equal_one=sorted(ppc[ppc >= 0.999].index.tolist()),
                                 above_independent=float((theta_c > theta).mean()),
                                 above_independent_defined=float((theta_c > theta)[theta_c.notna() & theta.notna()].mean()),
                                 Vc_below_Vi=float((allruns["final_ehvr_realized_mean_common"] < allruns[M["mean"]]).mean()),
                                 Jc_below_Ji=float((allruns[M["cvar_c"]] < allruns[M["cvar"]]).mean()))

# ---------------------------------------------------------------- the common-shock form on the whole suite (v2.9.7, read 25 Oct 2026)
# abl_pshi_common_<k>/final_summary.csv holds pshi_jcvar run with PSHI_NOISE_COUPLING=common on the campaign's
# seeds and initial designs. The rule fixed before the run (main text, "The coupling the acquisition assumes
# has to match the yardstick"): if it beats the independent form under the common shock on a majority of the
# problems with more Holm-significant wins than losses, it is the recommended form for shared implementation
# noise; if the same holds against the shared-draw moment NEHVI, it replaces the independent form as the main
# method. The tables of the field above are untouched: the form is compared with the field and inserted into
# the rank tables as a 33rd method, and D is restored afterwards.
CS = {}
for k in D:
    f = f"{a.results}/abl_pshi_common_{k}/final_summary.csv"
    if os.path.isfile(f):
        c = pd.read_csv(f); CS[k] = c[c.method == "pshi_jcvar"].assign(method="pshi_jcvar_cs")
NUM["cs_suite"] = {}
if CS:
    CSM = "pshi_jcvar_cs"; CS_LABEL = r"\PSHIJcs"
    _D_field = D
    D = {k: (pd.concat([_D_field[k], CS[k]], ignore_index=True) if k in CS else _D_field[k]) for k in _D_field}
    CS_COMP = [("pshi_jcvar", r"\PSHI-J (independent)"), ("ergo2_mv", "shared-draw NEHVI"), ("mars", r"\MARS"), ("mars_ucb", r"\MARS-UCB variant"),
               ("qnehvi_nominal", "nominal qNEHVI"), ("pshi_e", r"\PSHI-E"), ("expectation_nehvi", "expectation NEHVI"), ("ivar_nehvi", "independent-VaR NEHVI"),
               ("bbox_inatsu", "bounding-box variant"), ("rmobo_iu", "RMOBO-IU variant")]
    NUM["cs_suite"]["problems"] = len(CS)
    NUM["cs_suite"]["pairs"] = {}
    cs_rows = []
    for other, olab in CS_COMP:
        for y, ylab in [("cvar_c", "common"), ("cvar", "indep.\\ "), ("union", "union")]:
            rows_ = per_problem(CSM, other, M[y], DISTINCT)          # Holm over every problem of the comparison, counted by block
            cells = []
            for blk, block in (("all", DISTINCT), ("low", LOW), ("high", [k for k in DISTINCT if k not in LOW])):
                R = [r for r in rows_ if r["problem"] in block]
                nb = sum(r["better"] for r in R); sp = sum(r["better"] and r["q"] < .05 for r in R); sm = sum((not r["better"]) and r["q"] < .05 for r in R)
                med = float(np.median([r["rel"] for r in R])) if R else float("nan")
                Rnz = [r for r in R if not r["zero"]]
                med_nz = float(np.median([r["rel"] for r in Rnz])) if Rnz else float("nan")
                NUM["cs_suite"]["pairs"][f"{other}|{y}|{blk}"] = dict(better=nb, n=len(R), holm_plus=sp, holm_minus=sm, median=round(med, 1), median_nonzero=round(med_nz, 1),
                                                                       sign_p=float(stats.binomtest(nb, len(R)).pvalue) if R else None,
                                                                       zero_comparator=sorted(r["problem"] for r in R if r["zero"]))
                cells.append(f"{nb}/{len(R)} ({sp}/{sm}), ${med:+.1f}\\%$")
            cs_rows.append(f"{olab if y == 'cvar_c' else ''} & {ylab} & " + " & ".join(cells) + r" \\")
    open(f"{a.out}/tab_cs_suite_rows.tex", "w").write("\n".join(cs_rows) + "\n")
    def _clause(other):
        r = NUM["cs_suite"]["pairs"][f"{other}|cvar_c|all"]
        return bool(2 * r["better"] > r["n"] and r["holm_plus"] > r["holm_minus"])
    NUM["cs_suite"]["rule"] = dict(recommended_for_shared_noise=_clause("pshi_jcvar"), replaces_main_method=_clause("pshi_jcvar") and _clause("ergo2_mv"))
    # inserted into the field as a 33rd method: average ranks on the six yardsticks (problems that admit MARS) and by regime
    ALL33 = ALL + [CSM]
    rk33 = {y: ranks(ALL33, WITH_MARS, M[y]).mean(axis=1) for y in ["cvar", "cvar_c", "var", "joint", "union", "mean"]}
    NUM["cs_suite"]["rank33"] = {y: dict(cs=round(float(rk33[y][CSM]), 1), position=int((rk33[y] < rk33[y][CSM]).sum()) + 1, field=len(ALL33),
                                         independent=round(float(rk33[y]["pshi_jcvar"]), 1), independent_position=int((rk33[y] < rk33[y]["pshi_jcvar"]).sum()) + 1,
                                         first=str(rk33[y].idxmin()), first_rank=round(float(rk33[y].min()), 1),
                                         problems=int(ranks(ALL33, WITH_MARS, M[y]).shape[1])) for y in rk33}
    NUM["cs_suite"]["order33_common"] = list(rk33["cvar_c"].sort_values().index)
    NUM["cs_suite"]["rank33_regime"] = {f"{y}|{blk}": dict(cs=round(float(R[CSM]), 1), position=int((R < R[CSM]).sum()) + 1, independent=round(float(R["pshi_jcvar"]), 1),
                                                          first=str(R.idxmin()), first_rank=round(float(R.min()), 1))
                                        for y in ["cvar", "cvar_c", "union"] for blk, block in (("low", LOW), ("high", HIGH)) for R in [ranks(ALL33, block, M[y]).mean(axis=1)]}
    _cs_min = pd.concat([CS[k].wallclock_total_method_time.mean() / 60 for k in WITH_MARS if k in CS], axis=0) if False else \
        pd.Series({k: CS[k].wallclock_total_method_time.mean() / 60 for k in WITH_MARS if k in CS})
    NUM["cs_suite"]["minutes"] = round(float(_cs_min.median()), 1)
    # rows for the tables: the main rank table (six yardsticks and minutes), the supplement's 32-method table (three yardsticks, minutes, problems),
    # the regime rank block (three yardsticks by block) and the regime pair rows (against MARS, the shared-draw NEHVI and the independent form)
    cells = [f"{rk33[y][CSM]:.1f}" for y in ["cvar", "cvar_c", "var", "joint", "union", "mean"]]
    open(f"{a.out}/tab_ranks_cs_row.tex", "w").write(f"inserted & {CS_LABEL} & " + " & ".join(cells) + f" & {_cs_min.median():.0f} \\\\\n")
    open(f"{a.out}/tab_ranks_all_cs_row.tex", "w").write(f"inserted & {CS_LABEL} & " + " & ".join(f"{rk33[y][CSM]:.1f}" for y in ["cvar", "cvar_c", "union"]) + f" & {_cs_min.median():.0f} & {len(_cs_min)} \\\\\n")
    cells = [f"{ranks(ALL33, block, M[y]).mean(axis=1)[CSM]:.1f}" for blk, block in (("low", LOW), ("high", HIGH)) for y in ["cvar", "cvar_c", "union"]]
    open(f"{a.out}/tab_regime_ranks_cs_row.tex", "w").write(f"{CS_LABEL} (inserted) & " + " & ".join(cells) + " \\\\\n")
    pair_rows = []
    for other, olab in [("mars", r"\MARS"), ("ergo2_mv", "shared-draw NEHVI"), ("pshi_jcvar", r"\PSHI-J (independent)")]:
        for y, ylab in [("cvar", "indep.\\ "), ("cvar_c", "common")]:
            cells = []
            for blk in ("low", "high"):
                r = NUM["cs_suite"]["pairs"][f"{other}|{y}|{blk}"]
                cells.append(f"{r['better']}/{r['n']} ({r['holm_plus']}/{r['holm_minus']}), ${r['median']:+.1f}\\%$")
            pair_rows.append(f"{olab}, {ylab} & " + " & ".join(cells) + r" \\")
    open(f"{a.out}/tab_regime_cs_rows.tex", "w").write("\n".join(pair_rows) + "\n")
    D = _D_field
    r1 = NUM["cs_suite"]["pairs"]["pshi_jcvar|cvar_c|all"]; r2 = NUM["cs_suite"]["pairs"]["ergo2_mv|cvar_c|all"]
    print(f"common-shock form on {len(CS)} problems: beats the independent form under the common shock on {r1['better']}/{r1['n']} (Holm {r1['holm_plus']}/{r1['holm_minus']}), "
          f"the shared-draw NEHVI on {r2['better']}/{r2['n']} ({r2['holm_plus']}/{r2['holm_minus']}); rule: {NUM['cs_suite']['rule']}")


# ---------------------------------------------------------------- the shared-factor form PSHI-F (v2.9.8, read 2 November 2026)
# pilot_factor_<variant>_<k>/final_summary.csv: f050 is PSHI-F at share 0.5 on every problem of the paper whose
# perturbation law is a zero-mean Gaussian (the two DiscBrake problems, uniform noise, are left out); f025, f075,
# the coupling-robust form and the scalar and lower-tail shared-draw moment NEHVI ran on the eight ablation problems
# (make_factor_pilot_configs.py --suite). The factor yardstick, the path-wise CVaR under the shared-factor model at
# share 0.5, is the column final_ehvr_realized_cvar_factor, written for the field by build_rescored_results.py
# --factor-share 0.5 (evaluation of the stored final collections). The rules fixed before the runs (R1 to R4,
# docstring of make_factor_pilot_configs.py) are read here with this script's conventions and, independently, by
# report_factor_pilot.py. The tables of the field above are untouched: the factor yardstick is added as a column of
# its own, PSHI-F is inserted into the rank tables as a 41st method, and D is restored afterwards.
M["cvar_f"] = "final_ehvr_realized_cvar_factor"
FP = {}                                                                   # variant -> {problem: rows}
for f in sorted(glob.glob(f"{a.results}/pilot_factor_*/final_summary.csv")):
    stem = os.path.basename(os.path.dirname(f))[len("pilot_factor_"):]
    var, k = stem.split("_", 1)
    if k in D:
        FP.setdefault(var, {})[k] = pd.read_csv(f)
NUM["factor"] = {}
_has_f = all(M["cvar_f"] in D[k] and D[k][M["cvar_f"]].notna().any() for k in DISTINCT if k in FP.get("f050", {}))
if FP.get("f050") and _has_f:
    FM = "pshi_jcvar_factor"; F_LABEL = r"\PSHI-F"; YF = ["cvar", "cvar_c", "cvar_f", "union"]
    F_PROBLEMS = sorted(FP["f050"])
    F_MARS = [k for k in WITH_MARS if k in FP["f050"]]
    NUM["factor"]["problems"] = len(F_PROBLEMS); NUM["factor"]["problems_with_mars"] = len(F_MARS)
    NUM["factor"]["left_out"] = sorted(k for k in DISTINCT if k not in FP["f050"])
    # the field on the factor yardstick (every method's stored collection, re-scored), on the problems with the column
    _FY = [k for k in WITH_MARS if M["cvar_f"] in D[k] and D[k][M["cvar_f"]].notna().any()]
    NUM["factor"]["field_problems"] = len(_FY)
    Rf = ranks(ALL, _FY, M["cvar_f"]); rkF["cvar_f"] = Rf.mean(axis=1); nprobF["cvar_f"] = Rf.shape[1]
    _full = [k for k in Rf.columns if k != "car_side_impact"]
    _T = pd.DataFrame({k: D[k].groupby("method")[M["cvar_f"]].mean().reindex(ALL) for k in _full}).T
    friedF["cvar_f"] = float(stats.friedmanchisquare(*[_T[c].values for c in ALL]).pvalue)
    NUM["ranks_field"]["cvar_f"] = {m: round(float(v), 1) for m, v in rkF["cvar_f"].items()}
    NUM["ranks_field_problems"]["cvar_f"] = nprobF["cvar_f"]; NUM["friedman_field"]["cvar_f"] = friedF["cvar_f"]
    NUM["nemenyi_cd_field"]["cvar_f"] = round(float(nemenyi_cd(len(ALL), nprobF["cvar_f"])), 1)
    NUM["field_order"]["cvar_f"] = list(rkF["cvar_f"].sort_values().index)
    R10f = ranks(TEN, _FY, M["cvar_f"]); rk["cvar_f"] = R10f.mean(axis=1)
    NUM["ranks10"]["cvar_f"] = {m: round(float(v), 1) for m, v in rk["cvar_f"].items()}
    NUM["ranks10_problems"]["cvar_f"] = R10f.shape[1]
    # the rank tables with the factor column (Table 4 and the supplement's table of the field; the files without
    # the column are kept as written above)
    YT = ["cvar", "cvar_c", "cvar_f", "var", "joint", "union", "mean"]
    rows = []
    for bi, (lead, ms) in enumerate(blocks):
        for j, m in enumerate(ms):
            cells = [rf"\textbf{{{rkF[y][m]:.1f}}}" if rkF[y][SHOW].idxmin() == m else f"{rkF[y][m]:.1f}" for y in YT]
            first = {0: ["robust", "", "", "", "", "", ""], 1: ["stochastic", "or nominal", ""], 2: ["added in the", "third campaign", "", "", ""]}[bi][j]
            rows.append(f"{first} & {LABEL[m]} & " + " & ".join(cells) + f" & {minutes[m]:.0f} \\\\")
        if bi < 2: rows.append(r"\midrule")
    open(f"{a.out}/tab_ranks_rows_f.tex", "w").write("\n".join(rows) + "\n")
    rows = []
    for m in TEN:
        cells = [rf"\textbf{{{rk[y][m]:.1f}}}" if rk[y].idxmin() == m else f"{rk[y][m]:.1f}" for y in YT]
        rows.append(f"{LABEL[m]} & " + " & ".join(cells) + f" & {minutes[m]:.0f} \\\\")
        if m == "worstcase_nehvi": rows.append(r"\midrule")
    open(f"{a.out}/tab_ranks10_rows_f.tex", "w").write("\n".join(rows) + "\n")
    rows = []
    for gname, ms in GROUPS:
        for j, m in enumerate(ms):
            if m not in present.index: continue
            cells = [rf"\textbf{{{rk_all[y][m]:.1f}}}" if rk_all[y].idxmin() == m else f"{rk_all[y][m]:.1f}" for y in ["cvar", "cvar_c"]]
            cells.append(rf"\textbf{{{rkF['cvar_f'][m]:.1f}}}" if rkF["cvar_f"].idxmin() == m else f"{rkF['cvar_f'][m]:.1f}")
            cells.append(rf"\textbf{{{rk_all['union'][m]:.1f}}}" if rk_all["union"].idxmin() == m else f"{rk_all['union'][m]:.1f}")
            rows.append(f"{gname if j == 0 else ''} & {LABEL[m]} & " + " & ".join(cells) + f" & {minutes[m]:.0f} & {int(present[m])} \\\\")
        rows.append(r"\midrule")
    rows.pop()
    open(f"{a.out}/tab_ranks_all_rows_f.tex", "w").write("\n".join(rows) + "\n")
    pd.DataFrame({y: rkF[y] for y in rkF}).to_csv(f"{a.out}/field_ranks.csv", index_label="method")
    # PSHI-F (0.5) and the forms of the pilot beside the field and beside the common-shock form
    _D_field = D
    D = {k: pd.concat([_D_field[k]] + ([CS[k]] if k in CS else []) + ([FP["f050"][k]] if k in FP["f050"] else []), ignore_index=True) for k in _D_field}
    F_COMP = [("pshi_jcvar", r"\PSHI-J (independent)"), ("pshi_jcvar_cs", r"\PSHIJcs"), ("ergo2_mv", "shared-draw NEHVI"), ("path_ehvi_cs", "path-wise EHVI, common shock"),
              ("mars", r"\MARS"), ("mars_ucb", r"\MARS-UCB variant"), ("qnehvi_nominal", "nominal qNEHVI"), ("pshi_e", r"\PSHI-E"), ("expectation_nehvi", "expectation NEHVI"),
              ("ivar_nehvi", "independent-VaR NEHVI"), ("bbox_inatsu", "bounding-box variant"), ("rmobo_iu", "RMOBO-IU variant")]
    NUM["factor"]["pairs"] = {}
    f_rows = []
    for other, olab in F_COMP:
        for y, ylab in [("cvar_f", "factor"), ("cvar", "indep.\\ "), ("cvar_c", "common"), ("union", "union")]:
            rows_ = per_problem(FM, other, M[y], F_PROBLEMS)             # Holm over every problem of the comparison, counted by block
            cells = []
            for blk, block in (("all", DISTINCT), ("low", LOW), ("high", [k for k in DISTINCT if k not in LOW])):
                R = [r for r in rows_ if r["problem"] in block]
                nb = sum(r["better"] for r in R); sp = sum(r["better"] and r["q"] < .05 for r in R); sm = sum((not r["better"]) and r["q"] < .05 for r in R)
                med = float(np.median([r["rel"] for r in R])) if R else float("nan")
                NUM["factor"]["pairs"][f"{other}|{y}|{blk}"] = dict(better=nb, n=len(R), holm_plus=sp, holm_minus=sm, median=round(med, 1),
                                                                     sign_p=float(stats.binomtest(nb, len(R)).pvalue) if R else None,
                                                                     zero_comparator=sorted(r["problem"] for r in R if r["zero"]))
                cells.append(f"{nb}/{len(R)} ({sp}/{sm}), ${med:+.1f}\\%$")
            f_rows.append(f"{olab if y == 'cvar_f' else ''} & {ylab} & " + " & ".join(cells) + r" \\")
    open(f"{a.out}/tab_f_suite_rows.tex", "w").write("\n".join(f_rows) + "\n")
    # inserted into the field as a 41st method (the common-shock form is inserted the same way, separately)
    ALL41 = ALL + [FM]
    rk41 = {y: ranks(ALL41, F_MARS, M[y]).mean(axis=1) for y in YT}
    NUM["factor"]["rank41"] = {y: dict(f=round(float(rk41[y][FM]), 1), position=int((rk41[y] < rk41[y][FM]).sum()) + 1, field=len(ALL41),
                                       independent=round(float(rk41[y]["pshi_jcvar"]), 1), independent_position=int((rk41[y] < rk41[y]["pshi_jcvar"]).sum()) + 1,
                                       first=str(rk41[y].idxmin()), first_rank=round(float(rk41[y].min()), 1),
                                       problems=int(ranks(ALL41, F_MARS, M[y]).shape[1])) for y in rk41}
    NUM["factor"]["order41"] = {y: list(rk41[y].sort_values().index) for y in ["cvar", "cvar_c", "cvar_f", "union"]}
    NUM["factor"]["rank41_regime"] = {f"{y}|{blk}": dict(f=round(float(R[FM]), 1), position=int((R < R[FM]).sum()) + 1, independent=round(float(R["pshi_jcvar"]), 1),
                                                         first=str(R.idxmin()), first_rank=round(float(R.min()), 1))
                                      for y in YF for blk, block in (("low", [k for k in LOW if k in F_MARS]), ("high", [k for k in HIGH if k in F_MARS]))
                                      for R in [ranks(ALL41, block, M[y]).mean(axis=1)]}
    # the common-shock form on the factor yardstick, for the text (inserted alone, as in the tables above)
    ALLcs = ALL + ["pshi_jcvar_cs"]
    _rc = ranks(ALLcs, [k for k in WITH_MARS if k in CS and k in _FY], M["cvar_f"]).mean(axis=1)
    NUM["factor"]["cs_rank41_factor"] = dict(cs=round(float(_rc["pshi_jcvar_cs"]), 1), position=int((_rc < _rc["pshi_jcvar_cs"]).sum()) + 1)
    _f_min = pd.Series({k: FP["f050"][k].wallclock_total_method_time.mean() / 60 for k in F_MARS})
    NUM["factor"]["minutes"] = round(float(_f_min.median()), 1)
    cells = [f"{rk41[y][FM]:.1f}" for y in YT]
    open(f"{a.out}/tab_ranks_f_row.tex", "w").write(f"inserted & {F_LABEL} & " + " & ".join(cells) + f" & {_f_min.median():.0f} \\\\\n")
    # the common-shock row with the factor column, for the tables that carry it
    rkcs = {y: ranks(ALLcs, [k for k in WITH_MARS if k in CS], M[y]).mean(axis=1) for y in YT}
    _cs_min = pd.Series({k: CS[k].wallclock_total_method_time.mean() / 60 for k in WITH_MARS if k in CS})
    open(f"{a.out}/tab_ranks_cs_row_f.tex", "w").write(f"inserted & {CS_LABEL} & " + " & ".join(f"{rkcs[y]['pshi_jcvar_cs']:.1f}" for y in YT) + f" & {_cs_min.median():.0f} \\\\\n")
    open(f"{a.out}/tab_ranks_all_cs_row_f.tex", "w").write(f"inserted & {CS_LABEL} & " + " & ".join(f"{rkcs[y]['pshi_jcvar_cs']:.1f}" for y in ["cvar", "cvar_c", "cvar_f", "union"]) + f" & {_cs_min.median():.0f} & {len(_cs_min)} \\\\\n")
    open(f"{a.out}/tab_ranks_all_f_row.tex", "w").write(f"inserted & {F_LABEL} & " + " & ".join(f"{rk41[y][FM]:.1f}" for y in ["cvar", "cvar_c", "cvar_f", "union"]) + f" & {_f_min.median():.0f} & {len(_f_min)} \\\\\n")
    cells = [f"{ranks(ALL41, [k for k in block if k in F_MARS], M[y]).mean(axis=1)[FM]:.1f}" for blk, block in (("low", LOW), ("high", HIGH)) for y in ["cvar", "cvar_c", "union"]]
    open(f"{a.out}/tab_regime_ranks_f_row.tex", "w").write(f"{F_LABEL} (inserted) & " + " & ".join(cells) + " \\\\\n")
    # the pilot on the eight ablation problems: the share sweep and the robust form against PSHI-J, the two shared-draw
    # moment forms against the campaign's shared-draw moment NEHVI; per-problem relative differences on the independent,
    # factor and common-shock yardsticks with the unadjusted two-sided Wilcoxon star of the ablation tables
    EIGHT = ["toy", "gmm3", "gmm4", "gmm2", "gmm2_noise4x", "dtlz4", "penicillin", "bc"]
    PIL = [("f025", "pshi_jcvar_factor", "pshi_jcvar"), ("f050", "pshi_jcvar_factor", "pshi_jcvar"), ("f075", "pshi_jcvar_factor", "pshi_jcvar"),
           ("robust", "pshi_jcvar_robust", "pshi_jcvar"), ("mvscalar", "ergo2_mv_scalar", "ergo2_mv"), ("mvtail", "ergo2_mv_tail", "ergo2_mv")]
    Dp = {k: pd.concat([_D_field[k]] + ([CS[k]] if k in CS else []) + [FP[v][k].assign(method=f"pilot_{v}") for v in FP if k in FP[v]], ignore_index=True) for k in EIGHT}
    D = Dp
    NUM["factor"]["pilot"] = {}
    for v, m, base in PIL:
        for y in YF:
            rows_ = per_problem(f"pilot_{v}", base, M[y], EIGHT)
            NUM["factor"]["pilot"][f"{v}|{y}"] = dict(summarize(rows_) or {}, per_problem={r["problem"]: dict(rel=round(r["rel"], 1), p=round(r["p"], 4), won=r["won"]) for r in rows_}) if rows_ else {}
    # the share sweep against each other and the robust form against the share-0.5 form, on the factor yardstick and the others
    for (v1, v2) in (("f050", "f025"), ("f050", "f075"), ("robust", "f050"), ("mvtail", "mvscalar")):
        for y in YF:
            NUM["factor"]["pilot"][f"{v1}|{v2}|{y}"] = compare(f"pilot_{v1}", f"pilot_{v2}", M[y], EIGHT)
    pil_rows = []
    for k in EIGHT:
        cells = []
        for v, m, base in PIL:
            parts = []
            for y in ["cvar", "cvar_f", "cvar_c"]:
                r = NUM["factor"]["pilot"][f"{v}|{y}"].get("per_problem", {}).get(k)
                parts.append("---" if r is None else f"${r['rel']:+.0f}" + (r"^{*}" if r["p"] < .05 else "") + "$")
            cells.append(" / ".join(parts))
        pil_rows.append(f"{ABL_NAME.get(k, k)} & " + " & ".join(cells) + r" \\")
    open(f"{a.out}/tab_factor_pilot_rows.tex", "w").write("\n".join(pil_rows) + "\n")
    NUM["factor"]["pilot_minutes"] = {v: round(float(np.median([FP[v][k].wallclock_total_method_time.mean() / 60 for k in EIGHT if k in FP[v]])), 1) for v in FP}
    NUM["factor"]["pilot_minutes"]["pshi_jcvar"] = round(float(np.median([_D_field[k].loc[_D_field[k].method == "pshi_jcvar", "wallclock_total_method_time"].mean() / 60 for k in EIGHT])), 1)
    NUM["factor"]["pilot_minutes"]["ergo2_mv"] = round(float(np.median([_D_field[k].loc[_D_field[k].method == "ergo2_mv", "wallclock_total_method_time"].mean() / 60 for k in EIGHT])), 1)
    # the rules fixed before the runs (docstring of make_factor_pilot_configs.py), read with this script's conventions
    def _within(d, m):
        for y in ("cvar", "cvar_c", "cvar_f"):
            means = d.groupby("method")[M[y]].mean()
            best = max(means.get("pshi_jcvar", -np.inf), means.get("pshi_jcvar_cs", -np.inf))
            if not np.isfinite(best) or not np.isfinite(means.get(m, np.nan)) or (best > 0 and means[m] < 0.98 * best): return False
        return True
    _ok8 = [k for k in EIGHT if _within(Dp[k], "pilot_f050")]
    r1b = NUM["factor"]["pilot"]["f050|cvar_c"]; _maj = lambda r: bool(r and 2 * r["better"] > r["n"] and r["holm_plus"] > r["holm_minus"])
    _r1cs = compare("pilot_f050", "ergo2_mv", M["cvar_c"], EIGHT)
    NUM["factor"]["rules"] = {"R1": dict(within=len(_ok8), within_problems=_ok8, vs_sharedraw_common=_r1cs, met=bool(len(_ok8) >= 6 and _maj(_r1cs)))}
    _nw = {y: [0, 0] for y in YF}
    for k in EIGHT:
        means = {y: Dp[k].groupby("method")[M[y]].mean() for y in YF}
        for y in YF:
            trio = [means[y].get(mm, np.nan) for mm in ("pshi_jcvar", "pshi_jcvar_cs", "pilot_f050")]
            if any(not np.isfinite(t) for t in trio) or not np.isfinite(means[y].get("pilot_robust", np.nan)): continue
            _nw[y][1] += 1; _nw[y][0] += int(means[y]["pilot_robust"] >= min(trio))
    NUM["factor"]["rules"]["R2"] = dict(not_worst={y: _nw[y] for y in YF}, met=bool(all(_nw[y][0] >= 6 for y in YF if _nw[y][1])))
    _r3 = compare("pilot_mvtail", "ergo2_mv", M["cvar_c"], EIGHT); _r3c = compare("pilot_mvtail", "pilot_mvscalar", M["cvar_c"], EIGHT)
    NUM["factor"]["rules"]["R3"] = dict(vs_sharedraw_common=_r3, control=_r3c, met=_maj(_r3))
    D = {k: pd.concat([_D_field[k]] + ([CS[k]] if k in CS else []) + [FP["f050"][k].assign(method="pilot_f050")], ignore_index=True) for k in F_PROBLEMS}
    _ok52 = [k for k in F_PROBLEMS if _within(D[k], "pilot_f050")]
    _r4cs = compare("pilot_f050", "ergo2_mv", M["cvar_c"], F_PROBLEMS)
    NUM["factor"]["rules"]["R4"] = dict(within=len(_ok52), of=len(F_PROBLEMS), vs_sharedraw_common=_r4cs, met=bool(len(_ok52) >= 0.75 * len(F_PROBLEMS) and _maj(_r4cs)))
    # the premium under the factor yardstick, and the ordering of the three couplings on the final collections
    D = _D_field
    _all = pd.concat([D[k] for k in F_PROBLEMS], ignore_index=True)
    _pos = _all[(_all[M["cvar"]] > 0) & (_all[M["cvar_c"]] > 0) & (_all[M["cvar_f"]] > 0)]
    NUM["factor"]["coupling_order"] = dict(collections=int(len(_pos)), f_between=float(((_pos[M["cvar_f"]] <= _pos[M["cvar"]]) & (_pos[M["cvar_f"]] >= _pos[M["cvar_c"]])).mean()),
                                           f_below_indep=float((_pos[M["cvar_f"]] <= _pos[M["cvar"]]).mean()), f_above_common=float((_pos[M["cvar_f"]] >= _pos[M["cvar_c"]]).mean()),
                                           median_ratio_f_over_indep=float((_pos[M["cvar_f"]] / _pos[M["cvar"]]).median()), median_ratio_common_over_indep=float((_pos[M["cvar_c"]] / _pos[M["cvar"]]).median()))
    r1 = NUM["factor"]["pairs"]["pshi_jcvar|cvar_f|all"]; r2 = NUM["factor"]["pairs"]["pshi_jcvar_cs|cvar_f|all"]
    print(f"shared-factor form on {len(F_PROBLEMS)} problems: on the factor yardstick beats the independent form on {r1['better']}/{r1['n']} (Holm {r1['holm_plus']}/{r1['holm_minus']}) "
          f"and the common-shock form on {r2['better']}/{r2['n']} ({r2['holm_plus']}/{r2['holm_minus']}); rules met: " + ", ".join(f"{k} {v['met']}" for k, v in NUM["factor"]["rules"].items()))
elif FP:
    print("pilot_factor_* found but the factor yardstick is missing from the field (run build_rescored_results.py --factor-share 0.5 first); PSHI-F not read")

json.dump(NUM, open(f"{a.out}/text_numbers.json", "w"), indent=1, default=float)
print(f"{len(DISTINCT)} distinct problems ({len(WITH_MARS)} with MARS, {len(SOFT)} feasibility-weighted), {NUM['runs']} runs; tables written to {a.out}")
