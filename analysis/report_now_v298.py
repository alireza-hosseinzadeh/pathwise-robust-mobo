#!/usr/bin/env python3
"""The numbers of the manuscript outside stage3_tables.py (with --complete), and before the v2.9.8
reruns were in, the numbers that did not wait for them.

v2.9.8 repeats the runs of the methods whose acquisition drew the incumbents' noise
with a correlated stand-in for independent draws (the PSHI forms with independent
coupling, the path-wise EHVI, the two sParEGO forms, CMA-ES and DE; CHANGELOG and
the supplement's implementation section), and the clamp check of v2.9.7 adds the
RMOBO-IU variant, whose clamped runs replace its reported ones. Every other method's
runs stand, and their final collections have been re-scored with the corrected
independent-draw evaluator (scripts/build_rescored_results.py, without installation).
This script reads that re-scored folder, from which the pending runs have been held
out (build_now_v298.py), and computes, with the definitions of stage3_tables.py
(two-sided Wilcoxon signed-rank test per problem, paired by seed; Holm step-down over
the problems of one comparison on one yardstick; relative difference
100 (mean A - mean B) / |mean B|, median over problems), every comparison of the text
and tables that involves no pending method. stage3_tables.py regenerates everything,
these numbers included, once the reruns are in and the re-score is installed.

    python report_now_v298.py --results <for-now folder> --checks <unzipped results>/output --out <dir>
    python report_now_v298.py --complete --results <complete results>/output --checks <the same> --out <dir>

Writes <dir>/text_numbers_now.json and LaTeX rows for the tables it can fill. With ``--complete`` (the
complete results of 31 October 2026, every rerun merged and the re-score installed) nothing is held out,
and the script supplies the numbers that stage3_tables.py does not compute: the added forms against
MARS and against their variants, the common-shock EHVI against the shared-draw NEHVI, the common-shock
form against every comparator by regime block, the single-path forms with fixed against position draws,
the clamp verdicts, the settings check of the re-score and the size of the re-score change.
"""
import argparse, glob, json, os
import numpy as np, pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True, help="the for-now folder (build_now_v298.py)")
ap.add_argument("--checks", default="", help="folder with <stem>/rescore_check_v298.csv (the settings check of the re-score)")
ap.add_argument("--out", required=True)
ap.add_argument("--complete", action="store_true",
                help="the complete results (every rerun merged and the re-score installed): hold nothing out, so that the "
                     "comparisons among the added forms, the clamp verdicts and the settings check cover every method")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
NUM = {}

PENDING = set() if a.complete else {"pshi_jcvar", "pshi_jvar", "pshi_cvar", "pshi_mvar", "pshi_union", "pshi_e", "pshi_capped",
                                    "path_ehvi", "sparego", "sparego_norm", "cma_es", "diff_evolution", "rmobo_iu"}
M = {"cvar": "final_ehvr_realized_cvar", "cvar_c": "final_ehvr_realized_cvar_common", "union": "final_ehvr_union_mvar_hv",
     "var": "final_ehvr_realized_var", "joint": "final_ehvr_joint_mvar_hv", "mean": "final_ehvr_realized_mean"}
LOW = ["toy", "gmm3", "gmm3_a08", "gmm3_a07", "gmm4", "gmm4_a08"]

# ---------------------------------------------------------------- data
D = {os.path.basename(os.path.dirname(f)).replace("pshi_", "", 1): pd.read_csv(f)
     for f in sorted(glob.glob(f"{a.results}/pshi_*/final_summary.csv")) if "_nw" not in f}
D = {k: d[~d.method.isin(PENDING)] for k, d in D.items()}      # rmobo_iu: the clamp rule (held out here)
if a.complete:
    # the replacement rules of stage3_tables.py, so that every number here agrees with the tables of record: the het_<k>
    # runs replace the stage runs of the realized-front forms on the three heteroscedastic problems, and the clamped runs
    # (clamp_<k> on the eight check problems, clamp_iu_<k> elsewhere) replace the stage runs of the RMOBO-IU variant
    def _replace_from(prefixes, methods):
        found = {}
        for k in D:
            for pre in prefixes:
                f = f"{a.results}/{pre}{k}/final_summary.csv"
                if os.path.exists(f):
                    r = pd.read_csv(f); r = r[r.method.isin(methods)]
                    if len(r): found[k] = pd.concat([found[k], r], ignore_index=True) if k in found else r
        for k, r in found.items():
            r = r.drop_duplicates(["method", "seed"]); d = D[k]
            D[k] = pd.concat([d[~d.method.isin(set(r.method))], r], ignore_index=True)
        return sorted(found)
    _rep = _replace_from(["het_"], ["pshi_jcvar", "pshi_jvar", "pshi_cvar", "pshi_mvar", "pshi_e", "path_ehvi"])
    _rep2 = _replace_from(["clamp_", "clamp_iu_"], ["rmobo_iu"])
    print(f"replacement runs: het on {len(_rep)} problems, clamped RMOBO-IU variant on {len(_rep2)}")
# the rule of v2.9.7: the single-path forms with one fixed set of perturbations replace the forms with position draws
# in every table, once they have run on every problem and seed where those ran
for _new, _old in {"expectation_nehvi_1path_crn": "expectation_nehvi_1path", "mvar_nehvi_1path_crn": "mvar_nehvi_1path"}.items():
    _with_old = {k for k, d in D.items() if _old in set(d.method)}
    _with_new = {k for k, d in D.items() if _new in set(d.method) and set(d.loc[d.method == _new, "seed"]) >= set(d.loc[d.method == _old, "seed"])}
    NUM[f"replace|{_new}"] = dict(complete_on=len(_with_new), problems_of_old=len(_with_old), replaced=bool(_with_new and _with_old <= _with_new))
D_pos = {k: d.copy() for k, d in D.items()}                     # the campaign's forms, for the comparison of the two
if all(NUM[f"replace|{n}"]["replaced"] for n in ["expectation_nehvi_1path_crn", "mvar_nehvi_1path_crn"]):
    for k in D:
        d = D[k]
        for _new, _old in {"expectation_nehvi_1path_crn": "expectation_nehvi_1path", "mvar_nehvi_1path_crn": "mvar_nehvi_1path"}.items():
            d = pd.concat([d[(d.method != _old) & (d.method != _new)], d[d.method == _new].assign(method=_old)], ignore_index=True)
        D[k] = d
DISTINCT = sorted(D)
WITH_MARS = [k for k in DISTINCT if "mars" in set(D[k].method)]
SOFT = [k for k in DISTINCT if k.endswith("_soft")]
NUM["distinct"], NUM["with_mars"], NUM["soft"] = len(DISTINCT), len(WITH_MARS), len(SOFT)
CS = {}
for k in DISTINCT:
    f = f"{a.results}/abl_pshi_common_{k}/final_summary.csv"
    if os.path.exists(f):
        c = pd.read_csv(f); CS[k] = c[c.method == "pshi_jcvar"].assign(method="pshi_jcvar_cs")
DC = {k: (pd.concat([D[k], CS[k]], ignore_index=True) if k in CS else D[k]) for k in DISTINCT}
NUM["cs_problems"] = len(CS)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for j, i in enumerate(o):
        run = max(run, (m - j) * p[i]); adj[i] = min(1.0, run)
    return adj


def per_problem(a_, b_, col, problems, data=None):
    data = data or DC; rows = []
    for k in problems:
        d = data[k]
        if a_ not in set(d.method) or b_ not in set(d.method): continue
        A = d[d.method == a_].set_index("seed")[col]; B = d[d.method == b_].set_index("seed")[col]
        i = A.index.intersection(B.index); A, B = A.loc[i].astype(float), B.loc[i].astype(float)
        if len(A) < 3 or (np.all(A == 0) and np.all(B == 0)): continue
        x = (A - B).values; p = stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0
        rows.append(dict(problem=k, better=bool(x.mean() > 0), p=p, rel=100 * x.mean() / max(abs(B.mean()), 1e-12),
                         won=int((x > 0).sum()), n_seeds=len(x), zero=bool((B == 0).all())))
    if rows:
        for r, q in zip(rows, holm([r["p"] for r in rows])): r["q"] = q
    return rows


def summarize(rows):
    if not rows: return None
    n = len(rows); nb = sum(r["better"] for r in rows)
    return dict(n=n, better=nb, holm_plus=sum(r["better"] and r["q"] < .05 for r in rows),
                holm_minus=sum((not r["better"]) and r["q"] < .05 for r in rows),
                median=round(float(np.median([r["rel"] for r in rows])), 1), sign_p=float(stats.binomtest(nb, n).pvalue))


def compare(a_, b_, y, problems, data=None):
    return summarize(per_problem(a_, b_, M[y], problems, data))


def by_block(a_, b_, y, fam):
    """Holm over the whole family, counted by regime block (Table 4 of the paper)."""
    rows = per_problem(a_, b_, M[y], fam); out = {}
    for blk, block in (("all", fam), ("low", [k for k in fam if k in LOW]), ("high", [k for k in fam if k not in LOW])):
        R = [r for r in rows if r["problem"] in block]
        if not R: continue
        out[blk] = dict(better=sum(r["better"] for r in R), n=len(R), holm_plus=sum(r["better"] and r["q"] < .05 for r in R),
                        holm_minus=sum((not r["better"]) and r["q"] < .05 for r in R),
                        median=round(float(np.median([r["rel"] for r in R])), 1))
    return out

# ---------------------------------------------------------------- the settings check of the re-score
if a.checks:
    tot = ok = 0; by = {}
    for f in glob.glob(f"{a.checks}/*/rescore_check_v298.csv"):
        c = pd.read_csv(f)
        c = c[c.verify_ok.notna()]
        tot += len(c); ok += int((c.verify_ok == 1).sum())
        for v, n in c.verified_with.value_counts().items(): by[v] = by.get(v, 0) + int(n)
    NUM["settings_check"] = dict(checked=tot, reproduced=ok, by_evaluator=by, configurations=len(glob.glob(f"{a.checks}/*/rescore_check_v298.csv")))

# ---------------------------------------------------------------- the methods, runs and minutes that stand
present = sorted(set().union(*[set(d.method) for d in D.values()]))
NUM["methods_standing"] = present
NUM["runs_standing"] = int(sum(len(D[k]) for k in DISTINCT))
minutes = pd.concat([D[k].groupby("method").wallclock_total_method_time.mean() / 60 for k in WITH_MARS], axis=1).median(axis=1)
NUM["minutes"] = {m: round(float(v)) for m, v in minutes.items()}
NUM["minutes_cs"] = round(float(pd.Series({k: CS[k].wallclock_total_method_time.mean() / 60 for k in WITH_MARS if k in CS}).median()), 1)

# ---------------------------------------------------------------- published forms against the campaign variants, and against MARS
PAIRS = [("bbox_inatsu_mm", "bbox_inatsu"), ("mars_multi_norm", "mars_multi"), ("mars_ucb_chv", "mars_ucb"),
         ("mars_ts_path", "mars_ts"), ("expectation_nehvi_1path_crn", "expectation_nehvi_1path"), ("mvar_nehvi_1path_crn", "mvar_nehvi_1path"),
         ("ergo2_ehvi", "ergo2_mv")]
if a.complete:
    # the three pairs whose second form v2.9.8 repeated or the clamp rule replaced (the RMOBO-IU variant is its clamped form here)
    PAIRS += [("sparego_norm", "sparego"), ("rmobo_iu_al", "rmobo_iu"), ("path_ehvi_cs", "path_ehvi")]
NUM["variants"] = {}
for new, old in PAIRS:
    fam = DISTINCT
    NUM["variants"][f"{new}|{old}"] = {y: compare(new, old, y, fam, D_pos) for y in ["cvar", "cvar_c", "union"]}
NEW = ["rmobo_iu_al", "bbox_inatsu_mm", "mars_ucb_chv", "mars_ts_path", "mars_multi_norm", "ergo2_ehvi", "path_ehvi_cs",
       "expectation_nehvi_1path_crn", "mvar_nehvi_1path_crn"] + (["sparego_norm"] if a.complete else [])
NUM["new_vs_mars"] = {m: {y: compare(m, "mars", y, WITH_MARS, D_pos) for y in ["cvar", "cvar_c", "union"]} for m in NEW}
NUM["new_ran_on"] = {m: int(sum(m in set(D_pos[k].method) for k in DISTINCT)) for m in NEW}

# ---------------------------------------------------------------- MARS and its forms; the shared-draw moment NEHVI
NUM["vs_mars"] = {m: {y: compare(m, "mars", y, WITH_MARS) for y in ["cvar", "cvar_c", "union"]}
                  for m in ["mars_ts", "mars_ucb", "mars_multi", "mars_hv_multi", "mars_ts_path", "mars_ucb_chv", "mars_multi_norm",
                            "worstcase_nehvi", "expectation_nehvi", "qnehvi_nominal", "ivar_nehvi", "ergo2_mv", "ergo2_ehvi",
                            "rmobo_iu_al", "bbox_inatsu", "bbox_inatsu_mm", "ergo_mv", "mv_parego", "path_ehvi_cs",
                            "mvar_nehvi_1path", "expectation_nehvi_1path", "nehvi_1path", "exp_qnparego", "qnparego_nominal",
                            "random", "nsga2", "nsga2_nominal", "pshi_jcvar_cs"]}
NUM["ergo2_ehvi_vs_sharedraw"] = {y: compare("ergo2_ehvi", "ergo2_mv", y, WITH_MARS) for y in ["cvar", "cvar_c", "union"]}
# the path-wise EHVI with a common shock against the shared-draw moment NEHVI, under the common shock
NUM["pathcs_vs_sharedraw"] = by_block("path_ehvi_cs", "ergo2_mv", "cvar_c", WITH_MARS)

# ---------------------------------------------------------------- single-path forms against their exact-surrogate counterparts
NUM["single_path"] = {f"{s}|{e}": {y: compare(s, e, y, DISTINCT) for y in ["cvar", "cvar_c", "union"]}
                      for s, e in [("nehvi_1path", "qnehvi_nominal"), ("expectation_nehvi_1path", "expectation_nehvi"), ("mvar_nehvi_1path", "mars")]}

# ---------------------------------------------------------------- the common-shock form against the methods whose runs stand
CS_OTHERS = ["ergo2_mv", "mars", "mars_ucb", "qnehvi_nominal", "expectation_nehvi", "ivar_nehvi", "bbox_inatsu",
             "mars_ucb_chv", "mars_ts_path", "rmobo_iu_al", "bbox_inatsu_mm", "ergo2_ehvi", "path_ehvi_cs"]
NUM["cs_pairs"] = {}
for o in CS_OTHERS:
    fam = WITH_MARS if o not in set(D["bc_soft"].method) else DISTINCT
    for y in ["cvar_c", "cvar", "union"]:
        r = by_block("pshi_jcvar_cs", o, y, fam)
        if r: NUM["cs_pairs"][f"{o}|{y}"] = r
NUM["cs_rule_clause2"] = NUM["cs_pairs"]["ergo2_mv|cvar_c"]["all"] | {"sign_p": round(float(stats.binomtest(NUM["cs_pairs"]["ergo2_mv|cvar_c"]["all"]["better"], NUM["cs_pairs"]["ergo2_mv|cvar_c"]["all"]["n"]).pvalue), 2)}
# on the eight ablation problems (Table S-common): relative difference, under the common shock / independent draws
ABL = ["toy", "gmm3", "gmm4", "gmm2", "gmm2_noise4x", "dtlz4", "penicillin", "bc"]
NUM["cs_ablation"] = {}
for k in ABL:
    for o in ["pshi_jcvar", "ergo2_mv", "bbox_inatsu", "mars_ucb", "rmobo_iu", "mars", "qnehvi_nominal"]:
        if o in PENDING: continue
        res = {}
        for y in ["cvar_c", "cvar"]:
            r = per_problem("pshi_jcvar_cs", o, M[y], [k])
            if r: res[y] = dict(rel=r[0]["rel"], p=float(r[0]["p"]), won=r[0]["won"], n=r[0]["n_seeds"])
        NUM["cs_ablation"][f"{k}|{o}"] = res

# ---------------------------------------------------------------- constrained problems: zero tails of MARS and the NEHVI forms on MW7
NUM["mw7_zero"] = {m: dict(zero_seeds=int((DC["mw7"][DC["mw7"].method == m][M["cvar"]] == 0).sum()), seeds=int((DC["mw7"].method == m).sum()))
                   for m in ["mars", "qnehvi_nominal", "expectation_nehvi", "worstcase_nehvi", "pshi_jcvar_cs"] if m in set(DC["mw7"].method)}

# ---------------------------------------------------------------- the n_w sweep: minutes of the comparators
NW = {}
for f in sorted(glob.glob(f"{a.results}/pshi_*_nw*/final_summary.csv")):
    stem = os.path.basename(os.path.dirname(f)); d = pd.read_csv(f)
    NW[stem] = {m: round(float(d[d.method == m].wallclock_total_method_time.mean() / 60)) for m in sorted(set(d.method))}
NUM["nw_minutes"] = NW

# ---------------------------------------------------------------- LaTeX rows
def cellr(r): return "--- & --- & ---" if r is None else f"{r['better']}/{r['n']} & {r['holm_plus']} & {r['holm_minus']}"
rows = []
LAB = {"worstcase_nehvi": "worst-case NEHVI", "expectation_nehvi": "expectation NEHVI", "qnehvi_nominal": "nominal qNEHVI"}
for m in ["worstcase_nehvi", "expectation_nehvi", "qnehvi_nominal"]:
    rows.append(f"{LAB[m]} & " + " & ".join(cellr(NUM['vs_mars'][m][y]) for y in ["cvar", "cvar_c", "union"]) + r" \\")
open(f"{a.out}/tab_vsmars_now_rows.tex", "w").write("\n".join(rows) + "\n")

VL = {"bbox_inatsu_mm": "bounding box", "bbox_inatsu": "bounding-box variant", "mars_multi_norm": r"\MARS, $L=4$",
      "mars_multi": r"\MARS, $L=4$ raw Chebyshev", "mars_ucb_chv": r"\MARS-UCB", "mars_ucb": r"\MARS-UCB variant",
      "mars_ts_path": r"\MARS-TS", "mars_ts": r"\MARS-TS variant", "expectation_nehvi_1path_crn": "expectation NEHVI, one path, fixed draws",
      "expectation_nehvi_1path": "position draws", "mvar_nehvi_1path_crn": "MVaR-NEHVI, one path, fixed draws", "mvar_nehvi_1path": "position draws",
      "ergo2_ehvi": "ERGO-II", "ergo2_mv": "shared-draw moment NEHVI", "rmobo_iu_al": "RMOBO-IU", "path_ehvi_cs": "path-wise EHVI, common shock",
      "sparego_norm": "sParEGO", "sparego": "sParEGO variant", "rmobo_iu": "RMOBO-IU variant", "path_ehvi": "path-wise EHVI"}
def cell3(r): return "---" if r is None else f"{r['better']}/{r['n']} ({r['holm_plus']}/{r['holm_minus']}), ${r['median']:+.1f}\\%$"
rows = []
for new, old in PAIRS:
    V = NUM["variants"][f"{new}|{old}"]
    rows.append(f"{VL[new]} & {VL[old]} & " + " & ".join(cell3(V[y]) for y in ["cvar", "cvar_c", "union"]) + r" \\")
open(f"{a.out}/tab_variants_now_rows.tex", "w").write("\n".join(rows) + "\n")
rows = []
for m in NEW:
    V = NUM["new_vs_mars"][m]
    rows.append(f"{VL[m]} & " + " & ".join(cell3(V[y]) for y in ["cvar", "cvar_c", "union"]) + r" \\")
open(f"{a.out}/tab_newvsmars_now_rows.tex", "w").write("\n".join(rows) + "\n")


# ---------------------------------------------------------------- supplement tables, with \PHn where a method's runs are pending
PH = r"\PHn"
LABEL = {"pshi_jcvar": r"\PSHI-J", "pshi_cvar": r"\PSHI-CVaR", "pshi_jvar": r"\PSHI-J (VaR)", "pshi_mvar": r"\PSHI-MVaR", "pshi_union": r"\PSHI-U (union rule)",
         "mars": r"\MARS", "worstcase_nehvi": "worst-case NEHVI", "pshi_e": r"\PSHI-E", "expectation_nehvi": "expectation NEHVI", "qnehvi_nominal": "nominal qNEHVI",
         "mars_ts": r"\MARS-TS variant", "mars_ucb": r"\MARS-UCB variant", "mars_ts_path": r"\MARS-TS", "mars_ucb_chv": r"\MARS-UCB",
         "mars_multi": r"\MARS, $L=4$ raw Chebyshev", "mars_hv_multi": r"\MARS, $L=4$ hypervolume", "mars_multi_norm": r"\MARS, $L=4$",
         "ivar_nehvi": "independent-VaR NEHVI", "qnparego_nominal": "nominal qNParEGO", "exp_qnparego": "expectation qNParEGO", "random": "Sobol",
         "sparego": "sParEGO variant", "rmobo_iu": "RMOBO-IU variant", "ergo_mv": "ERGO", "ergo2_mv": "shared-draw moment NEHVI", "ergo2_ehvi": "ERGO-II",
         "mv_parego": "mean--deviation ParEGO", "bbox_inatsu": "bounding-box variant", "sparego_norm": "sParEGO", "rmobo_iu_al": "RMOBO-IU",
         "bbox_inatsu_mm": "bounding box", "path_ehvi_cs": "path-wise EHVI, common shock", "path_ehvi": "path-wise EHVI",
         "nehvi_1path": "NEHVI, one path", "expectation_nehvi_1path": "expectation NEHVI, one path", "mvar_nehvi_1path": "MVaR-NEHVI, one path",
         "nsga2": "NSGA-II (oracle)", "nsga2_nominal": "NSGA-II (nominal)", "cma_es": "CMA-ES (oracle)", "diff_evolution": "DE (oracle)", "pshi_jcvar_cs": r"\PSHIJcs"}
GROUPS = [("robust", ["pshi_jcvar", "pshi_cvar", "pshi_jvar", "pshi_mvar", "pshi_union", "mars", "mars_ts_path", "mars_ts", "mars_ucb_chv", "mars_ucb", "mars_multi_norm", "mars_multi", "mars_hv_multi", "worstcase_nehvi", "ivar_nehvi", "mvar_nehvi_1path"]),
          ("stochastic or nominal", ["pshi_e", "expectation_nehvi", "expectation_nehvi_1path", "exp_qnparego", "qnehvi_nominal", "nehvi_1path", "qnparego_nominal", "random"]),
          ("literature", ["sparego_norm", "sparego", "rmobo_iu_al", "rmobo_iu", "ergo_mv", "ergo2_ehvi", "mv_parego", "bbox_inatsu_mm", "bbox_inatsu", "path_ehvi", "path_ehvi_cs"]),
          ("ours", ["ergo2_mv"]),
          ("derivative-free references", ["nsga2", "nsga2_nominal", "cma_es", "diff_evolution"])]
NUM["field"] = [m for _, ms in GROUPS for m in ms]
# the problems each method runs on (the design of the campaign, from the stored summaries, the pending methods included)
STORED = {}
if a.checks:
    for k in DISTINCT:
        f = f"{a.checks}/pshi_{k}/final_summary.csv"
        if os.path.exists(f):
            d = pd.read_csv(f); d = d[~d.method.isin(["expectation_nehvi_1path", "mvar_nehvi_1path"])]
            STORED[k] = set(d.method.replace({"expectation_nehvi_1path_crn": "expectation_nehvi_1path", "mvar_nehvi_1path_crn": "mvar_nehvi_1path"}))
NUM["ran_on_with_mars"] = {m: int(sum(m in STORED.get(k, set()) for k in WITH_MARS)) for m in NUM["field"]}
NUM["field_size"] = len(NUM["field"])
# vs MARS, every method
rows = []
for gname, ms in GROUPS + [("inserted", ["pshi_jcvar_cs"])]:
    first = True
    for m in ms:
        if m == "mars": continue
        cells = []
        for y in ["cvar", "cvar_c", "union"]:
            if m in PENDING: cells.append(f"{PH} & {PH} & {PH}"); continue
            r = compare(m, "mars", y, WITH_MARS)
            cells.append("--- & --- & ---" if r is None else f"{r['better']}/{r['n']} & {r['holm_plus']} & {r['holm_minus']}")
        rows.append(f"{gname if first else ''} & {LABEL[m]} & " + " & ".join(cells) + r" \\"); first = False
    rows.append(r"\midrule")
rows.pop()
open(f"{a.out}/tab_vsmars_all_now_rows.tex", "w").write("\n".join(rows) + "\n")
# ranks of the whole field: pending; minutes of the methods whose runs stand; problems with MARS
rows = []
for gname, ms in GROUPS:
    for j, m in enumerate(ms):
        mins = PH if (m in PENDING or m not in minutes.index) else f"{minutes[m]:.0f}"
        rows.append(f"{gname if j == 0 else ''} & {LABEL[m]} & {PH} & {PH} & {PH} & {mins} & {NUM['ran_on_with_mars'][m]} \\\\")
    rows.append(r"\midrule")
rows.append(f"inserted & {LABEL['pshi_jcvar_cs']} & {PH} & {PH} & {PH} & {NUM['minutes_cs']:.0f} & {sum(k in CS for k in WITH_MARS)} \\\\")
open(f"{a.out}/tab_ranksall_now_rows.tex", "w").write("\n".join(rows) + "\n")
# per-problem values of the ten methods
TEN = ["pshi_jcvar", "pshi_cvar", "pshi_jvar", "pshi_mvar", "pshi_union", "mars", "worstcase_nehvi", "pshi_e", "expectation_nehvi", "qnehvi_nominal"]
def fmt(v):
    return f"{v:.3g}" if abs(v) >= 1e5 or abs(v) < 1 else (f"{v:.0f}" if abs(v) >= 100 else (f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}"))
for y, tag in [("cvar", "indep"), ("cvar_c", "common")]:
    rows = []
    for k in DISTINCT:
        mm = D[k].groupby("method")[M[y]].mean()
        cells = []
        for meth in TEN:
            if meth in PENDING: cells.append(PH)
            elif meth not in mm.index: cells.append("---")
            else: cells.append(fmt(mm[meth]))
        rows.append(k.replace("_", r"\_") + " & " + " & ".join(cells) + r" \\")
    open(f"{a.out}/tab_perproblem_{tag}_now_rows.tex", "w").write("\n".join(rows) + "\n")
# the common-shock form on the whole suite (Table S-cs-suite): the comparators whose runs stand, and two of the add-on
CSROWS = [("pshi_jcvar", r"\PSHI-J (independent)"), ("ergo2_mv", "shared-draw NEHVI"), ("path_ehvi_cs", "path-wise EHVI, common shock"), ("rmobo_iu_al", "RMOBO-IU"),
          ("mars", r"\MARS"), ("mars_ucb", r"\MARS-UCB variant"), ("qnehvi_nominal", "nominal qNEHVI"), ("pshi_e", r"\PSHI-E"), ("expectation_nehvi", "expectation NEHVI"),
          ("ivar_nehvi", "independent-VaR NEHVI"), ("bbox_inatsu", "bounding-box variant"), ("rmobo_iu", "RMOBO-IU variant")]
rows = []
for o, lab in CSROWS:
    for j, (y, ylab) in enumerate([("cvar_c", "common"), ("cvar", r"indep.\ "), ("union", "union")]):
        if o in PENDING: cells = [PH, PH, PH]
        else:
            r = NUM["cs_pairs"].get(f"{o}|{y}") or by_block("pshi_jcvar_cs", o, y, WITH_MARS if o not in set(D["bc_soft"].method) else DISTINCT)
            cells = [f"{r[b]['better']}/{r[b]['n']} ({r[b]['holm_plus']}/{r[b]['holm_minus']}), ${r[b]['median']:+.1f}\\%$" if b in r else "---" for b in ("all", "low", "high")]
        rows.append(f"{lab if j == 0 else ''} & {ylab} & " + " & ".join(cells) + r" \\")
open(f"{a.out}/tab_cs_suite_now_rows.tex", "w").write("\n".join(rows) + "\n")
# the common-shock form on the eight ablation problems (Table S-common)
ABL_NAME = {"toy": "ToyRobust", "gmm3": "GMM$_3$", "gmm4": "GMM$_4$", "gmm2": "GMM$_2$", "gmm2_noise4x": r"GMM$_2$, $4\sigma$", "dtlz4": "DTLZ4", "penicillin": "Penicillin", "bc": "c-Branin--Currin"}
rows = []
for k in ABL:
    cells = []
    for o in ["pshi_jcvar", "ergo2_mv", "bbox_inatsu", "mars_ucb", "rmobo_iu", "mars", "qnehvi_nominal"]:
        if o in PENDING: cells.append(f"{PH} / {PH}"); continue
        r = NUM["cs_ablation"][f"{k}|{o}"]; c, i = r["cvar_c"], r["cvar"]
        cells.append(f"${c['rel']:+.0f}{'^{*}' if c['p'] < .05 else ''}$ / ${i['rel']:+.0f}{'^{*}' if i['p'] < .05 else ''}$")
    rows.append(f"{ABL_NAME[k]} & " + " & ".join(cells) + r" \\")
open(f"{a.out}/tab_common_now_rows.tex", "w").write("\n".join(rows) + "\n")
# the n_w sweep: minutes of the comparators (the relative differences to PSHI-J wait for its runs)
rows = []
for stem, name in [("bc", "constrained Branin--Currin"), ("disc_brake", "DiscBrake")]:
    for key, lab in [("mars", r"\MARS"), ("expectation_nehvi", "expectation NEHVI"), ("worstcase_nehvi", "worst-case NEHVI")]:
        cells = []
        for nw in [8, 16, 32, 64, 96, 128]:
            if nw == 32: d = D[stem]
            else: d = pd.read_csv(f"{a.results}/pshi_{stem}_nw{nw}/final_summary.csv")
            g = d[d.method == key]
            cells.append(f"{PH} / {g.wallclock_total_method_time.mean() / 60:.0f}")
        rows.append(f"{name if key == 'mars' else ''} & {lab} & " + " & ".join(cells) + r" \\")
    rows.append(f" & \\PSHI-J & \\multicolumn{{6}}{{c}}{{$0.0$ / {PH} (does not use $n_w$)}} \\\\")
    rows.append(r"\midrule")
rows.pop()
open(f"{a.out}/tab_nw_now_rows.tex", "w").write("\n".join(rows) + "\n")


# ---------------------------------------------------------------- the clamp check (rule of make_v297_checks.py), with the corrected evaluator
CLAMP = {os.path.basename(os.path.dirname(f))[len("clamp_"):]: pd.read_csv(f) for f in sorted(glob.glob(f"{a.results}/clamp_*/final_summary.csv"))
         if not os.path.basename(os.path.dirname(f)).startswith(("clamp_iu_", "clamp_al_"))}
crow = []
for k, c in CLAMP.items():
    st = pd.read_csv(f"{a.results}/pshi_{k}/final_summary.csv")
    for m in sorted(set(c.method)):
        A = c[c.method == m].set_index("seed")[M["cvar"]]; B = st[st.method == m].set_index("seed")[M["cvar"]]
        i = A.index.intersection(B.index); x = (A.loc[i] - B.loc[i]).astype(float).values
        if len(x) < 3: continue
        crow.append(dict(method=m, problem=k, rel=100 * x.mean() / max(abs(B.loc[i].mean()), 1e-12), won=int((x > 0).sum()), n=len(x),
                         p1=stats.wilcoxon(x, alternative="greater").pvalue if np.any(x != 0) else 1.0, p2=stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0))
if crow:
    C = pd.DataFrame(crow); C["q1"] = holm(C.p1.values); C["q2"] = holm(C.p2.values)
    NUM["clamp"] = {"pairs": len(C), "per_method": {m: dict(better=int((g.q1 < .05).sum()), differ=int((g.q2 < .05).sum()), problems=len(g), median=round(float(g.rel.median()), 1),
                                                          rerun=bool((g.q1 < .05).sum() >= 2)) for m, g in C.groupby("method")},
                    "rmobo_iu": {r.problem: dict(rel=round(float(r.rel), 1), won=int(r.won), n=int(r.n), q1=float(r.q1)) for r in C[C.method == "rmobo_iu"].itertuples()}}
# ---------------------------------------------------------------- the size of the re-score on the runs that stand
if a.checks:
    rel = []
    for f in glob.glob(f"{a.checks}/*/rescore_check_v298.csv"):
        stem = os.path.basename(os.path.dirname(f)); c = pd.read_csv(f)
        hold = set(PENDING) if stem.startswith(("pshi_", "reg_")) else set()
        c = c[~c.method.isin(hold) & (c.version == "<=2.9.7")]
        o_, n_ = c.stored_ehvr_realized_cvar.astype(float), c.new_ehvr_realized_cvar.astype(float)
        ok = (o_ != 0) & o_.notna() & n_.notna()
        rel += list((100 * (n_[ok] - o_[ok]).abs() / o_[ok].abs()).values)
    NUM["rescore_change"] = dict(collections=len(rel), median_pct=round(float(np.median(rel)), 2), p90_pct=round(float(np.percentile(rel, 90)), 1))
# the methods that run on the feasibility-weighted variants
NUM["soft_methods"] = sorted(set().union(*[set(D[k].method) for k in SOFT]) | {m for m in PENDING if any(m in STORED.get(k, set()) for k in SOFT)})
NUM["runs_design"] = int(sum(len(pd.read_csv(f"{a.checks}/pshi_{k}/final_summary.csv").query("method not in ['expectation_nehvi_1path', 'mvar_nehvi_1path']")) for k in DISTINCT)) if a.checks else None

json.dump(NUM, open(f"{a.out}/text_numbers_now.json", "w"), indent=1, default=float)
print(f"{len(DISTINCT)} distinct problems ({len(WITH_MARS)} with MARS), {NUM['runs_standing']} runs that stand, "
      f"{len(present)} methods with standing runs; common-shock form on {len(CS)} problems")
if "settings_check" in NUM: print("settings check:", NUM["settings_check"])
