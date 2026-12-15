#!/usr/bin/env python3
"""The v2.9.7 runs, read out: the published rules beside the campaign variants, the
clamp check and the independent heteroscedastic draws.

Reads ``pshi_<stem>/final_summary.csv`` (the stage runs, which hold the nine methods
appended by v2.9.7 once they have run), ``clamp_<stem>/final_summary.csv`` and
``het_<stem>/final_summary.csv`` under one results folder, and reports:

* variants: each published rule against the campaign form it stands beside
  (sparego_norm/sparego, rmobo_iu_al/rmobo_iu, bbox_inatsu_mm/bbox_inatsu,
  mars_multi_norm/mars_multi, path_ehvi_cs/path_ehvi, mars_ucb_chv/mars_ucb,
  mars_ts_path/mars_ts, and the single-path forms with fixed draws against those with
  position draws, which they replace in the tables) and PSHI-J against each new
  method: problems on which the first has the higher seed mean, significant wins and
  losses (two-sided Wilcoxon per problem, paired by seed, Holm over the problems of
  one comparison and yardstick), median relative difference, as in stage3_tables.py;
* clamp: for each of the eight methods, the clamped runs against the stage runs, on
  the path-wise CVaR under independent draws, with the decision rule fixed in
  make_v297_checks.py (one-sided Wilcoxon, Holm over all method-problem pairs; a
  method is rerun with the clamp everywhere if the clamped form is better on at least
  two problems); with the corrected evaluator of v2.9.8 the RMOBO-IU variant meets the
  rule (its clamped reruns are clamp_iu_<stem>), and the published RMOBO-IU is checked
  the same way (clamp_al_<stem>, Holm over its own eight pairs);
* het: the independent-draw runs against the stage runs, per method and problem
  (they replace the stage runs on these problems in any case).

    python scripts/report_v297_checks.py --results <results_dir> [--tex v297_checks.tex]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

YARDS = {"indep": "final_ehvr_realized_cvar", "common": "final_ehvr_realized_cvar_common"}
PAIRS = [("sparego_norm", "sparego"), ("rmobo_iu_al", "rmobo_iu"), ("bbox_inatsu_mm", "bbox_inatsu"),
         ("mars_multi_norm", "mars_multi"), ("path_ehvi_cs", "path_ehvi"), ("mars_ucb_chv", "mars_ucb"),
         ("mars_ts_path", "mars_ts"), ("expectation_nehvi_1path_crn", "expectation_nehvi_1path"),
         ("mvar_nehvi_1path_crn", "mvar_nehvi_1path")]
LABEL = {"sparego_norm": "sParEGO", "sparego": "sParEGO variant", "rmobo_iu_al": "RMOBO-IU",
         "rmobo_iu": "RMOBO-IU variant", "bbox_inatsu_mm": "bounding box (Inatsu et al.)",
         "bbox_inatsu": "bounding-box variant", "mars_multi_norm": "multi-weight MARS",
         "mars_multi": "multi-weight MARS, unnormalized", "path_ehvi_cs": "path-wise EHVI, common shock",
         "path_ehvi": "path-wise EHVI", "pshi_jcvar": "PSHI-J", "mars_ucb_chv": "MARS-UCB",
         "mars_ucb": "MARS-UCB variant", "mars_ts_path": "MARS-TS", "mars_ts": "MARS-TS variant",
         "expectation_nehvi_1path_crn": "expectation NEHVI, one path, fixed draws",
         "expectation_nehvi_1path": "expectation NEHVI, one path, position draws",
         "mvar_nehvi_1path_crn": "MVaR-NEHVI, one path, fixed draws", "mvar_nehvi_1path": "MVaR-NEHVI, one path, position draws"}
CLAMP_RULE_MIN_PROBLEMS = 2


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for j, i in enumerate(o):
        run = max(run, (m - j) * p[i]); adj[i] = min(1.0, run)
    return adj


def paired(d1, d2, col):
    """Seed-paired values of one column from two frames of one method each."""
    A, B = d1.set_index("seed")[col], d2.set_index("seed")[col]
    i = A.index.intersection(B.index)
    return A.loc[i].astype(float).values, B.loc[i].astype(float).values


def compare(frames, first, second, col, label_first=None, label_second=None):
    rows = []
    for k, d in frames.items():
        if first not in set(d.method) or second not in set(d.method):
            continue
        A, B = paired(d[d.method == first], d[d.method == second], col)
        if len(A) < 3 or (np.all(A == 0) and np.all(B == 0)):
            continue
        x = A - B
        p = stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0
        rows.append(dict(problem=k, better=bool(x.mean() > 0), p=p, rel=100 * x.mean() / max(abs(B.mean()), 1e-12)))
    if not rows:
        return None
    q = holm([r["p"] for r in rows])
    return dict(first=label_first or first, second=label_second or second, n=len(rows),
                better=sum(r["better"] for r in rows), holm_plus=sum(r["better"] and qq < .05 for r, qq in zip(rows, q)),
                holm_minus=sum((not r["better"]) and qq < .05 for r, qq in zip(rows, q)),
                median_rel=float(np.median([r["rel"] for r in rows])))


def load(results, prefix):
    out = {}
    for f in sorted(glob.glob(os.path.join(results, f"{prefix}_*", "final_summary.csv"))):
        out[os.path.basename(os.path.dirname(f))[len(prefix) + 1:]] = pd.read_csv(f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--tex", default="")
    a = ap.parse_args()
    stage = load(a.results, "pshi")
    clamp_all = load(a.results, "clamp")
    # the original check's 64-pair family: clamp_<stem>; clamp_iu_<stem> are the RMOBO-IU variant's clamped reruns (the
    # rule's consequence) and clamp_al_<stem> the check of the published RMOBO-IU (v2.9.8, rule fixed before its runs)
    clamp = {k: v for k, v in clamp_all.items() if not k.startswith(("iu_", "al_"))}
    clamp_al = {k[len("al_"):]: v for k, v in clamp_all.items() if k.startswith("al_")}
    het = load(a.results, "het")
    pd.set_option("display.width", 200)
    tex = []

    # ---------------------------------------------------------------- variants
    rows = []
    for new, old in PAIRS:
        for y, col in YARDS.items():
            r = compare(stage, new, old, col, LABEL[new], LABEL[old])
            if r: rows.append(dict(yardstick=y, **r))
            r = compare(stage, "pshi_jcvar", new, col, "PSHI-J", LABEL[new])
            if r: rows.append(dict(yardstick=y, **r))
    if rows:
        V = pd.DataFrame(rows)
        print("=== the published rules against the campaign variants, and PSHI-J against each (better/n, Holm +/-, median %) ===")
        print(V.round(1).to_string(index=False))
        tex.append("% v2.9.7 variants: better/n (Holm +/-), median relative difference, path-wise CVaR\n"
                   "\\begin{tabular}{llcc}\n\\toprule\nfirst & second & independent draws & common shock \\\\\n\\midrule\n")
        for (f, s), g in V.groupby(["first", "second"], sort=False):
            cells = []
            for y in YARDS:
                r = g[g.yardstick == y]
                cells.append("---" if r.empty else f"{int(r.better.iloc[0])}/{int(r.n.iloc[0])} ({int(r.holm_plus.iloc[0])}/{int(r.holm_minus.iloc[0])}), ${r.median_rel.iloc[0]:+.1f}\\%$")
            tex.append(f"{f} & {s} & " + " & ".join(cells) + " \\\\\n")
        tex.append("\\bottomrule\n\\end{tabular}\n\n")
    else:
        print("variants: no stage summary holds the v2.9.7 methods yet")

    # ---------------------------------------------------------------- clamp check
    crow = []
    for k, c in clamp.items():
        if k not in stage:
            print(f"clamp_{k}: no stage folder next to it, skipped"); continue
        for m in sorted(set(c.method)):
            if m not in set(stage[k].method):
                continue
            A, B = paired(c[c.method == m], stage[k][stage[k].method == m], YARDS["indep"])
            if len(A) < 3:
                continue
            x = A - B
            p1 = stats.wilcoxon(x, alternative="greater").pvalue if np.any(x != 0) else 1.0
            p2 = stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0
            crow.append(dict(method=m, problem=k, n=len(x), rel=100 * x.mean() / max(abs(B.mean()), 1e-12), p_better=p1, p_two=p2))
    if crow:
        C = pd.DataFrame(crow)
        C["q_better"] = holm(C.p_better.values)
        C["q_two"] = holm(C.p_two.values)
        per = C.groupby("method").agg(problems=("problem", "count"), clamp_better=("q_better", lambda q: int((q < .05).sum())),
                                      any_change=("q_two", lambda q: int((q < .05).sum())), median_rel=("rel", "median"))
        per["rerun_with_clamp"] = per.clamp_better >= CLAMP_RULE_MIN_PROBLEMS
        print(f"\n=== clamp check: clamped minus stage runs, path-wise CVaR under independent draws ({len(C)} method-problem pairs) ===")
        print(C.round(4).to_string(index=False))
        print("\nper method (decision rule: rerun with the clamp everywhere if clamp_better >= 2):")
        print(per.round(2).to_string())
        tex.append("% clamp check: per method, problems with a Holm-significant gain from the clamp / problems, median relative difference\n"
                   "\\begin{tabular}{lccc}\n\\toprule\nmethod & clamp better & median difference & rerun \\\\\n\\midrule\n")
        for m, r in per.iterrows():
            tex.append(f"\\texttt{{{m.replace('_', chr(92) + '_')}}} & {int(r.clamp_better)}/{int(r.problems)} & ${r.median_rel:+.1f}\\%$ & {'yes' if r.rerun_with_clamp else 'no'} \\\\\n")
        tex.append("\\bottomrule\n\\end{tabular}\n\n")
    else:
        print("\nclamp check: no clamp_*/final_summary.csv yet")

    # ---------------------------------------------------------------- the clamp check of the published RMOBO-IU (v2.9.8)
    # The same rule as above, fixed on 27 Oct 2026 before its runs: rmobo_iu_al is rerun with the clamp on every
    # problem, and those runs replace its reported ones, if the clamped form is better at the 5% level (one-sided
    # Wilcoxon on the 20 paired seeds) on at least two of the eight problems, on the path-wise CVaR under independent
    # draws, with the Holm adjustment over its own eight pairs (the first check's family of 64 pairs is closed).
    arow = []
    for k, c in clamp_al.items():
        if k not in stage or "rmobo_iu_al" not in set(c.method):
            continue
        A, B = paired(c[c.method == "rmobo_iu_al"], stage[k][stage[k].method == "rmobo_iu_al"], YARDS["indep"])
        if len(A) < 3:
            continue
        x = A - B
        arow.append(dict(problem=k, n=len(x), rel=100 * x.mean() / max(abs(B.mean()), 1e-12), won=int((x > 0).sum()),
                         p_better=stats.wilcoxon(x, alternative="greater").pvalue if np.any(x != 0) else 1.0))
    if arow:
        AL = pd.DataFrame(arow); AL["q_better"] = holm(AL.p_better.values)
        nb = int((AL.q_better < .05).sum())
        print(f"\n=== clamp check of the published RMOBO-IU: clamped minus stage runs ({len(AL)} problems) ===")
        print(AL.round(4).to_string(index=False))
        print(f"clamp better on {nb} of {len(AL)} problems; rule: rerun with the clamp everywhere: {nb >= CLAMP_RULE_MIN_PROBLEMS and len(AL) == 8}"
              + ("" if len(AL) == 8 else " (incomplete: the rule applies to all eight problems)"))
    else:
        print("\nclamp check of the published RMOBO-IU: no clamp_al_*/final_summary.csv yet")

    # ---------------------------------------------------------------- het
    hrow = []
    for k, h in het.items():
        if k not in stage:
            continue
        for m in sorted(set(h.method)):
            for y, col in YARDS.items():
                A, B = paired(h[h.method == m], stage[k][stage[k].method == m], col)
                if len(A) < 3:
                    continue
                x = A - B
                hrow.append(dict(problem=k, method=m, yardstick=y, rel=100 * x.mean() / max(abs(B.mean()), 1e-12),
                                 p=stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0))
    if hrow:
        H = pd.DataFrame(hrow)
        H["q"] = holm(H.p.values)
        print("\n=== independent heteroscedastic draws minus the stage runs (these replace the stage runs) ===")
        print(H.round(4).to_string(index=False))
    else:
        print("\nhet: no het_*/final_summary.csv yet")

    if a.tex and tex:
        with open(a.tex, "w") as fh:
            fh.writelines(tex)
        print(f"\nLaTeX tables written to {a.tex}")


if __name__ == "__main__":
    main()
