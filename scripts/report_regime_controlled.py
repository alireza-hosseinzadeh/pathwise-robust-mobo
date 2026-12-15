#!/usr/bin/env python3
"""The controlled realizability experiment, read out: one function, full-rank against rank-deficient noise.

Reads, from a results tree, the full-rank arm ``pshi_<stem>/final_summary.csv``
and every rank-deficient arm ``reg_<stem>_r<k>/final_summary.csv`` (written by
make_regime_configs.py and the campaign), restricts to the ten methods of the
paper's main comparison, and reports per arm: average rank of every method
on the three yardsticks, and the paired comparison of PSHI-J against MARS,
nominal qNEHVI and PSHI-E (seeds won, Wilcoxon signed-rank p, relative
difference of the means); and, paired by seed across arms (the arms share
seeds and initial designs), how PSHI-J's per-seed relative gap over MARS in a
rank-deficient arm differs from the full-rank arm.  The question it answers:
does the ordering that the paper reads across problems (PSHI-J ahead of MARS
where r < M, close where r >= M) appear when the noise rank is lowered?  The
rank-deficient laws keep the standard deviation along each spanning
direction, so the total noise variance falls by the factor r/d as well.

    python scripts/report_regime_controlled.py --results <results_dir> [--tex regime_controlled.tex]

<results_dir> holds one folder per configuration with its final_summary.csv
(the layout of the campaign zips).
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METHODS = ["pshi_jcvar", "pshi_cvar", "pshi_jvar", "pshi_mvar", "pshi_union", "pshi_e",
           "mars", "worstcase_nehvi", "expectation_nehvi", "qnehvi_nominal"]
LABEL = {"pshi_jcvar": "PSHI-J", "pshi_cvar": "PSHI-CVaR", "pshi_jvar": "PSHI-J(VaR)", "pshi_mvar": "PSHI-MVaR",
         "pshi_union": "PSHI-U", "pshi_e": "PSHI-E", "mars": "MARS", "worstcase_nehvi": "worst-case NEHVI",
         "expectation_nehvi": "expectation NEHVI", "qnehvi_nominal": "nominal qNEHVI"}
METRICS = {"indep": "final_ehvr_realized_cvar", "common": "final_ehvr_realized_cvar_common",
           "union": "final_ehvr_union_mvar_hv"}
NAME = {"dtlz2": "DTLZ2, $M=2$", "dtlz2_m3": "DTLZ2, $M=3$", "vehicle_safety": "VehicleSafety"}   # d = 6, 7 and 5: in the caption


def load(path, arm):
    f = pd.read_csv(path)
    f = f[f.method.isin(METHODS)].copy()
    f["arm"] = arm
    return f


def ranks(frame, metric):
    m = frame.groupby("method")[metric].mean().reindex(METHODS)
    return (-m).rank()


def paired(frame, metric, a, b):
    x = frame[frame.method == a].sort_values("seed")[metric].to_numpy()
    y = frame[frame.method == b].sort_values("seed")[metric].to_numpy()
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    if n == 0 or (np.all(x == 0) and np.all(y == 0)):
        return n, 0, float("nan"), float("nan")
    try:
        p = wilcoxon(x, y).pvalue
    except ValueError:
        p = 1.0
    rel = 100 * (x.mean() - y.mean()) / abs(y.mean()) if y.mean() != 0 else float("nan")
    return n, int((x > y).sum()), p, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--tex", default="")
    a = ap.parse_args()
    arms = {}
    for p in sorted(glob.glob(os.path.join(a.results, "reg_*", "final_summary.csv"))):
        stem = os.path.basename(os.path.dirname(p))
        m = re.fullmatch(r"reg_(.+)_r(\d+)", stem)
        if not m:
            continue
        problem, r = m.group(1), int(m.group(2))
        full = os.path.join(a.results, f"pshi_{problem}", "final_summary.csv")
        if problem not in arms:
            arms[problem] = {}
            if os.path.exists(full):
                arms[problem]["full"] = load(full, "full")
            else:
                print(f"missing full-rank arm {full}")
        arms[problem][f"r{r}"] = load(p, f"r{r}")
    if not arms:
        raise SystemExit(f"no reg_*/final_summary.csv under {a.results}")
    lines = []
    for problem, by_arm in arms.items():
        print(f"\n=== {problem} ===")
        for arm, f in by_arm.items():
            n_seeds = f.groupby("method").seed.nunique().min()
            print(f"--- arm {arm}: {n_seeds} seeds, {f.method.nunique()} methods")
            for k, met in METRICS.items():
                rk = ranks(f, met)
                print(f"  {k:7s}: " + ", ".join(f"{LABEL[m]} {rk[m]:.0f}" for m in METHODS if not np.isnan(rk[m])))
            for other in ("mars", "qnehvi_nominal", "pshi_e"):
                for k in ("indep", "common"):
                    n, won, p, rel = paired(f, METRICS[k], "pshi_jcvar", other)
                    print(f"  PSHI-J vs {LABEL[other]:18s} {k:6s}: won {won}/{n}, p = {p:.3f}, difference of means {rel:+.1f}%")
            rk = {k: ranks(f, met) for k, met in METRICS.items()}
            cells = []
            for k in ("indep", "common"):
                n, won, p, rel = paired(f, METRICS[k], "pshi_jcvar", "mars")
                cells.append(f"${rel:+.1f}$ ({won}/{n})" + ("$^{*}$" if p < 0.05 else ""))
            pname = NAME.get(problem, problem.replace("_", "\\_"))
            aname = "full ($r=d$)" if arm == "full" else f"$r={arm[1:]}$"
            lines.append((problem, arm, f"{pname} & {aname} & "
                          + " & ".join(f"{rk[k]['pshi_jcvar']:.0f}/{rk[k]['mars']:.0f}" for k in METRICS)
                          + " & " + " & ".join(cells)))
    # does the rank move the comparison? the per-seed relative gap of PSHI-J over MARS in each
    # rank-deficient arm against the same seed (same initial design) in the full-rank arm
    print("\n=== PSHI-J's gap over MARS, rank-deficient arm against full rank, paired by seed ===")
    across = {}
    for problem, by_arm in arms.items():
        if "full" not in by_arm:
            continue
        for arm, f in by_arm.items():
            if arm == "full":
                continue
            for k in ("indep", "common"):
                def gap(frame):
                    j = frame[frame.method == "pshi_jcvar"].set_index("seed")[METRICS[k]]
                    m = frame[frame.method == "mars"].set_index("seed")[METRICS[k]]
                    return 100 * (j - m) / m.abs()
                g0, g1 = gap(by_arm["full"]), gap(f)
                idx = g0.index.intersection(g1.index)
                x = (g1.loc[idx] - g0.loc[idx]).to_numpy()
                try:
                    p = wilcoxon(x).pvalue
                except ValueError:
                    p = 1.0
                across[(problem, arm, k)] = (len(idx), int((x > 0).sum()), p, float(np.median(x)))
                print(f"  {problem:15s} {arm} {k:6s}: gap wider on {int((x > 0).sum())}/{len(idx)} seeds, "
                      f"median change {np.median(x):+.1f} points, Wilcoxon p = {p:.3g}")
    if a.tex:
        with open(a.tex, "w") as fh:
            fh.write("% ranks of PSHI-J/MARS among the ten methods on the three yardsticks; last two columns: PSHI-J against MARS,\n"
                     "% relative difference of the seed means of the path-wise CVaR (seeds won; * Wilcoxon p < 0.05)\n")
            fh.write("% last column: change of PSHI-J's per-seed relative gap over MARS from the full-rank arm, independent noise,\n"
                     "% percentage points, median over seeds (seeds on which the gap is wider; * Wilcoxon p < 0.05, paired by seed)\n")
            fh.write("\\begin{tabular}{@{}llcccccc@{}}\n\\toprule\n & & \\multicolumn{3}{c}{rank of PSHI-J / MARS among ten} & \\multicolumn{2}{c}{PSHI-J against MARS (\\%)} & gap change \\\\\n"
                     "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\nproblem & noise rank & independent & common shock & union & independent & common shock & from full rank \\\\\n\\midrule\n")
            body = []
            for problem, arm, row in lines:
                if (problem, arm, "indep") in across:
                    n, wider, p, med = across[(problem, arm, "indep")]
                    row += f" & ${med:+.1f}$ ({wider}/{n})" + ("$^{*}$" if p < 0.05 else "")
                else:
                    row += " & ---"
                body.append(row + " \\\\")
            fh.write("\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")
        print(f"\nLaTeX table written to {a.tex}")


if __name__ == "__main__":
    main()
