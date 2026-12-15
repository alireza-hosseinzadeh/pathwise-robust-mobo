#!/usr/bin/env python3
"""PSHI-tau (the capped form with a greedy guarantee) against PSHI-J and PSHI-E, paired by seed.

Reads ``abl_pshi_capped*_<stem>/final_summary.csv`` (the PSHI-tau runs) and
``pshi_<stem>/final_summary.csv`` (the campaign, for pshi_jcvar and pshi_e)
from a results tree and reports, per problem and cap variant: the mean of
the three yardsticks, the risk premium theta = 1 - CVaR/mean of the final
collections, and the paired comparison of PSHI-tau with PSHI-J and with
PSHI-E (seeds won, Wilcoxon p, median relative difference).  The question:
how much of PSHI-J's robust performance does the guaranteed form keep?

    python scripts/report_capped.py --results <results_dir> [--tex capped.tex]
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS = {"indep": "final_ehvr_realized_cvar", "common": "final_ehvr_realized_cvar_common",
           "union": "final_ehvr_union_mvar_hv", "mean": "final_ehvr_realized_mean"}
NAME = {"toy": "ToyRobust", "gmm2": "GMM$_2$", "gmm2_noise4x": "GMM$_2$, $4\\sigma$", "gmm3": "GMM$_3$", "gmm4": "GMM$_4$",
        "dtlz4": "DTLZ4", "penicillin": "Penicillin", "bc": "c-Branin--Currin"}


def paired(x, y):
    n = min(len(x), len(y)); x, y = x[:n], y[:n]
    if n == 0 or (np.all(x == 0) and np.all(y == 0)):
        return n, 0, float("nan"), float("nan")
    try:
        p = wilcoxon(x, y).pvalue
    except ValueError:
        p = 1.0
    rel = 100 * (x.mean() - y.mean()) / abs(y.mean()) if y.mean() != 0 else float("nan")
    return n, int((x > y).sum()), p, rel


def series(frame, method, metric):
    return frame[frame.method == method].sort_values("seed")[metric].to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--tex", default="")
    a = ap.parse_args()
    rows, lines = [], []
    for p in sorted(glob.glob(os.path.join(a.results, "abl_pshi_capped*", "final_summary.csv"))):
        stem = os.path.basename(os.path.dirname(p))
        m = re.fullmatch(r"abl_pshi_(capped(?:_q|_m2)?)_(.+)", stem)
        if not m:
            continue
        variant, problem = m.group(1), m.group(2)
        base = os.path.join(a.results, f"pshi_{problem}", "final_summary.csv")
        if not os.path.exists(base):
            print(f"missing campaign rows for {problem}: {base}")
            continue
        cap, camp = pd.read_csv(p), pd.read_csv(base)
        f = pd.concat([cap[cap.method == "pshi_capped"], camp[camp.method.isin(["pshi_jcvar", "pshi_e"])]])
        print(f"\n=== {problem} ({variant}): {int((f.method == 'pshi_capped').sum())} PSHI-tau seeds ===")
        means = f.groupby("method")[list(METRICS.values())].mean()
        means["premium"] = 1 - means[METRICS["indep"]] / means[METRICS["mean"]].replace(0, np.nan)
        print(means.rename(columns={v: k for k, v in METRICS.items()}).round(4).to_string())
        cells = []
        for other in ("pshi_jcvar", "pshi_e"):
            for k in ("indep", "common", "union"):
                n, won, pv, rel = paired(series(f, "pshi_capped", METRICS[k]), series(f, other, METRICS[k]))
                print(f"  PSHI-tau vs {other:10s} {k:6s}: won {won}/{n}, p = {pv:.3f}, median diff {rel:+.1f}%")
                rows.append({"problem": problem, "variant": variant, "against": other, "yardstick": k,
                             "seeds": n, "won": won, "p": pv, "rel_diff_pct": rel})
                if k != "union":
                    cells.append(f"${rel:+.1f}$ ({won}/{n})" + ("$^{*}$" if pv < 0.05 else ""))
        pname = NAME.get(problem, problem.replace("_", "\\_"))
        lines.append(f"{pname} & {variant.replace('_', ' ')} & " + " & ".join(cells) + " \\\\")
    if not rows:
        raise SystemExit(f"no abl_pshi_capped*/final_summary.csv under {a.results}")
    out = pd.DataFrame(rows)
    summary = out.groupby(["variant", "against", "yardstick"]).agg(problems=("problem", "nunique"),
                                                                   won_problems=("rel_diff_pct", lambda s: int((s > 0).sum())),
                                                                   median_rel=("rel_diff_pct", "median")).round(2)
    print("\n=== across problems (PSHI-tau against ...) ===")
    print(summary.to_string())
    if a.tex:
        with open(a.tex, "w") as fh:
            fh.write("% PSHI-tau against PSHI-J and PSHI-E: relative difference of the seed means (seeds won; * Wilcoxon p < 0.05),\n"
                     "% path-wise CVaR under independent noise and under the common shock\n")
            fh.write("\\begin{tabular}{llcccc}\n\\toprule\n & & \\multicolumn{2}{c}{against PSHI-J} & \\multicolumn{2}{c}{against PSHI-E} \\\\\n"
                     "problem & cap & independent & common & independent & common \\\\\n\\midrule\n")
            fh.write("\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
        print(f"\nLaTeX table written to {a.tex}")


if __name__ == "__main__":
    main()
