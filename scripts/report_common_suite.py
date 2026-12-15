#!/usr/bin/env python3
"""The common-shock form of PSHI-J on the whole suite, read out.

Reads ``abl_pshi_common_<stem>/final_summary.csv`` (the common-shock form,
method ``pshi_jcvar`` run with PSHI_NOISE_COUPLING=common) next to the main
campaign's ``pshi_<stem>/final_summary.csv`` and reports, for every problem
that has both:

* the paired comparison of the common-shock form with the main method and with
  a list of comparators (the shared-draw moment NEHVI, ERGO-II, MARS, nominal qNEHVI, ...) on the path-wise
  CVaR under the common shock and under independent draws: problems on which
  its seed mean is higher, significant wins and losses (two-sided Wilcoxon per
  problem, paired by seed, Holm adjustment over the problems of one comparison
  and yardstick), and the median relative difference, as in stage3_tables.py;
* its average rank when inserted into the field as a 33rd method, on the
  problems that admit MARS;
* the same counts split by the realizability regime (r < M: toy, gmm3*, gmm4*).

    python scripts/report_common_suite.py --results <results_dir> [--tex common_suite.tex]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

COMPARATORS = ["pshi_jcvar", "ergo2_mv", "ergo2_ehvi", "mars", "mars_ucb", "qnehvi_nominal", "pshi_e", "expectation_nehvi", "ivar_nehvi", "bbox_inatsu", "rmobo_iu"]
LABEL = {"pshi_jcvar": "PSHI-J (independent coupling)", "ergo2_mv": "shared-draw moment NEHVI", "ergo2_ehvi": "ERGO-II", "mars": "MARS", "mars_ucb": "MARS-UCB variant",
         "qnehvi_nominal": "nominal qNEHVI", "pshi_e": "PSHI-E", "expectation_nehvi": "expectation NEHVI",
         "ivar_nehvi": "independent-VaR NEHVI", "bbox_inatsu": "bounding-box variant", "rmobo_iu": "RMOBO-IU variant"}
YARDS = {"common": "final_ehvr_realized_cvar_common", "indep": "final_ehvr_realized_cvar", "union": "final_ehvr_union_mvar_hv"}
LOW = ("toy", "gmm3", "gmm3_a08", "gmm3_a07", "gmm4", "gmm4_a08")
NAME = "pshi_jcvar_common"


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for j, i in enumerate(o):
        run = max(run, (m - j) * p[i]); adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--tex", default="")
    a = ap.parse_args()
    data = {}
    for f in sorted(glob.glob(os.path.join(a.results, "abl_pshi_common_*", "final_summary.csv"))):
        stem = os.path.basename(os.path.dirname(f))[len("abl_pshi_common_"):]
        main_f = os.path.join(a.results, f"pshi_{stem}", "final_summary.csv")
        if not os.path.isfile(main_f):
            print(f"{stem}: no main campaign folder next to it, skipped"); continue
        c = pd.read_csv(f); c = c[c.method == "pshi_jcvar"].assign(method=NAME)
        data[stem] = pd.concat([pd.read_csv(main_f), c], ignore_index=True)
    if not data:
        raise SystemExit(f"no abl_pshi_common_*/final_summary.csv under {a.results}")
    print(f"{len(data)} problems with the common-shock form: {', '.join(sorted(data))}\n")

    # paired comparisons
    summary = []
    for other in COMPARATORS:
        for y, col in YARDS.items():
            rows = []
            for k, d in data.items():
                if other not in set(d.method): continue
                A = d[d.method == NAME].set_index("seed")[col]; B = d[d.method == other].set_index("seed")[col]
                i = A.index.intersection(B.index); A, B = A.loc[i].astype(float), B.loc[i].astype(float)
                if len(A) < 3 or (np.all(A == 0) and np.all(B == 0)): continue
                x = (A - B).values; p = stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0
                rows.append(dict(problem=k, better=bool(x.mean() > 0), p=p, rel=100 * x.mean() / max(abs(B.mean()), 1e-12), low=k in LOW))
            if not rows: continue
            q = holm([r["p"] for r in rows])
            for r, qq in zip(rows, q): r["q"] = qq
            for blk, sel in (("all", rows), ("r<M", [r for r in rows if r["low"]]), ("r>=M", [r for r in rows if not r["low"]])):
                if not sel: continue
                summary.append(dict(comparator=LABEL[other], yardstick=y, block=blk, n=len(sel), better=sum(r["better"] for r in sel),
                                    holm_plus=sum(r["better"] and r["q"] < .05 for r in sel), holm_minus=sum((not r["better"]) and r["q"] < .05 for r in sel),
                                    median_rel=float(np.median([r["rel"] for r in sel]))))
    S = pd.DataFrame(summary)
    pd.set_option("display.width", 200)
    print("=== the common-shock form against each comparator (better/n, Holm +/-, median relative difference %) ===")
    print(S.round(1).to_string(index=False))

    # rank within the field as a 33rd method
    print("\n=== average rank with the common-shock form inserted into the field (problems that admit MARS) ===")
    with_mars = [k for k, d in data.items() if "mars" in set(d.method)]
    for y, col in YARDS.items():
        cols = {}
        for k in with_mars:
            m = data[k].groupby("method")[col].mean()
            if m.max() <= 0: continue
            cols[k] = (-m).rank()
        R = pd.DataFrame(cols).mean(axis=1).sort_values()
        top = R.head(8)
        print(f"{y:7s} ({len(cols)} problems): " + ", ".join(f"{m} {v:.1f}" for m, v in top.items()))

    if a.tex:
        with open(a.tex, "w") as fh:
            fh.write("% the common-shock form of PSHI-J on the whole suite: better/n (Holm +/-), median relative difference\n")
            fh.write("\\begin{tabular}{llrrr}\n\\toprule\ncomparator & yardstick & all & $r<M$ & $r\\ge M$ \\\\\n\\midrule\n")
            for other in COMPARATORS:
                for y in YARDS:
                    cells = []
                    for blk in ("all", "r<M", "r>=M"):
                        r = S[(S.comparator == LABEL[other]) & (S.yardstick == y) & (S.block == blk)]
                        cells.append("---" if r.empty else f"{int(r.better.iloc[0])}/{int(r.n.iloc[0])} ({int(r.holm_plus.iloc[0])}/{int(r.holm_minus.iloc[0])}), ${r.median_rel.iloc[0]:+.1f}\\%$")
                    fh.write(f"{LABEL[other]} & {y} & " + " & ".join(cells) + " \\\\\n")
            fh.write("\\bottomrule\n\\end{tabular}\n")
        print(f"\nLaTeX table written to {a.tex}")


if __name__ == "__main__":
    main()
