#!/usr/bin/env python3
"""Per-problem means of every method on every yardstick, over the 20 seeds.

    python problem_method_means.py --results <results_dir> [--out problem_method_means.csv] [--all-methods]

<results_dir> holds one folder per configuration, pshi_<name>/final_summary.csv,
with one row per method and seed (written by scripts/merge_seeds.py of the
benchmark code). Configurations that repeat another one for the methods
compared in the paper (identical results of the PSHI family: the batch-size
copies, the n_w sweep and the toy-based copies) are collapsed to one distinct
problem, named by the shortest configuration name of the group.

The output has one row per distinct problem and method, with the mean over
seeds of the path-wise CVaR under independent draws and under the common shock,
the union-MVaR hypervolume, the path-averaged hypervolume under both noise
models, and the wall-clock seconds per run. It is the input of Figures 2 and S6
(figure_code/make_paper_figures.py) and of analyze_regimes.py. By default the
ten methods of the second campaign are written; --all-methods writes every
method present (the 32 of the third campaign), which Figure 2 needs for the
ranks within the whole field.

For the final figures the same file is written by stage3_tables.py into its output folder, from
the tables after its replacement rules (the het, clamped and fixed-draw single-path runs), so
that the figures and the tables agree; this script reads the raw summaries.
"""
import argparse, collections, glob, hashlib, os
import pandas as pd

METHODS = ["pshi_jcvar", "pshi_cvar", "pshi_jvar", "pshi_mvar", "pshi_union", "mars", "worstcase_nehvi",
           "pshi_e", "expectation_nehvi", "qnehvi_nominal"]
FAMILY = ["pshi_jcvar", "pshi_jvar", "pshi_mvar", "pshi_union"]
COLUMNS = ["final_ehvr_realized_cvar", "final_ehvr_realized_cvar_common", "final_ehvr_union_mvar_hv",
           "final_ehvr_realized_mean", "final_ehvr_realized_mean_common", "wallclock_total_method_time"]


def distinct_problems(results_dir):
    """{name: per-seed table} with duplicate configurations collapsed."""
    tables = {os.path.basename(os.path.dirname(f)).replace("pshi_", "", 1): pd.read_csv(f)
              for f in sorted(glob.glob(os.path.join(results_dir, "pshi_*", "final_summary.csv")))}
    groups = collections.defaultdict(list)
    for name, d in tables.items():
        s = d[d.method.isin(FAMILY)].sort_values(["method", "seed"])[["method", "seed", "final_ehvr_realized_cvar"]]
        groups[hashlib.md5(s.round(10).to_csv(index=False).encode()).hexdigest()].append(name)
    return {min(v, key=len): tables[min(v, key=len)] for v in groups.values()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="problem_method_means.csv")
    ap.add_argument("--all-methods", action="store_true", help="write every method present, not only the ten of the second campaign")
    a = ap.parse_args()
    rows = []
    for name, d in sorted(distinct_problems(a.results).items()):
        if not a.all_methods:
            d = d[d.method.isin(METHODS)]
        m = d.groupby("method")[[c for c in COLUMNS if c in d.columns]].mean().reset_index()
        m.insert(0, "problem", name); rows.append(m)
    out = pd.concat(rows, ignore_index=True).sort_values(["problem", "method"])[["problem", "method"] + COLUMNS]
    out.to_csv(a.out, index=False)
    print(f"{a.out}: {out.problem.nunique()} distinct problems, {len(out)} rows")
