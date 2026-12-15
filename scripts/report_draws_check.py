#!/usr/bin/env python3
"""The yardstick draw check, read out: do the rankings survive eight times more noise realisations?

Reads ``<stem>/final_rescore_J<draws>.csv`` (written by rescore_draws.py next
to each archive) and compares, per problem and yardstick, the method means at
256 draws (the stored campaign values) with those at ``draws``: the Spearman
correlation of the method ranking, the largest relative change of a method
mean, and the number of pairwise orderings among the ten main methods that
flip.  The CVaR at level alpha from 256 draws averages the 26 worst
realisations; Proposition S4.5 bounds its sampling error, and this table is
the empirical check that the error does not move the comparisons.

v2.9.8: the archives keep the v2.9.7 independent-draw values for the runs that were not
repeated (per-design Sobol sequences, defect (b) of the CHANGELOG), while
rescore_draws.py scores with the corrected evaluator. So the 256-draw side of the
independent-draw mean and CVaR is taken from the re-score, ``<stem>/rescore_check_v298.csv``
(``new_*`` columns, same evaluation seed), and the comparison measures Monte Carlo error
only. The union-MVaR column is taken from the re-score as well (31 Oct 2026): the v2.9.7
evaluator drew each design's sample from a Sobol sequence and v2.9.8 from a pseudo-random
stream, which moves the union estimate (install_union_v298.py). The common-shock columns are
unchanged by the re-score and come from the archive. ``--archive-baseline`` restores the old
comparison against the archive.

    python scripts/report_draws_check.py --results <results_dir> [--draws 2048] [--tex draws_check.tex]
"""
import argparse
import glob
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

METHODS = ["pshi_jcvar", "pshi_cvar", "pshi_jvar", "pshi_mvar", "pshi_union", "pshi_e",
           "mars", "worstcase_nehvi", "expectation_nehvi", "qnehvi_nominal"]
YARDS = {"indep": "ehvr_realized_cvar", "common": "ehvr_realized_cvar_common", "union": "ehvr_union_mvar_hv",
         "mean": "ehvr_realized_mean"}


def corrected_baseline(d, path, stem):
    """Replace the 256-draw independent-draw values, union-MVaR included, by the re-score's (v2.9.8 evaluator)."""
    if not os.path.exists(path):
        raise SystemExit(f"{stem}: {path} not found; run the re-score first, or pass --archive-baseline")
    key = ["method", "init_seed", "run_seed"]
    r = pd.read_csv(path).drop_duplicates(key, keep="last").set_index(key)
    idx = pd.MultiIndex.from_frame(d[key])
    d = d.copy()
    for col in ("ehvr_realized_mean", "ehvr_realized_cvar", "ehvr_union_mvar_hv"):
        d[f"stored_{col}"] = r[f"new_{col}"].reindex(idx).to_numpy()
    missing = int(d["stored_ehvr_realized_cvar"].isna().sum())
    if missing:
        raise SystemExit(f"{stem}: {missing} runs of final_rescore_J*.csv have no row in {path}")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--draws", type=int, default=2048)
    ap.add_argument("--tex", default="")
    ap.add_argument("--archive-baseline", action="store_true",
                    help="compare with the archive's stored values (v2.9.7 evaluator for runs that were not repeated)")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.results, "*", f"final_rescore_J{a.draws}.csv")))
    if not files:
        raise SystemExit(f"no */final_rescore_J{a.draws}.csv under {a.results}")
    rows, prow, seeds_used = [], [], {}
    for p in files:
        stem = os.path.basename(os.path.dirname(p))
        d = pd.read_csv(p)
        d = d[d.method.isin(METHODS)]
        if d.empty:
            continue
        if not a.archive_baseline:
            d = corrected_baseline(d, os.path.join(os.path.dirname(p), "rescore_check_v298.csv"), stem)
        # compare every method on the same seeds: a re-scoring job that stopped early leaves some
        # methods with more seeds than others, and means over unequal seed sets are not comparable
        keys = [set(zip(g.init_seed, g.run_seed)) for _, g in d.groupby("method")]
        common = set.intersection(*keys) if keys else set()
        n_full = max(len(k) for k in keys) if keys else 0   # the most seeds any method has in this file
        d = d[[(s, r) in common for s, r in zip(d.init_seed, d.run_seed)]]
        seeds_used[stem.removeprefix("pshi_")] = (len(common), n_full)
        for k, col in YARDS.items():
            old = d.groupby("method")[f"stored_{col}"].mean()
            new = d.groupby("method")[f"J_{col}"].mean()
            both = pd.concat([old, new], axis=1, keys=["old", "new"]).dropna()
            if len(both) < 3 or both["old"].abs().max() == 0:
                continue
            rho = spearmanr(both["old"], both["new"]).correlation
            rel = ((both["new"] - both["old"]).abs() / both["old"].abs().replace(0, np.nan)).max() * 100
            flips = sum(1 for m1, m2 in itertools.combinations(both.index, 2)
                        if np.sign(both.old[m1] - both.old[m2]) != np.sign(both.new[m1] - both.new[m2]))
            per_run = ((d[f"J_{col}"] - d[f"stored_{col}"]).abs() / d[f"stored_{col}"].abs().replace(0, np.nan)).median() * 100
            rows.append({"problem": stem.removeprefix("pshi_"), "yardstick": k, "methods": len(both), "spearman": rho,
                         "max_rel_change_of_mean_pct": rel, "pair_flips": flips, "pairs": len(both) * (len(both) - 1) // 2,
                         "median_rel_change_per_run_pct": per_run})
            # the paired counts: PSHI-J against each of the other main methods, by seed, at 256 and at `draws` draws
            A = d[d.method == "pshi_jcvar"].set_index(["init_seed", "run_seed"])
            for other in METHODS[1:]:
                B = d[d.method == other].set_index(["init_seed", "run_seed"])
                idx = A.index.intersection(B.index)
                if len(idx) == 0:
                    continue
                res = {}
                for tag in ("stored", "J"):
                    x = (A.loc[idx, f"{tag}_{col}"] - B.loc[idx, f"{tag}_{col}"]).astype(float).to_numpy()
                    pv = wilcoxon(x).pvalue if np.any(x != 0) else 1.0
                    res[tag] = (int((x > 0).sum()), pv)
                prow.append({"problem": stem.removeprefix("pshi_"), "yardstick": k, "against": other, "seeds": len(idx),
                             "won_256": res["stored"][0], f"won_{a.draws}": res["J"][0],
                             "verdict_changed": (res["stored"][1] < 0.05) != (res["J"][1] < 0.05)})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    short = {k: v for k, v in seeds_used.items() if v[0] < v[1]}
    print("seeds shared by all methods, per problem: " + ", ".join(f"{k} {v[0]}" for k, v in seeds_used.items())
          + ("" if not short else "  (incomplete re-scoring: " + ", ".join(f"{k}: {v[0]} seeds shared, at most {v[1]} per method" for k, v in short.items()) + ")"))
    print(out.round(3).to_string(index=False))
    agg = out.groupby("yardstick").agg(problems=("problem", "nunique"), min_spearman=("spearman", "min"),
                                       median_spearman=("spearman", "median"),
                                       max_rel_change_pct=("max_rel_change_of_mean_pct", "max"),
                                       flips=("pair_flips", "sum"), pairs=("pairs", "sum"),
                                       median_run_change_pct=("median_rel_change_per_run_pct", "median")).round(3)
    print("\n=== across problems ===")
    print(agg.to_string())
    pr = pd.DataFrame(prow)
    pr["won_change"] = (pr[f"won_{a.draws}"] - pr["won_256"]).abs()
    pagg = pr.groupby("yardstick").agg(pairs=("against", "size"), unchanged=("won_change", lambda s: int((s == 0).sum())),
                                       largest_change=("won_change", "max"), verdicts_changed=("verdict_changed", "sum"))
    print("\n=== PSHI-J against the other main methods, seeds won (per problem, Wilcoxon at 5%) ===")
    print(pagg.to_string())
    if a.tex:
        with open(a.tex, "w") as fh:
            fh.write(f"% method means at 256 against {a.draws} realisations, final collections\n")
            fh.write("\\begin{tabular}{lrcrrrr}\n\\toprule\n & & Spearman & orderings & largest change & seed counts & verdicts \\\\\n"
                     "yardstick & problems & min / median & that flip & of a mean (\\%) & unchanged (largest change) & changed \\\\\n\\midrule\n")
            for k, r in agg.iterrows():
                q = pagg.loc[k]
                fh.write(f"{k} & {int(r.problems)} & {r.min_spearman:.2f} / {r.median_spearman:.2f} & "
                         f"{int(r.flips)}/{int(r.pairs)} & {r.max_rel_change_pct:.1f} & "
                         f"{int(q.unchanged)}/{int(q.pairs)} ({int(q.largest_change)}) & {int(q.verdicts_changed)}/{int(q.pairs)} \\\\\n")
            fh.write("\\bottomrule\n\\end{tabular}\n")
        print(f"\nLaTeX table written to {a.tex}")


if __name__ == "__main__":
    main()
