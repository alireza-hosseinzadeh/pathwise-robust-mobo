#!/usr/bin/env python3
"""Put the union-MVaR column of every final summary on the v2.9.8 evaluator (31 Oct 2026).

build_rescored_results.py --install replaced the independent-draw columns of the runs that
v2.9.8 did not repeat (mean, CVaR, VaR and joint-MVaR hypervolume) and kept their union-MVaR
hypervolume from the archive, because defect (b) does not touch a per-design quantity. The
estimator changed all the same: v2.9.7 drew each design's sample from a scrambled Sobol
sequence and v2.9.8 from a pseudo-random stream, and the hypervolume of a union of sampled
MVaR sets is biased upward by the sampling error, more so under pseudo-random draws. On the
runs that stand the re-score raises the union column by a median factor of 1.005 over
(problem, method) pairs, by 1.31 on ToyRobust and by 2.1 on Branin-Currin, so a summary
that keeps the archive's union values for the runs that stand and the v2.9.8 values for the
repeated runs scores the two groups with different estimators. The joint-MVaR column, which
was replaced, and the archive's union column then also break U_VaR <= Q_VaR (the commutation
theorem of the paper) on about 5% of the collections, which no single evaluator does.

This script copies ``new_ehvr_union_mvar_hv`` of ``<stem>/rescore_check_v298.csv`` (the
v2.9.8 evaluator at the campaign's seed and number of draws, already computed by the
re-score) into ``final_summary.csv`` for every row written before v2.9.8. Rows written by
v2.9.8 must already carry that value (checked). Every summary row must have its re-scored
run, matched by (method, seed), seed = 1000 init_seed + run_seed, and confirmed by the installed independent-draw CVaR; a stem
that fails a check is reported and left unchanged. The summary is kept once as
``final_summary_preunion.csv``. Running it again changes nothing.

    python scripts/install_union_v298.py --results output                # every stem
    python scripts/install_union_v298.py --results output --dry-run      # report only
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

COL = "final_ehvr_union_mvar_hv"


def install(stem_dir, dry_run=False, rtol=1e-9):
    stem = os.path.basename(stem_dir)
    fs_path, rc_path = os.path.join(stem_dir, "final_summary.csv"), os.path.join(stem_dir, "rescore_check_v298.csv")
    if not (os.path.exists(fs_path) and os.path.exists(rc_path)):
        return stem, "skipped (no final_summary.csv or rescore_check_v298.csv)", None
    fs, rc = pd.read_csv(fs_path), pd.read_csv(rc_path)
    # a summary row's seed is 1000 * init_seed + run_seed (loop.run_one_method)
    rc["seed"] = 1000 * rc.init_seed.astype(int) + rc.run_seed.astype(int)
    rc = rc.drop_duplicates(["method", "seed"], keep="last").set_index(["method", "seed"])
    key = pd.MultiIndex.from_arrays([fs.method.astype(str), fs.seed.astype(int)])
    missing = [k for k in key if k not in rc.index]
    if missing:
        return stem, f"FAILED: {len(missing)} summary rows have no re-scored run, e.g. {missing[0]}", None
    r = rc.loc[key]
    # the row match: the installed independent-draw CVaR is the re-score's
    a, b = fs.final_ehvr_realized_cvar.to_numpy(float), r.new_ehvr_realized_cvar.to_numpy(float)
    bad = ~np.isclose(a, b, rtol=1e-7, atol=1e-12, equal_nan=True)
    if bad.any():
        return stem, f"FAILED: {int(bad.sum())} rows whose CVaR is not the re-score's (summary not installed?)", None
    old_version = (r.version.astype(str) == "<=2.9.7").to_numpy()
    new_union = r.new_ehvr_union_mvar_hv.to_numpy(float)
    # rows written by v2.9.8 already hold the v2.9.8 value
    v8 = ~old_version
    if v8.any() and not np.allclose(fs[COL].to_numpy(float)[v8], new_union[v8], rtol=rtol, atol=1e-12, equal_nan=True):
        return stem, "FAILED: rows written by v2.9.8 differ from their re-scored union value", None
    before = fs[COL].to_numpy(float).copy()
    after = np.where(old_version, new_union, before)
    ok = old_version & (before > 0) & (after > 0)
    ratio = float(np.median(after[ok] / before[ok])) if ok.any() else float("nan")
    changed = int((old_version & ~np.isclose(before, after, rtol=rtol, atol=1e-12, equal_nan=True)).sum())
    if not dry_run and changed:
        keep = os.path.join(stem_dir, "final_summary_preunion.csv")
        if not os.path.exists(keep):
            fs.to_csv(keep, index=False)
        fs[COL] = after
        fs.to_csv(fs_path, index=False)
    return stem, f"{int(old_version.sum())} rows written before v2.9.8, {changed} changed" + ("" if dry_run else ", installed" if changed else ""), ratio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="the folder that holds <stem>/final_summary.csv")
    ap.add_argument("stems", nargs="*", help="stems to treat (default: every folder with both files)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    dirs = [os.path.join(a.results, s) for s in a.stems] if a.stems else sorted(
        os.path.dirname(f) for f in glob.glob(os.path.join(a.results, "*", "rescore_check_v298.csv")))
    ratios, failed = [], []
    for d in dirs:
        stem, msg, ratio = install(d, a.dry_run)
        print(f"[{stem}] {msg}" + ("" if ratio is None or np.isnan(ratio) else f"; median new/old {ratio:.4f}"))
        if msg.startswith("FAILED"):
            failed.append(stem)
        elif ratio is not None and not np.isnan(ratio):
            ratios.append(ratio)
    if ratios:
        print(f"{len(dirs)} stems; median over stems of the median ratio new/old union value: {np.median(ratios):.4f}")
    if failed:
        raise SystemExit(f"{len(failed)} stems failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
