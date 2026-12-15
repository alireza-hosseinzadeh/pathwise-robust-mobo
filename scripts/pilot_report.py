#!/usr/bin/env python3
"""Paired comparison of every pilot method against MARS, on three metrics.

For each pilot configuration and each method, reports the paired difference
to MARS (same shared initial-design seed) on

  final_ehvr                 the representative path-averaged EHVR the
                             campaigns have always reported
  final_ehvr_realized_mean   the direct target E[HV(realised front)]
  final_ehvr_realized_cvar   its lower-tail CVaR at alpha

with the fraction of seeds won and a two-sided Wilcoxon p-value, and the
mean wall-clock per seed.  The redesign is worth a full campaign only if the
path acquisitions are at least on par with MARS on the direct target across
the loss cases *and* keep the win on constr.

    python scripts/pilot_report.py
    python scripts/pilot_report.py --csv pilot.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    import numpy as np
    import pandas as pd
    from scipy import stats
except ImportError as err:  # pragma: no cover
    sys.exit(f"pilot_report needs pandas and scipy: {err}")

METRICS = ["final_ehvr", "final_ehvr_realized_mean", "final_ehvr_realized_cvar", "final_ehvr_realized_var",
           "final_ehvr_joint_mvar_hv", "final_ehvr_union_mvar_hv",
           "final_ehvr_realized_mean_common", "final_ehvr_realized_cvar_common"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv", default=None)
    ap.add_argument("--baseline", default="mars")
    ap.add_argument("--prefix", default="pilot_",
                    help="config-name prefix to report on (pilot_, abl_, ...)")
    args = ap.parse_args()

    rows = []
    for cfgp in sorted(glob.glob(str(ROOT / "configs" / f"{args.prefix}*.json"))):
        stem = Path(cfgp).stem
        fs = ROOT / "output" / stem / "final_summary.csv"
        if not fs.exists():
            print(f"[{stem}] no merged archive yet")
            continue
        cfg = json.loads(Path(cfgp).read_text())
        f = pd.read_csv(fs)
        f = f[f.method.isin(cfg["METHODS"])]
        if args.baseline not in set(f.method):
            print(f"[{stem}] baseline {args.baseline!r} missing")
            continue
        wall = f.groupby("method").wallclock_total_method_time.mean() / 60.0
        for metric in METRICS:
            if metric not in f.columns:
                continue
            p = f.pivot_table(index="seed", columns="method", values=metric)
            if args.baseline not in p.columns:
                continue
            for m in p.columns:
                if m == args.baseline:
                    continue
                both = p[[m, args.baseline]].dropna()
                if len(both) < 3:
                    continue
                d = both[m] - both[args.baseline]
                denom = abs(both[args.baseline].mean()) or np.nan
                try:
                    pv = stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0
                except ValueError:
                    pv = np.nan
                rows.append(dict(config=stem.replace(args.prefix, ""),
                                 metric=metric, method=m, n=len(d),
                                 rel_pct=100 * d.mean() / denom,
                                 wins=int((d > 0).sum()), p=pv,
                                 minutes_per_seed=wall.get(m, np.nan)))
    if not rows:
        sys.exit("nothing to report yet")
    d = pd.DataFrame(rows)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
    for metric in METRICS:
        sub = d[d.metric == metric]
        if sub.empty:
            continue
        print("=" * 100)
        print(f"{metric}: paired difference to {args.baseline} "
              "(rel_pct = mean diff / |baseline mean|; wins = seeds better)")
        print("=" * 100)
        piv = sub.pivot_table(index="method", columns="config", values="rel_pct")
        print(piv.round(2).to_string())
        print()
        won = sub.groupby("method").apply(
            lambda g: f"{int((g.rel_pct > 0).sum())}/{len(g)} configs, "
                      f"{int(g.wins.sum())}/{int(g.n.sum())} seeds")
        print("configs and seeds won vs baseline:")
        print(won.to_string())
        print()
    cost = d.groupby("method").minutes_per_seed.mean().sort_values()
    print("mean wall-clock per seed (minutes):")
    print(cost.round(1).to_string())
    if args.csv:
        d.to_csv(args.csv, index=False)
        print(f"\nwritten: {args.csv}")


if __name__ == "__main__":
    main()
