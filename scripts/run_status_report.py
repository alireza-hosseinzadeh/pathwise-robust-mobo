#!/usr/bin/env python3
"""Per-configuration completion report.

``scripts/status.sh`` answers "how many seed directories exist".  That is not
the same question as "is this configuration finished", and in the v2.2.1
campaign the difference mattered a great deal: many configurations had all
fifty seed directories and a merged archive, yet held only the first three of
eleven methods, because the array task was killed partway through its method
loop and nobody resubmitted it.  Seed counts looked healthy; the comparison
was missing its own contribution.

This reports what actually determines whether a configuration can be used:

  methods   -- how many of the configured methods have every target seed
  seeds     -- the worst per-method seed count
  metric    -- whether any run has a non-zero final EHVR
  slurm     -- OOM kills, time-limit cancellations and crashes in the logs
  verdict   -- COMPLETE / PARTIAL / METRIC-ZERO / NO RESULTS

    python scripts/run_status_report.py
    python scripts/run_status_report.py --csv status.csv
    python scripts/run_status_report.py --incomplete-only
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]


def read_final_summary(path: Path):
    """method -> set of seeds, without requiring pandas."""
    counts: Dict[str, set] = collections.defaultdict(set)
    finals: List[float] = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            counts[row["method"]].add(row["seed"])
            try:
                finals.append(float(row["final_ehvr"]))
            except (TypeError, ValueError):
                pass
    return counts, finals


def slurm_failures() -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = collections.defaultdict(
        lambda: {"tasks": 0, "oom": 0, "timelimit": 0, "crash": 0})
    logs = ROOT / "slurm_logs"
    if not logs.is_dir():
        return out
    for path in logs.glob("seed_*.out"):
        m = re.match(r"seed_(.+?)\.\d+_\d+\.out$", path.name)
        if not m:
            continue
        rec = out[m.group(1)]
        rec["tasks"] += 1
        err = path.with_suffix(".err")
        if not err.exists():
            continue
        try:
            text = err.read_text(errors="ignore")
        except OSError:
            continue
        if "oom_kill event" in text:
            rec["oom"] += 1
        if "DUE TO TIME LIMIT" in text:
            rec["timelimit"] += 1
        if "Traceback (most recent call last)" in text:
            rec["crash"] += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv", metavar="PATH", default=None)
    ap.add_argument("--incomplete-only", action="store_true")
    args = ap.parse_args()

    fails = slurm_failures()
    rows: List[Dict[str, object]] = []

    for cfg_path in sorted(glob.glob(str(ROOT / "configs" / "canonical_*.json"))
        + glob.glob(str(ROOT / "configs" / "pilot_*.json"))
        + glob.glob(str(ROOT / "configs" / "abl_toy_*.json"))
        + glob.glob(str(ROOT / "configs" / "abl_gmm2_noise4x_*.json"))
        + glob.glob(str(ROOT / "configs" / "abl_opt_*.json"))
        + glob.glob(str(ROOT / "configs" / "pshi_*.json"))):
        stem = Path(cfg_path).stem
        cfg = json.loads(Path(cfg_path).read_text())
        methods = list(dict.fromkeys(cfg.get("METHODS") or []))
        target = cfg.get("N_INIT_SEEDS") or cfg.get("N_SEEDS") or 0
        fs = ROOT / "output" / stem / "final_summary.csv"
        fail = fails.get(stem, {"tasks": 0, "oom": 0, "timelimit": 0,
                                "crash": 0})

        row: Dict[str, object] = {
            "config": stem, "target_seeds": target,
            "methods_planned": len(methods), "methods_complete": 0,
            "min_seeds": 0, "metric_ok": "", "verdict": "NO RESULTS",
            "missing_methods": "all",
            "oom": fail["oom"], "time_limit": fail["timelimit"],
            "crash": fail["crash"],
        }

        if fs.exists():
            counts, finals = read_final_summary(fs)
            complete = [m for m in methods if len(counts.get(m, ())) >= target]
            missing = [m for m in methods if m not in complete]
            metric_ok = any(abs(v) > 0.0 for v in finals)
            row.update(
                methods_complete=len(complete),
                min_seeds=min((len(counts.get(m, ())) for m in methods),
                              default=0),
                metric_ok=str(metric_ok),
                missing_methods="; ".join(
                    f"{m}({len(counts.get(m, ()))}/{target})" for m in missing),
                verdict=("COMPLETE" if not missing and metric_ok
                         else "METRIC-ZERO" if not metric_ok
                         else "PARTIAL"),
            )
        rows.append(row)

    shown = [r for r in rows
             if not args.incomplete_only or r["verdict"] != "COMPLETE"]
    header = (f"{'config':<36}{'verdict':<13}{'methods':>9}{'seeds':>7}"
              f"{'metric':>8}{'oom':>6}{'t/l':>5}{'err':>5}")
    print(header)
    print("-" * len(header))
    for r in shown:
        print(f"{r['config']:<36}{r['verdict']:<13}"
              f"{r['methods_complete']}/{r['methods_planned']:<7}"
              f"{r['min_seeds']:>6}/{r['target_seeds']:<6}"
              f"{r['metric_ok']:>7}{r['oom']:>6}{r['time_limit']:>5}"
              f"{r['crash']:>5}")

    tally = collections.Counter(r["verdict"] for r in rows)
    print("-" * len(header))
    for verdict, n in tally.most_common():
        print(f"  {verdict:<14}{n}")

    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwritten: {args.csv}")


if __name__ == "__main__":
    main()
