#!/usr/bin/env python3
"""Score archived final collections with more noise realisations: the yardstick draw check.

The campaign's three yardsticks (path-wise CVaR under independent noise and
under the common shock, and the union-MVaR hypervolume) are Monte Carlo
estimates from EVAL_REALIZED_DRAWS = 256 joint realisations (supplement,
Proposition S4.5: the level of a 256-sample quantile is known to +-0.085).
This script re-scores every archived run's FINAL design collection with a
larger number of draws and writes the result NEXT TO the archive, as a CSV;
the checkpoints and the summary files are never modified, so the paper's
numbers stay what they are and the comparison is a separate table
(``scripts/report_draws_check.py``).

    python scripts/rescore_draws.py pshi_gmm2 pshi_toy --draws 2048
    python scripts/rescore_draws.py --all --draws 2048                # every pshi_* stem with an archive
    python scripts/rescore_draws.py pshi_gmm4 --draws 2048 --methods pshi_jcvar,mars --max-seeds 10

Output: ``output/<stem>/final_rescore_J<draws>.csv`` with one row per
(method, init_seed, run_seed): the stored 256-draw values and the new ones.
The seed is the run's own evaluation seed, so the first 256 of the new draws
are the draws the run was scored with.  Cost is evaluation only (no BO):
n_designs x draws exact function evaluations and draws hypervolumes per run.

v2.9.8: the independent-draw columns are scored with one pseudo-random stream per
design, while the stored values of the campaigns come from the per-design Sobol
sequences of v2.9.7, which are correlated across designs (defect (b), CHANGELOG).
So at ``--draws 256`` the difference between stored and new measures that defect, and
at 2,048 the Monte Carlo error on top of it; the common-shock columns reproduce the
stored values exactly at 256. The corrected 256-draw summaries are built by
``scripts/build_rescored_results.py``.
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import pickle
import re
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from prmobo.benchmark.evaluation import realized_front_risk  # noqa: E402
from prmobo.config import load_config  # noqa: E402
from prmobo.problems import build_context  # noqa: E402

RunKey = Tuple[int, int, str]
STORED = ["final_ehvr_realized_mean", "final_ehvr_realized_cvar", "final_ehvr_realized_var",
          "final_ehvr_joint_mvar_hv", "final_ehvr_union_mvar_hv",
          "final_ehvr_realized_mean_common", "final_ehvr_realized_cvar_common"]
NEW = ["ehvr_realized_mean", "ehvr_realized_cvar", "ehvr_realized_var", "ehvr_joint_mvar_hv",
       "ehvr_union_mvar_hv", "ehvr_realized_mean_common", "ehvr_realized_cvar_common"]


def run_key(record: Dict[str, object]) -> RunKey:
    return (int(record.get("init_seed", record.get("seed", 0))),
            int(record.get("run_seed", 0)), str(record["method"]))


def checkpoint_files(stem: str) -> List[Path]:
    files = []
    merged = ROOT / "output" / stem / "results_checkpoint.pkl"
    if merged.exists():
        files.append(merged)
    pattern = re.compile(rf"^{re.escape(stem)}_s\d+$")
    root = ROOT / "output"
    if root.is_dir():
        files += sorted(d / "results_checkpoint.pkl" for d in root.iterdir()
                        if d.is_dir() and pattern.match(d.name) and (d / "results_checkpoint.pkl").exists())
    return files


def unique_runs(stem: str) -> Dict[RunKey, Dict[str, object]]:
    unique: Dict[RunKey, Dict[str, object]] = {}
    for f in checkpoint_files(stem):
        try:
            with open(f, "rb") as fh:
                recs = list(pickle.load(fh))
        except Exception as err:  # noqa: BLE001
            print(f"[{stem}] unreadable {f}: {err!r}")
            continue
        for r in recs:
            unique.setdefault(run_key(r), r)
    return unique


def rescore_stem(stem: str, draws: int, methods: List[str] | None, max_seeds: int | None,
                 overwrite: bool) -> str:
    runs = unique_runs(stem)
    if not runs:
        print(f"[{stem}] no archived runs under output/ -- skipped")
        return "missing"
    out_dir = ROOT / "output" / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"final_rescore_J{draws}.csv"
    done: Dict[RunKey, Dict[str, str]] = {}
    if out_path.exists() and not overwrite:
        with open(out_path) as fh:
            for row in csv.DictReader(fh):
                done[(int(row["init_seed"]), int(row["run_seed"]), row["method"])] = row
    cfg = load_config(ROOT / "configs" / f"{stem}.json")
    cfg = replace(cfg, EVAL_REALIZED_DRAWS=int(draws), EVAL_REALIZED_RISK=True)
    ctx = build_context(cfg)
    todo = [k for k in sorted(runs) if k not in done
            and (methods is None or k[2] in methods)
            and (max_seeds is None or k[0] < max_seeds)]
    print(f"[{stem}] {len(runs)} archived runs; {len(done)} already rescored; {len(todo)} to do "
          f"at {draws} draws ({cfg.FUNCTION_NAME}, M={ctx.M})", flush=True)
    rows = list(done.values())
    t0 = time.time()
    for i, key in enumerate(todo, start=1):
        rec = runs[key]
        X = rec["X_final"].to(**ctx.tkwargs)
        init_seed = key[0]
        eval_base = 200_000 + 10_000 * init_seed        # == loop.run_one_method
        with torch.no_grad():
            ev = realized_front_risk(X=X, ctx=ctx, cfg=cfg, seed=eval_base)
        row = {"stem": stem, "method": key[2], "init_seed": key[0], "run_seed": key[1],
               "n_designs": int(X.shape[0]), "draws": int(draws)}
        for k in STORED:
            v = rec.get(k, float("nan"))
            row["stored_" + k.removeprefix("final_")] = float(v) if v is not None else float("nan")
        for k in NEW:
            row["J_" + k] = float(ev.get(k, float("nan")))
        rows.append(row)
        if i % 10 == 0 or i == len(todo):
            # write as we go: a timed-out task keeps what it has scored
            _write(out_path, rows)
            print(f"  {i}/{len(todo)} runs ({time.time() - t0:.0f}s)", flush=True)
    if rows:
        _write(out_path, rows)
    checks = [abs(float(r["J_ehvr_realized_mean"]) - float(r["stored_ehvr_realized_mean"]))
              / max(abs(float(r["stored_ehvr_realized_mean"])), 1e-12)
              for r in rows if _finite(r.get("stored_ehvr_realized_mean")) and _finite(r.get("J_ehvr_realized_mean"))]
    print(f"[{stem}] wrote {out_path.relative_to(ROOT)} ({len(rows)} rows); median relative change of the "
          f"expected realised hypervolume {sorted(checks)[len(checks) // 2] if checks else float('nan'):.3e}")
    return "rescored"


def _finite(v) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _write(path: Path, rows: List[Dict[str, object]]) -> None:
    cols = list(rows[0].keys())
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--all", action="store_true", help="every configs/pshi_*.json with an archive")
    ap.add_argument("--draws", type=int, default=2048)
    ap.add_argument("--methods", default="", help="comma-separated subset of methods (default: all)")
    ap.add_argument("--max-seeds", type=int, default=None, help="only init seeds below this")
    ap.add_argument("--overwrite", action="store_true", help="rescore runs already in the CSV")
    args = ap.parse_args()
    if args.all:
        stems = sorted(Path(p).stem for p in glob.glob(str(ROOT / "configs" / "pshi_*.json")))
    elif args.stems:
        stems = [s.removeprefix("configs/").removesuffix(".json") for s in args.stems]
    else:
        raise SystemExit(__doc__)
    methods = [m for m in args.methods.split(",") if m] or None
    status = {}
    for stem in stems:
        try:
            status[stem] = rescore_stem(stem, args.draws, methods, args.max_seeds, args.overwrite)
        except Exception as err:  # noqa: BLE001
            print(f"[{stem}] FAILED: {err!r}")
            status[stem] = f"error: {err!r}"
    print("=" * 70)
    for s, v in status.items():
        print(f"  {s:34s} {v}")
    if any(str(v).startswith("error") for v in status.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
