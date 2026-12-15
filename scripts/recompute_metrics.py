#!/usr/bin/env python3
"""Recompute EHVR trajectories from stored designs, without re-running BO.

Why this works
--------------
Every completed run in ``results_checkpoint.pkl`` stores ``X_final``: the full
design matrix in the order the designs were acquired -- the shared initial
design first, then one batch per iteration.  The EHVR of iteration ``t`` is a
deterministic function of the first ``n_initial + t * batch_size`` rows of
that matrix and a seed derived from the initial-design seed alone
(``200_000 + 10_000 * init_seed``, the same for every method).  It does not
depend on the surrogate, the acquisition, or anything else that was expensive
to produce.

So a run whose metric was computed against a broken reference point does not
need to be re-optimised.  Replaying the stored design prefix against a
corrected reference point reproduces exactly the trajectory the run would
have reported had the reference point been right the first time -- at
evaluation cost only.  The same pass adds the realised-front risk measures
(direct mean and CVaR; see ``evaluation.realized_front_risk``) to every
archived run, so the existing campaigns can be re-scored on the metric the
path acquisitions target without re-running anything.

What it touches
---------------
Both the merged archive ``output/<stem>/results_checkpoint.pkl`` and every
per-seed checkpoint ``output/<stem>_s<N>/results_checkpoint.pkl``.  Each
unique (init_seed, run_seed, method) run is recomputed once and written back
to every file that held it, so the merged and per-seed views can never
disagree afterwards.  Every file is first copied to ``*.premetric``.

Usage
-----
    python scripts/recompute_metrics.py canonical_bnh
    python scripts/recompute_metrics.py --all
    python scripts/recompute_metrics.py --all --only-degenerate
    python scripts/recompute_metrics.py --all --dry-run
"""
from __future__ import annotations

import argparse
import glob
import math
import json
import pickle
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from prmobo.config import load_config  # noqa: E402
from prmobo.benchmark.evaluation import (  # noqa: E402
    DesignMeasureCache,
    evaluate_design_collection,
)
from prmobo.benchmark.loop import (  # noqa: E402
    write_trajectory_csv,
    write_final_summary_csv,
    write_aggregate_summary_csv,
    write_metric_health,
    compute_statistical_analysis,
    write_statistical_analysis_csvs,
)
from prmobo.problems import build_context  # noqa: E402
from prmobo.utils.sampling import sobol_dirichlet_stick_breaking  # noqa: E402

RunKey = Tuple[int, int, str]


# ---------------------------------------------------------------------------

def run_key(record: Dict[str, object]) -> RunKey:
    return (int(record.get("init_seed", record.get("seed", 0))),
            int(record.get("run_seed", 0)), str(record["method"]))


def seed_dirs(stem: str) -> List[Path]:
    pattern = re.compile(rf"^{re.escape(stem)}_s\d+$")
    root = ROOT / "output"
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir()
                  if p.is_dir() and pattern.match(p.name))


def checkpoint_files(stem: str) -> List[Path]:
    files = []
    merged = ROOT / "output" / stem / "results_checkpoint.pkl"
    if merged.exists():
        files.append(merged)
    files += [d / "results_checkpoint.pkl" for d in seed_dirs(stem)
              if (d / "results_checkpoint.pkl").exists()]
    return files


def load_records(path: Path) -> List[Dict[str, object]]:
    with open(path, "rb") as fh:
        return list(pickle.load(fh))


def infer_n_initial(record: Dict[str, object]) -> int:
    """Rows of ``X_final`` that predate the first acquired batch."""
    n_rows = int(record["X_final"].shape[0])
    batch = int(record.get("batch_size", 1) or 1)
    n_iter = len(record.get("ehvr_trajectory", [])) - 1
    if n_iter < 0:
        raise ValueError("record has no EHVR trajectory")
    return n_rows - batch * n_iter


def recompute_one(record: Dict[str, object], ctx, cfg, eval_directions
                  ) -> Dict[str, object]:
    """Replay one run's design prefix and rebuild its EHVR trajectory."""
    X = record["X_final"].to(**ctx.tkwargs)
    batch = int(record.get("batch_size", 1) or 1)
    init_seed = int(record.get("init_seed", record.get("seed", 0)))
    n_initial = infer_n_initial(record)
    if n_initial <= 0 or n_initial > X.shape[0]:
        raise ValueError(
            f"cannot infer the initial-design size for {record['method']} "
            f"seed {init_seed} (X_final has {X.shape[0]} rows, batch {batch})"
        )

    eval_base = 200_000 + 10_000 * init_seed        # == loop.run_one_method
    cache = DesignMeasureCache()
    n_steps = (int(X.shape[0]) - n_initial) // batch

    ehvr, modes, gaps, viol, reps = [], [], [], [], []
    rmean, rcvar, rvar, rmvar, rumvar, rcmean, rccvar = [], [], [], [], [], [], []
    nan = float("nan")
    with torch.no_grad():
        for t in range(n_steps + 1):
            ev = evaluate_design_collection(
                X=X[: n_initial + t * batch], ctx=ctx, cfg=cfg,
                eval_directions=eval_directions, seed=eval_base, cache=cache,
            )
            ehvr.append(ev["ehvr"])
            modes.append(ev["mode"])
            gaps.append(ev["union_hv_gap"])
            viol.append(ev["mean_contour_violation"])
            reps.append(ev["mean_active_representatives"])
            rmean.append(ev.get("ehvr_realized_mean", nan))
            rcvar.append(ev.get("ehvr_realized_cvar", nan))
            rvar.append(ev.get("ehvr_realized_var", nan))
            rmvar.append(ev.get("ehvr_joint_mvar_hv", nan))
            rumvar.append(ev.get("ehvr_union_mvar_hv", nan))
            rcmean.append(ev.get("ehvr_realized_mean_common", nan))
            rccvar.append(ev.get("ehvr_realized_cvar_common", nan))

    out = dict(record)
    out["ehvr_trajectory"] = ehvr
    out["ehvr_modes"] = modes
    out["union_hv_gap_trajectory"] = gaps
    out["contour_violation_trajectory"] = viol
    out["active_representatives_trajectory"] = reps
    out["initial_ehvr"] = ehvr[0]
    out["final_ehvr"] = ehvr[-1]
    out["ehvr_gain"] = ehvr[-1] - ehvr[0]
    out["final_union_hv_gap"] = gaps[-1]
    out["ehvr_realized_mean_trajectory"] = rmean
    out["ehvr_realized_cvar_trajectory"] = rcvar
    out["final_ehvr_realized_mean"] = rmean[-1]
    out["final_ehvr_realized_cvar"] = rcvar[-1]
    out["ehvr_realized_var_trajectory"] = rvar
    out["ehvr_joint_mvar_hv_trajectory"] = rmvar
    out["final_ehvr_realized_var"] = rvar[-1]
    out["final_ehvr_joint_mvar_hv"] = rmvar[-1]
    out["ehvr_union_mvar_hv_trajectory"] = rumvar
    out["final_ehvr_union_mvar_hv"] = rumvar[-1]
    out["ehvr_realized_mean_common_trajectory"] = rcmean
    out["ehvr_realized_cvar_common_trajectory"] = rccvar
    out["final_ehvr_realized_mean_common"] = rcmean[-1]
    out["final_ehvr_realized_cvar_common"] = rccvar[-1]
    out["metric_recomputed"] = True
    out["metric_reference_point"] = [float(v) for v in ctx.ref_point]
    return out


# Columns added to the evaluation after the first PSHI campaign (v2.5.1 to
# v2.5.3). Runs made before then lack them; runs made since carry them.
NEW_FINAL_KEYS = {
    "final_ehvr_realized_var": "ehvr_realized_var",
    "final_ehvr_joint_mvar_hv": "ehvr_joint_mvar_hv",
    "final_ehvr_union_mvar_hv": "ehvr_union_mvar_hv",
    "final_ehvr_realized_mean_common": "ehvr_realized_mean_common",
    "final_ehvr_realized_cvar_common": "ehvr_realized_cvar_common",
}


def _finite(v) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def needs_final_rescore(record: Dict[str, object]) -> bool:
    """True when the run lacks any of the columns in ``NEW_FINAL_KEYS``."""
    return not all(_finite(record.get(k)) for k in NEW_FINAL_KEYS)


def recompute_final(record: Dict[str, object], ctx, cfg, eval_directions
                    ) -> Dict[str, object]:
    """Score the run's FINAL collection only, and add the missing columns.

    One evaluation instead of one per iteration (about 50 times cheaper);
    trajectories and the columns the run already has are left as they are.
    The evaluation uses the run's own seed, so it reproduces the draws the run
    used for its last iteration; ``final_rescore_mean_check`` records the
    relative difference between the recomputed and the stored expected
    realised hypervolume, which should be zero up to rounding.
    """
    X = record["X_final"].to(**ctx.tkwargs)
    init_seed = int(record.get("init_seed", record.get("seed", 0)))
    eval_base = 200_000 + 10_000 * init_seed        # == loop.run_one_method
    with torch.no_grad():
        ev = evaluate_design_collection(
            X=X, ctx=ctx, cfg=cfg, eval_directions=eval_directions,
            seed=eval_base, cache=DesignMeasureCache(),
        )
    out = dict(record)
    for key, src in NEW_FINAL_KEYS.items():
        out[key] = ev.get(src, float("nan"))
    old, new = record.get("final_ehvr_realized_mean"), ev.get("ehvr_realized_mean")
    out["final_rescore_mean_check"] = (
        abs(float(new) - float(old)) / max(abs(float(old)), 1e-12)
        if _finite(old) and _finite(new) else float("nan"))
    out["metric_recomputed_final"] = True
    return out


def is_degenerate(records: List[Dict[str, object]]) -> bool:
    return bool(records) and all(
        abs(float(r.get("final_ehvr", 0.0))) == 0.0 for r in records)


def recompute_stem(stem: str, dry_run: bool, only_degenerate: bool,
                   final_only: bool = False) -> Dict[str, object]:
    files = checkpoint_files(stem)
    if not files:
        print(f"[{stem}] no checkpoints -- nothing to recompute")
        return {"stem": stem, "status": "missing"}

    per_file: Dict[Path, List[Dict[str, object]]] = {}
    unique: Dict[RunKey, Dict[str, object]] = {}
    for f in files:
        try:
            recs = load_records(f)
        except Exception as err:  # noqa: BLE001
            print(f"[{stem}] unreadable {f}: {err!r}")
            continue
        per_file[f] = recs
        for r in recs:
            unique.setdefault(run_key(r), r)

    if not unique:
        print(f"[{stem}] checkpoints are empty")
        return {"stem": stem, "status": "empty"}

    merged_recs = per_file.get(ROOT / "output" / stem / "results_checkpoint.pkl")
    was_degenerate = is_degenerate(merged_recs or list(unique.values()))
    if only_degenerate and not was_degenerate:
        print(f"[{stem}] metric already informative -- skipped")
        return {"stem": stem, "status": "skipped"}

    cfg = load_config(ROOT / "configs" / f"{stem}.json")
    ctx = build_context(cfg)
    ref = [float(v) for v in ctx.ref_point]
    old_ref = None
    rc = ROOT / "output" / stem / "resolved_config.json"
    if rc.exists():
        try:
            old_ref = json.load(open(rc)).get("REFERENCE_POINT")
        except Exception:  # noqa: BLE001
            old_ref = None

    print(f"[{stem}] {len(unique)} unique runs in {len(per_file)} files | "
          f"old ref {old_ref} -> new ref {ref} "
          f"({getattr(cfg, 'RESOLVED_REFERENCE_POINT_SOURCE', 'config')})")
    if dry_run:
        return {"stem": stem, "status": "dry-run", "n_runs": len(unique),
                "n_files": len(per_file), "old_ref": old_ref, "new_ref": ref,
                "was_degenerate": was_degenerate}

    eval_directions = sobol_dirichlet_stick_breaking(   # == loop.run_benchmark
        n=cfg.N_REPRESENTATIVES, m=ctx.M, simplex_eps=cfg.SIMPLEX_EPS,
        seed=12_345, dtype=cfg.DTYPE, device=ctx.device,
    )

    updated: Dict[RunKey, Dict[str, object]] = {}
    failed = changed = 0
    t0 = time.time()
    todo = [k for k, r in unique.items() if not final_only or needs_final_rescore(r)]
    if final_only:
        print(f"[{stem}] final-only: {len(todo)} runs lack the new columns, "
              f"{len(unique) - len(todo)} already have them", flush=True)
    for i, key in enumerate(todo, start=1):
        rec = unique[key]
        try:
            updated[key] = (recompute_final(rec, ctx, cfg, eval_directions) if final_only
                            else recompute_one(rec, ctx, cfg, eval_directions))
            changed += 1
        except Exception as err:  # noqa: BLE001
            failed += 1
            print(f"  ! {key}: {err}")
        if i % 25 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} runs ({time.time() - t0:.0f}s)",
                  flush=True)
    for key, rec in unique.items():
        updated.setdefault(key, rec)
    if changed == 0:
        print(f"[{stem}] nothing to change ({failed} failures); no file written\n")
        return {"stem": stem, "status": "unchanged" if failed == 0 else "error: all runs failed",
                "n_runs": len(unique), "failed": failed}

    # Write every file back with its own records replaced.
    for f, recs in per_file.items():
        backup = f.with_suffix(".pkl.premetric")
        if not backup.exists():                 # never overwrite the original
            shutil.copy2(f, backup)
        new_recs = [updated.get(run_key(r), r) for r in recs]
        tmp = f.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(new_recs, fh)
        tmp.replace(f)

    # Regenerate the merged summaries if a merged archive exists.
    merged_path = ROOT / "output" / stem / "results_checkpoint.pkl"
    health = None
    if merged_path in per_file:
        recs = [updated.get(run_key(r), r) for r in per_file[merged_path]]
        out = ROOT / "output" / stem
        write_trajectory_csv(recs, cfg)
        write_final_summary_csv(recs, cfg)
        write_aggregate_summary_csv(recs, cfg)
        methods = {str(r["method"]) for r in recs}
        seeds = {int(r.get("init_seed", r.get("seed", 0))) for r in recs}
        if (cfg.BASELINE_METHOD in methods and len(methods) >= 2
                and len(seeds) >= 2):
            write_statistical_analysis_csvs(
                compute_statistical_analysis(recs, cfg), cfg)
        health = write_metric_health(recs, cfg, out)
        with open(out / "resolved_config.json", "w") as fh:
            from prmobo.config import config_as_json
            json.dump(config_as_json(cfg), fh, indent=2, default=str)

    if final_only:
        checks = [float(r["final_rescore_mean_check"]) for r in updated.values()
                  if _finite(r.get("final_rescore_mean_check"))]
        worst = max(checks) if checks else float("nan")
        verdict = "rescored" if failed == 0 else f"error: {failed} runs failed"
        print(f"[{stem}] {verdict}: {changed} runs given the new columns; "
              f"reproducibility check, largest relative difference in the expected "
              f"realised hypervolume: {worst:.2e}\n")
        return {"stem": stem, "status": verdict, "n_runs": len(updated),
                "changed": changed, "failed": failed, "worst_check": worst}

    n_nonzero = sum(1 for r in updated.values()
                    if abs(float(r.get("final_ehvr", 0.0))) > 0.0)
    verdict = ("recovered" if was_degenerate and n_nonzero > 0
               else "still degenerate" if n_nonzero == 0 else "refreshed")
    print(f"[{stem}] {verdict}: {n_nonzero}/{len(updated)} runs now have a "
          f"non-zero final EHVR ({failed} failures)\n")
    return {"stem": stem, "status": verdict, "n_runs": len(updated),
            "n_nonzero": n_nonzero, "failed": failed,
            "old_ref": old_ref, "new_ref": ref}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stems", nargs="*", help="config stems, e.g. canonical_bnh")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only-degenerate", action="store_true",
                    help="skip archives whose metric is already informative")
    ap.add_argument("--dry-run", action="store_true",
                    help="report the reference-point change, write nothing")
    ap.add_argument("--final-only", action="store_true",
                    help="score only each run's final collection, and only runs that "
                         "lack the columns added after the first PSHI campaign")
    args = ap.parse_args()

    if args.all:
        stems = sorted(Path(p).stem for pattern in ("canonical_*.json", "pshi_*.json")
                       for p in glob.glob(str(ROOT / "configs" / pattern)))
    elif args.stems:
        stems = [s.removeprefix("configs/").removesuffix(".json")
                 for s in args.stems]
    else:
        raise SystemExit(__doc__)

    summary = []
    for stem in stems:
        if not checkpoint_files(stem):
            continue
        try:
            summary.append(recompute_stem(stem, args.dry_run,
                                          args.only_degenerate, args.final_only))
        except Exception as err:  # noqa: BLE001
            print(f"[{stem}] FAILED: {err!r}\n")
            summary.append({"stem": stem, "status": f"error: {err!r}"})

    print("=" * 70)
    if not summary:
        # Finding nothing is a failure, not a success: the first re-scoring job
        # of the second campaign looked in the wrong place and exited cleanly.
        print("  no results found for these configurations under output/")
        raise SystemExit(1)
    for row in summary:
        print(f"  {row['stem']:34s} {row['status']}")
    if any(str(r["status"]).startswith("error") for r in summary):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
