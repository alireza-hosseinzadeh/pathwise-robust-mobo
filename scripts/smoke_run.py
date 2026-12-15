#!/usr/bin/env python3
"""Short end-to-end runs that exercise the whole pipeline cheaply.

The stress probe checks that the *biggest* allocation of a run survives.  This
checks that a run is wired together correctly end to end: initial design ->
surrogate -> acquisition -> evaluation -> EHVR -> summary files -> statistics.
Two seeds and three iterations per configuration, at reduced Monte Carlo
resolution, so the whole tier finishes in minutes.

What it asserts, per configuration:

* every configured method produces a completed run;
* the EHVR trajectory is finite and not identically zero -- the check that
  would have caught the reference-point failure on day one;
* iteration-0 EHVR is identical across methods, which is the shared
  initial-design guarantee the paired statistics depend on;
* the summary, aggregate and metric-health files are all written.

Results are checkpointed per configuration, so an interrupted tier resumes.
Smoke output goes to ``output/smoke_<stem>`` and never touches the real
archives.

    python scripts/smoke_run.py                  # the default representative set
    python scripts/smoke_run.py canonical_bnh
    python scripts/smoke_run.py --seeds 1 --iterations 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from prmobo.config import load_config  # noqa: E402
from prmobo.benchmark.loop import peak_rss_gb, run_benchmark  # noqa: E402

GATE_DIR = ROOT / "output" / "_gate"
STATE = GATE_DIR / "smoke_run.json"

# One configuration from each shape that failed, plus healthy controls.
DEFAULT_SET = [
    "canonical_bnh",                 # reference point was [0, 0]
    "canonical_welded_beam",         # reference point unattainable under noise
    "canonical_dh1",                 # ditto, different family
    "canonical_gmm2_mul",            # multiplicative perturbation
    "canonical_welded_beam_soft_q4",  # Sobol cap + soft constraints + batch
    "canonical_bc",                  # OOM-killed after three methods
    "canonical_toy",                 # largest method list
    "canonical_zdt1",                # healthy control
    "canonical_disc_brake_nw64",     # large perturbation set
]

# Monte Carlo resolution is reduced for speed. Sizes that drive the *shapes*
# (N_W_MODEL, BATCH_SIZE, the method list) are deliberately left alone -- the
# stress probe is what tests those, and lowering them here would hide exactly
# what needs testing.
SMOKE_OVERRIDES = {
    "MC_SAMPLES_ACQ": 8,
    "EVAL_NOISE_SAMPLES": 64,
    "EHVR_PATH_SAMPLES": 256,
    "OPT_RAW_SAMPLES": 32,
    "OPT_NUM_RESTARTS": 2,
    "OPT_MAXITER": 20,
    "ACQ_GRID_N": 129,
    "ACQ_GRID_TOPK": 3,
    "GP_FIT_MAXITER": 25,
}


def smoke_one(stem: str, seeds: int, iterations: int) -> Dict[str, object]:
    cfg = load_config(ROOT / "configs" / f"{stem}.json")

    overrides = dict(SMOKE_OVERRIDES)
    overrides["CONFIG_NAME"] = f"smoke_{stem}"
    overrides["ITERATIONS"] = int(iterations)
    if cfg.N_INIT_SEEDS is not None:
        overrides["N_INIT_SEEDS"] = int(seeds)
        overrides["N_RUN_SEEDS"] = 1
    else:
        overrides["N_SEEDS"] = int(seeds)
    cfg = cfg.with_overrides(overrides)

    t0 = time.time()
    results = run_benchmark(cfg)

    finals = [float(r["final_ehvr"]) for r in results]
    inits = [float(r["initial_ehvr"]) for r in results]
    methods_run = sorted({str(r["method"]) for r in results})
    missing = [m for m in cfg.METHODS if m not in methods_run]

    # Iteration-0 EHVR must agree across methods within a seed: every method
    # starts from the same initial design, so any disagreement means the
    # evaluation layer has picked up a per-method dependence it should not
    # have, and the paired statistics downstream would be invalid.
    by_seed: Dict[int, List[float]] = {}
    for r in results:
        by_seed.setdefault(int(r.get("init_seed", r["seed"])), []).append(
            float(r["initial_ehvr"]))
    shared_init = all(
        max(v) - min(v) <= 1e-9 * max(1.0, abs(max(v)))
        for v in by_seed.values() if len(v) > 1)

    out = ROOT / "output" / f"smoke_{stem}"
    problems: List[str] = []
    if missing:
        problems.append(f"methods that produced no run: {missing}")
    if not finals:
        problems.append("no completed runs at all")
    if finals and all(abs(v) == 0.0 for v in finals):
        problems.append(
            "EHVR is identically zero for every method -- the reference point "
            "cannot be dominated, so the comparison is dead on arrival")
    if any(not torch.isfinite(torch.tensor(v)) for v in finals + inits):
        problems.append("non-finite EHVR in the trajectory")
    if not shared_init:
        problems.append(
            "iteration-0 EHVR differs across methods within a seed; the "
            "shared initial-design guarantee is broken")
    for name in ("final_summary.csv", "aggregate_summary.csv",
                 "trajectories.csv", "metric_health.json"):
        if not (out / name).exists():
            problems.append(f"missing output file: {name}")

    return {
        "config": stem,
        "status": "ok" if not problems else "FAILED",
        "problems": problems,
        "seconds": round(time.time() - t0, 1),
        "peak_rss_gb": round(peak_rss_gb(), 3),
        "n_runs": len(results),
        "methods_run": methods_run,
        "n_nonzero_final_ehvr": sum(1 for v in finals if abs(v) > 0.0),
        "reference_point": list(
            getattr(cfg, "RESOLVED_REFERENCE_POINT", []) or []),
        "reference_point_source": str(
            getattr(cfg, "RESOLVED_REFERENCE_POINT_SOURCE", "unset")),
        "shared_iteration_zero": shared_init,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()

    stems = args.stems or DEFAULT_SET
    stems = [s.removeprefix("configs/").removesuffix(".json") for s in stems]
    stems = [s for s in stems if (ROOT / "configs" / f"{s}.json").exists()]

    GATE_DIR.mkdir(parents=True, exist_ok=True)
    done: Dict[str, Dict[str, object]] = {}
    if STATE.exists() and not args.redo:
        try:
            done = json.loads(STATE.read_text()).get("configs", {})
            if done:
                print(f"resuming: {len(done)} configs already smoked "
                      f"(--redo to start over)\n")
        except Exception:
            done = {}

    for stem in stems:
        if stem in done:
            continue
        print("=" * 72)
        print(f"smoke: {stem}  ({args.seeds} seeds x {args.iterations} "
              "iterations)")
        print("=" * 72, flush=True)
        try:
            done[stem] = smoke_one(stem, args.seeds, args.iterations)
        except Exception as err:  # noqa: BLE001
            done[stem] = {
                "config": stem, "status": "FAILED",
                "problems": [f"{type(err).__name__}: {err}"],
                "traceback": traceback.format_exc()[-3000:],
            }
            print(f"\n[{stem}] FAILED: {err!r}", flush=True)
        STATE.write_text(json.dumps(
            {"seeds": args.seeds, "iterations": args.iterations,
             "overrides": SMOKE_OVERRIDES, "configs": done}, indent=2))

    print("\n" + "=" * 72)
    bad = [r for r in done.values() if r["status"] != "ok"]
    for stem, row in done.items():
        mark = "ok  " if row["status"] == "ok" else "FAIL"
        print(f"{mark}  {stem:<34}{row.get('seconds', 0):>7.0f}s  "
              f"{row.get('peak_rss_gb', 0):>6.2f} GiB  "
              f"{row.get('n_nonzero_final_ehvr', 0)}/{row.get('n_runs', 0)} "
              "runs with a non-zero EHVR")
        for p in row.get("problems", []):
            print(f"        - {p}")
    print(f"\n{len(done) - len(bad)} passed, {len(bad)} failed")
    print(f"full record: {STATE}")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
