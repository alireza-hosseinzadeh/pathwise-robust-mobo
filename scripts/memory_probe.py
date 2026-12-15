#!/usr/bin/env python3
"""Measure how memory grows across iterations, and project it to the end.

What the v2.2.1 evidence actually shows
---------------------------------------
Reading the iteration counter out of the 1,461 ``rep_ehvi`` run-state files
left behind by OOM-killed tasks gives two distinct patterns:

  early deaths, N_W_MODEL = 32   bc 1-13 (median 4), toy 8-20 (median 11),
                                 gmm2 7-24, car_side_impact 1-4, penicillin
                                 7-38, vehicle_safety 14-27, bc_q4 1-4
  late deaths                    bnh_soft 44-49, srn_soft 46-49,
                                 disc_brake_nw96 30-49, bc_nw8 27-48,
                                 bc_nw16 17-49

The same problem at N_W_MODEL = 8 or 16 survives roughly ten times longer
than at 32, so whatever accumulates does so at a rate that rises steeply with
the perturbation-set size.  A one-shot probe at final size (``stress_probe``)
cannot see accumulation, and a short smoke run at reduced Monte Carlo
resolution cannot see the real rate.

This probe therefore runs the *real* loop -- real ``N_W_MODEL``, real
``MC_SAMPLES_ACQ``, the real acquisition -- for a handful of iterations on
one seed, using the per-iteration peak-RSS trajectory that ``run_one_method``
now records, and fits a line through it.  The projection to ``ITERATIONS`` is
compared with the memory tier the family runs at.  If the projection exceeds
the tier, the gate closes and says by how much.

Only the methods that were actually killed are probed by default
(``rep_ehvi`` and its variants); ``--methods`` widens that.  Each
configuration is checkpointed on completion, so an interrupted probe resumes.

    python scripts/memory_probe.py                       # early-death families
    python scripts/memory_probe.py canonical_bc --iterations 6
    python scripts/memory_probe.py --all-configs
"""
from __future__ import annotations

import argparse
import glob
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
from prmobo.benchmark.loop import peak_rss_gb, run_one_method  # noqa: E402
from prmobo.problems import build_context  # noqa: E402
from prmobo.utils.memory_tiers import budget_gb, cores_for  # noqa: E402
from prmobo.utils.sampling import sobol_dirichlet_stick_breaking  # noqa: E402

GATE_DIR = ROOT / "output" / "_gate"
STATE = GATE_DIR / "memory_probe.json"

# Where rep_ehvi died before iteration 25 in v2.2.1, plus the two late-death
# shapes so the projection is exercised on both regimes.
DEFAULT_SET = [
    "canonical_bc", "canonical_toy", "canonical_gmm2",
    "canonical_car_side_impact", "canonical_penicillin",
    "canonical_vehicle_safety", "canonical_bc_q4", "canonical_constr",
    "canonical_bnh_soft", "canonical_disc_brake_nw96",
]
DEFAULT_METHODS = ("rep_ehvi", "rep_ehvi_fixed", "rep_ehvi_si", "dir_rep_ei",
                   "path_ehvi", "path_cvar_hvi")


def fit_growth(rss: List[float]) -> Dict[str, float]:
    """Least-squares slope of peak RSS per iteration (GiB / iteration)."""
    n = len(rss)
    if n < 2:
        return {"slope": 0.0, "intercept": rss[0] if rss else 0.0}
    xs = list(range(n))
    mx = sum(xs) / n
    my = sum(rss) / n
    var = sum((x - mx) ** 2 for x in xs) or 1.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, rss)) / var
    return {"slope": slope, "intercept": my - slope * mx}


def probe_config(stem: str, iterations: int, methods: List[str],
                 budget_override: float | None) -> Dict[str, object]:
    cfg = load_config(ROOT / "configs" / f"{stem}.json")
    full_iterations = int(cfg.ITERATIONS)
    wanted = [m for m in cfg.METHODS if m in methods]
    if not wanted:
        return {"config": stem, "status": "skipped",
                "reason": f"none of {list(methods)} in this config"}

    cfg = cfg.with_overrides({
        "CONFIG_NAME": f"memprobe_{stem}",
        "ITERATIONS": int(iterations),
        "RESUME_COMPLETED": False,
        "ITER_CHECKPOINT": False,
        "VERBOSE_ITERATIONS": False,
    })
    ctx = build_context(cfg)
    budget = budget_override if budget_override else budget_gb(stem)
    eval_directions = sobol_dirichlet_stick_breaking(
        n=cfg.N_REPRESENTATIVES, m=ctx.M, simplex_eps=cfg.SIMPLEX_EPS,
        seed=12_345, dtype=cfg.DTYPE, device=ctx.device,
    )
    print(f"[{stem}] {len(wanted)} method(s) x {iterations} real iterations; "
          f"N_W_MODEL={cfg.N_W_MODEL}, MC_SAMPLES_ACQ={cfg.MC_SAMPLES_ACQ}; "
          f"budget {budget:.0f} GiB ({cores_for(stem)} cores)", flush=True)

    rows = []
    for method in wanted:
        t0 = time.time()
        row: Dict[str, object] = {"method": method, "budget_gb": budget,
                                  "iterations_probed": int(iterations),
                                  "iterations_full": full_iterations}
        try:
            rec = run_one_method(method=method, init_seed=0, ctx=ctx, cfg=cfg,
                                 eval_directions=eval_directions, run_seed=0)
            rss = [float(v) for v in rec.get("peak_rss_trajectory", [])]
            fit = fit_growth(rss)
            projected = (rss[-1] + fit["slope"] * (full_iterations - iterations)
                         if rss else float("nan"))
            row.update(
                status="ok", seconds=round(time.time() - t0, 1),
                rss_trajectory_gb=[round(v, 3) for v in rss],
                slope_gb_per_iter=round(fit["slope"], 4),
                projected_peak_gb=round(projected, 2),
                final_ehvr=float(rec.get("final_ehvr", float("nan"))),
            )
            if projected > budget:
                row["status"] = "PROJECTED OVER BUDGET"
                row["error"] = (
                    f"peak RSS grows {fit['slope']:.3f} GiB per iteration; "
                    f"projected {projected:.1f} GiB at iteration "
                    f"{full_iterations} against a {budget:.0f} GiB budget.")
        except Exception as err:  # noqa: BLE001
            row.update(status="FAILED", seconds=round(time.time() - t0, 1),
                       peak_rss_gb=round(peak_rss_gb(), 3),
                       error_type=type(err).__name__, error=str(err)[:400],
                       traceback=traceback.format_exc()[-3000:])
        mark = "  ok" if row["status"] == "ok" else "  !!"
        detail = (f"rss {row['rss_trajectory_gb'][0]:.2f} -> "
                  f"{row['rss_trajectory_gb'][-1]:.2f} GiB, slope "
                  f"{row['slope_gb_per_iter']:+.3f}/iter, projected "
                  f"{row['projected_peak_gb']:.1f} GiB at iter "
                  f"{full_iterations} ({row['seconds']:.0f}s)"
                  if "rss_trajectory_gb" in row else row.get("error", ""))
        print(f"{mark} {method:<18}{detail}", flush=True)
        rows.append(row)

    bad = [r for r in rows if r["status"] != "ok"]
    return {"config": stem, "status": "ok" if not bad else "FAILED",
            "methods": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--all-configs", action="store_true")
    ap.add_argument("--iterations", type=int, default=5)
    ap.add_argument("--methods", nargs="*", default=list(DEFAULT_METHODS))
    ap.add_argument("--memory-budget", type=float, default=None)
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()

    if args.all_configs:
        stems = sorted(Path(p).stem for p in
                       glob.glob(str(ROOT / "configs" / "canonical_*.json")))
    else:
        stems = args.stems or DEFAULT_SET
    stems = [s.removeprefix("configs/").removesuffix(".json") for s in stems]
    stems = [s for s in stems if (ROOT / "configs" / f"{s}.json").exists()]

    GATE_DIR.mkdir(parents=True, exist_ok=True)
    done: Dict[str, Dict[str, object]] = {}
    if STATE.exists() and not args.redo:
        try:
            done = json.loads(STATE.read_text()).get("configs", {})
            if done:
                print(f"resuming: {len(done)} configs already probed "
                      "(--redo to start over)\n")
        except Exception:  # noqa: BLE001
            done = {}

    for stem in stems:
        if stem in done:
            continue
        try:
            done[stem] = probe_config(stem, args.iterations, args.methods,
                                      args.memory_budget)
        except Exception as err:  # noqa: BLE001
            done[stem] = {"config": stem, "status": "FAILED",
                          "error": f"{type(err).__name__}: {err}",
                          "traceback": traceback.format_exc()[-3000:]}
            print(f"[{stem}] SETUP FAILED: {err!r}", flush=True)
        STATE.write_text(json.dumps(
            {"iterations": args.iterations, "configs": done}, indent=2))
        print()

    bad = {k: v for k, v in done.items()
           if v.get("status") not in {"ok", "skipped"}}
    print("=" * 72)
    print(f"{len(done)} configs probed, {len(bad)} over budget or failed")
    for stem, row in bad.items():
        for m in row.get("methods", []):
            if m["status"] != "ok":
                print(f"  {stem}/{m['method']}: {m['status']} -- "
                      f"{str(m.get('error', ''))[:160]}")
        if "error" in row and "methods" not in row:
            print(f"  {stem}: {row['error'][:160]}")
    print(f"full record: {STATE}")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
