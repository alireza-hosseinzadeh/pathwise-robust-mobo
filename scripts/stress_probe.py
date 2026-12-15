#!/usr/bin/env python3
"""Probe every acquisition at its *final-iteration* size, cheaply.

A short smoke run does not test the sizes at which the v2.2.1 campaign
failed.  The Sobol dimension cap was crossed at iteration 26; the late
out-of-memory deaths (``bnh_soft``, ``srn_soft``, ``disc_brake_nw96``)
happened in the last few iterations, when the surrogate's
``InputPerturbation`` transform had expanded the observed set to its largest.

So this script skips the trajectory and jumps to the end state.  It fabricates
a design set of exactly the size a run finishes with
(``N_INITIAL_POINTS + ITERATIONS * BATCH_SIZE``), fits the surrogate on it,
builds each acquisition, and performs one forward pass and one acquisition
optimisation.  That reproduces the largest posterior, the largest sampler
dimension and the largest single allocation of the whole run in seconds.

It does **not** catch memory that accumulates across iterations.  The early
deaths in v2.2.1 (``bc``, ``toy``, ``gmm2``, ``car_side_impact`` at
iterations 1-13) are that kind; ``scripts/memory_probe.py`` covers them.

Every probe records peak RSS against the memory tier the family will run at,
the sampler variant selected, and the full traceback of anything that fails.
Results are checkpointed per configuration so an interrupted probe resumes.

    python scripts/stress_probe.py                    # every canonical config
    python scripts/stress_probe.py canonical_welded_beam_soft_q4
    python scripts/stress_probe.py --risky            # only the risky families
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from prmobo.config import load_config  # noqa: E402
from prmobo.acquisitions.feasibility import (  # noqa: E402
    compute_slack_scale,
    is_soft_constrained,
)
from prmobo.acquisitions.registry import resolve_method  # noqa: E402
from prmobo.benchmark.loop import (  # noqa: E402
    _validate_method_capabilities,
    optimize_acquisition_q1,
    peak_rss_gb,
)
from prmobo.models import build_and_fit_model  # noqa: E402
from prmobo.problems import build_context  # noqa: E402
from prmobo.utils.memory_tiers import budget_gb, cores_for  # noqa: E402

from botorch.utils.sampling import draw_sobol_samples  # noqa: E402

GATE_DIR = ROOT / "output" / "_gate"
STATE = GATE_DIR / "stress_probe.json"
METHOD_TIMEOUT = 1800.0   # seconds per (config, method); 0 disables


class MethodTimeout(Exception):
    """One acquisition did not build, fit and optimise within the limit."""


def _on_alarm(signum, frame):  # noqa: ARG001
    raise MethodTimeout(f"no result within {METHOD_TIMEOUT:.0f} s")

# Families where size-dependent failures actually occurred, plus healthy
# controls of each shape so a pass means something.
RISKY_MARKERS = ("_q2", "_q4", "_q8", "nw64", "nw96", "nw128", "_soft",
                 "welded_beam", "bnh", "srn", "osy", "dh1", "dh2", "dh3",
                 "dh4", "gmm2_mul", "canonical_toy", "canonical_gmm2",
                 "canonical_bc", "car_side_impact", "penicillin",
                 "vehicle_safety")


def final_design_size(cfg) -> int:
    return int(cfg.N_INITIAL_POINTS) + int(cfg.ITERATIONS) * int(cfg.BATCH_SIZE)


def probe_one(stem: str, method: str, cfg, ctx, X, Y_masked, Y_raw, slack,
              budget: float) -> Dict[str, object]:
    spec, mcfg = resolve_method(method, cfg)
    _validate_method_capabilities(spec, ctx, mcfg)   # raises like the loop
    row: Dict[str, object] = {
        "config": stem, "method": method, "n_baseline": int(X.shape[0]),
        "n_w_model": int(mcfg.N_W_MODEL),
        "posterior_points": int(X.shape[0]) * int(mcfg.N_W_MODEL),
        "budget_gb": budget,
    }
    if spec.is_model_free or spec.is_ask_tell:
        row.update(status="skipped", reason=f"model_kind={spec.model_kind}")
        return row

    # Mirror run_one_method exactly: the feasibility-weighted protocol hands
    # the surrogate [Y_raw, slack]; everything else sees the masked Y.
    soft = is_soft_constrained(ctx, mcfg)
    if soft:
        ctx.slack_scale = compute_slack_scale(slack)
        train_y = torch.cat([Y_raw, slack], dim=-1)
    else:
        train_y = Y_masked
    row["outputs"] = int(train_y.shape[-1])
    row["sobol_dim"] = row["posterior_points"] * row["outputs"]

    t0 = time.time()
    if METHOD_TIMEOUT > 0:
        signal.signal(signal.SIGALRM, _on_alarm)
        signal.setitimer(signal.ITIMER_REAL, METHOD_TIMEOUT)
    try:
        model = build_and_fit_model(
            train_x=X, train_y=train_y, ctx=ctx, cfg=mcfg,
            model_kind=spec.model_kind, seed=0, iteration=int(cfg.ITERATIONS),
        )
        acq = spec.factory(model=model, X_baseline=X, ctx=ctx, cfg=mcfg,
                           seed=0)
        cand, value = optimize_acquisition_q1(acq=acq, ctx=ctx, cfg=mcfg,
                                              seed=0)
        sampler = getattr(acq, "candidate_sampler",
                          getattr(acq, "sampler", None))
        row.update(
            status="ok", seconds=round(time.time() - t0, 1),
            peak_rss_gb=round(peak_rss_gb(), 3),
            sampler=getattr(sampler, "kind", None),
            acq_value=(None if value is None else float(value)),
            candidate_finite=bool(torch.isfinite(cand).all()),
        )
        del acq, model
    except MethodTimeout as err:
        # A hang, not a crash: the method would exhaust a real run's wall
        # time (v2.8.0: exact MVaR-NEHVI at M=4 ran 11 h without returning).
        row.update(
            status="TOO SLOW", seconds=round(time.time() - t0, 1),
            peak_rss_gb=round(peak_rss_gb(), 3), error=str(err),
        )
    except Exception as err:  # noqa: BLE001
        row.update(
            status="FAILED", seconds=round(time.time() - t0, 1),
            peak_rss_gb=round(peak_rss_gb(), 3),
            error_type=type(err).__name__, error=str(err)[:400],
            traceback=traceback.format_exc()[-3000:],
        )
    finally:
        if METHOD_TIMEOUT > 0:
            signal.setitimer(signal.ITIMER_REAL, 0)
        gc.collect()

    if row.get("status") == "ok" and row["peak_rss_gb"] > budget:
        row["status"] = "OVER BUDGET"
        row["error"] = (
            f"peak RSS {row['peak_rss_gb']:.2f} GiB exceeds the {budget:.0f} "
            f"GiB budget of the {cores_for(stem)}-core tier; this method "
            "would be OOM-killed at the end of a real run."
        )
    return row


def probe_config(stem: str, budget_override: float | None
                 ) -> List[Dict[str, object]]:
    cfg = load_config(ROOT / "configs" / f"{stem}.json")
    ctx = build_context(cfg)
    budget = budget_override if budget_override else budget_gb(stem)
    n = final_design_size(cfg)

    # A synthetic but valid design set of exactly the final size. Values do
    # not matter here; shapes do, and shapes are what the allocator and the
    # Sobol engine react to.
    X = draw_sobol_samples(bounds=ctx.standard_bounds, n=n, q=1,
                           seed=4242).squeeze(-2).to(**ctx.tkwargs)
    Y_raw, slack = ctx.eval_problem_raw(X)
    Y_masked = ctx.eval_problem(X)

    print(f"[{stem}] final design size {n} x N_W_MODEL {cfg.N_W_MODEL} = "
          f"{n * cfg.N_W_MODEL} posterior points; budget {budget:.0f} GiB "
          f"({cores_for(stem)} cores)", flush=True)

    rows = []
    for method in cfg.METHODS:
        row = probe_one(stem, method, cfg, ctx, X, Y_masked, Y_raw, slack,
                        budget)
        mark = {"ok": "  ok", "skipped": "  --"}.get(row["status"], "  !!")
        detail = (f"{row['peak_rss_gb']:.2f} GiB, {row['seconds']:.0f}s, "
                  f"sampler={row.get('sampler')}, q*o={row.get('sobol_dim')}"
                  if row["status"] == "ok"
                  else row.get("reason") or row.get("error", ""))
        print(f"{mark} {method:<22}{detail}", flush=True)
        rows.append(row)
    return rows


def main() -> None:
    global STATE, METHOD_TIMEOUT
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--risky", action="store_true")
    ap.add_argument("--memory-budget", type=float, default=None,
                    help="override the per-family budget (GiB)")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--method-timeout", type=float, default=METHOD_TIMEOUT,
                    help="seconds allowed per (config, method) before it is "
                         "recorded as TOO SLOW (default 1800; 0 disables)")
    ap.add_argument("--state", default=None,
                    help="state/report file (default output/_gate/stress_probe.json); "
                         "array tasks use one file each")
    args = ap.parse_args()
    METHOD_TIMEOUT = float(args.method_timeout)
    if args.state:
        STATE = Path(args.state)

    stems = args.stems or sorted(
        Path(p).stem for p in glob.glob(str(ROOT / "configs" / "canonical_*.json")))
    stems = [s.removeprefix("configs/").removesuffix(".json") for s in stems]
    if args.risky and not args.stems:
        stems = [s for s in stems if any(m in s for m in RISKY_MARKERS)]

    GATE_DIR.mkdir(parents=True, exist_ok=True)
    done: Dict[str, List[Dict[str, object]]] = {}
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
            done[stem] = probe_config(stem, args.memory_budget)
        except Exception as err:  # noqa: BLE001
            done[stem] = [{"config": stem, "method": "<setup>",
                           "status": "FAILED", "error_type": type(err).__name__,
                           "error": str(err)[:400],
                           "traceback": traceback.format_exc()[-3000:]}]
            print(f"[{stem}] SETUP FAILED: {err!r}", flush=True)
        # Checkpoint after every config: a probe that is itself killed must
        # not lose the evidence it already gathered.
        STATE.write_text(json.dumps({"configs": done}, indent=2))
        print()

    rows = [r for rs in done.values() for r in rs]
    bad = [r for r in rows if r["status"] not in {"ok", "skipped"}]
    peak = max((r.get("peak_rss_gb", 0.0) for r in rows), default=0.0)
    print("=" * 72)
    print(f"probed {len(rows)} (config, method) pairs across {len(done)} "
          f"configs; peak RSS observed {peak:.2f} GiB; failures: {len(bad)}")
    for r in bad:
        print(f"  {r['config']}/{r['method']}: {r['status']} -- "
              f"{str(r.get('error', ''))[:160]}")
    print(f"full record with tracebacks: {STATE}")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
