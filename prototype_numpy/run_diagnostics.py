#!/usr/bin/env python3
"""PSHI prototype: diagnostics and a small comparison, laptop scale.

Stages (each writes JSON under --out; plots if matplotlib is present):

  identity   hypervolume == c_M * E_w[max scalarised value]  (numerical check)
  oracle     at three states along a PSHI trajectory: every acquisition scored
             against the TRUE one-step gain of a Sobol candidate set on both
             measures (mean, CVaR): rank correlation, top-5 precision, the
             true gain of each method's pick vs the oracle's best
  optimiser  grid-vs-L-BFGS value gap per acquisition (is it easy to optimise?)
  compare    short BO runs, several seeds, all methods, on the realised-front
             measures; final values, paired differences, wall-clock

    python run_diagnostics.py                       # toy, defaults (~10-15 min)
    python run_diagnostics.py --problem gmm2 --seeds 3 --iterations 15
    python run_diagnostics.py --stages compare --seeds 5 --iterations 25
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

# Cap BLAS threads BEFORE numpy loads. On a shared login node an uncapped
# numpy grabs every core, runs 10-50x slower under contention, and gets the
# process killed by the CPU-time limit. Slurm tasks set these explicitly.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, os.environ.get("SLURM_CPUS_PER_TASK", os.environ.get("SLURM_NTASKS", "2")))
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pshi.acquisitions import AcqState, make_acquisition  # noqa: E402
from pshi.bo import optimize_acq, run_bo, sobol  # noqa: E402
from pshi.gp import MultiGP  # noqa: E402
from pshi.measures import check_identity, true_one_step_gains  # noqa: E402
from pshi.problems import initial_design, make_problem  # noqa: E402

METHODS = ["pshi_e", "pshi_cvar", "pshi_mvar", "pshi_jcvar", "pshi_jvar", "pshi_q", "pshi_cvar_q", "pshi_ucb", "mars_lite", "random"]
CHUNK = {"pshi_e": 128, "pshi_cvar": 128, "pshi_mvar": 128, "pshi_jcvar": 128, "pshi_jvar": 128, "pshi_q": 16, "pshi_cvar_q": 16, "pshi_ucb": 64, "mars_lite": 8, "random": 1024}


def spearman(a, b) -> float:
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 3 or np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return float("nan")
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def stage_identity(out: Path) -> Dict:
    rng = np.random.default_rng(0)
    res = {}
    for M in (2, 3):
        Y = rng.random((7, M))
        res[f"M{M}"] = check_identity(Y, np.zeros(M), L=20_000)
    (out / "identity.json").write_text(json.dumps(res, indent=1))
    print("identity check:", {k: round(v["rel_err"], 4) for k, v in res.items()})
    return res


def stage_oracle(problem, args, out: Path) -> Dict:
    """Score every acquisition against the truth on states of a PSHI trajectory."""
    rng = np.random.default_rng(42)
    X = initial_design(problem, 0); Y = problem.f(X)
    C = sobol(args.candidates, problem.dim, 777)
    rows = []
    states = sorted(set([0, args.iterations // 2, args.iterations - 1]))
    for t in range(args.iterations):
        model = MultiGP.fit(X, Y, seed=t)
        state = AcqState.build(problem, model, X, S=args.S, L=args.L, alpha=args.alpha, rng=rng)
        acqs = {m: make_acquisition(m, state, seed=t, cfg=None) for m in METHODS if m != "random"}
        if t in states:
            t0 = time.time()
            gains = true_one_step_gains(problem, X, C, J=args.J, seed=500 + t, alpha=args.alpha)
            row = {"iteration": t, "n_obs": int(X.shape[0]),
                   "oracle_best_mean": float(gains["mean"].max()),
                   "oracle_best_cvar": float(gains["cvar"].max())}
            for m, acq in acqs.items():
                v = np.concatenate([acq(C[i:i + CHUNK[m]]) for i in range(0, len(C), CHUNK[m])])
                top5 = np.argsort(-v)[:5]
                res = optimize_acq(acq, problem.dim, seed=t, method="grid", chunk=CHUNK[m])
                gpick = true_one_step_gains(problem, X, res["x"][None, :], J=args.J,
                                            seed=500 + t, alpha=args.alpha)
                for tgt in ("mean", "cvar"):
                    best = gains[tgt].max()
                    row[f"{m}_fidelity_{tgt}"] = spearman(v, gains[tgt])
                    row[f"{m}_top5_precision_{tgt}"] = (float(gains[tgt][top5].mean() / best)
                                                        if best > 0 else float("nan"))
                    row[f"{m}_pick_gain_{tgt}"] = float(gpick[tgt][0])
                    row[f"{m}_pick_frac_of_oracle_{tgt}"] = (float(gpick[tgt][0] / best)
                                                             if best > 0 else float("nan"))
            row["seconds"] = time.time() - t0
            rows.append(row)
            print(f"  oracle @ n={X.shape[0]}: " + " | ".join(
                f"{m}: fid {row[f'{m}_fidelity_mean']:.2f}/{row[f'{m}_fidelity_cvar']:.2f}"
                f" top5 {row[f'{m}_top5_precision_mean']:.2f}/{row[f'{m}_top5_precision_cvar']:.2f}"
                f" pick {row[f'{m}_pick_frac_of_oracle_mean']:.2f}/{row[f'{m}_pick_frac_of_oracle_cvar']:.2f}"
                for m in acqs) + f"  ({row['seconds']:.0f}s)", flush=True)
        # advance with PSHI-E
        res = optimize_acq(acqs["pshi_e"], problem.dim, seed=t, method="grid", chunk=CHUNK["pshi_e"])
        X = np.vstack([X, res["x"][None, :]]); Y = np.vstack([Y, problem.f(res["x"][None, :])])
    (out / "oracle.json").write_text(json.dumps(rows, indent=1, default=float))
    return {"rows": rows}


def stage_optimiser(problem, args, out: Path) -> Dict:
    """Is the acquisition easy to optimise? grid-with-refinement vs multi-start L-BFGS."""
    rng = np.random.default_rng(7)
    X = initial_design(problem, 1); Y = problem.f(X)
    rows = []
    for t in range(args.iterations):
        model = MultiGP.fit(X, Y, seed=100 + t)
        state = AcqState.build(problem, model, X, S=args.S, L=args.L, alpha=args.alpha, rng=rng)
        row = {"iteration": t, "n_obs": int(X.shape[0])}
        for m in METHODS:
            if m == "random":
                continue
            acq = make_acquisition(m, state, seed=t)
            t0 = time.time()
            g = optimize_acq(acq, problem.dim, seed=t, method="grid", chunk=CHUNK[m]); tg = time.time() - t0
            t0 = time.time()
            l = optimize_acq(acq, problem.dim, seed=t, method="lbfgs", chunk=CHUNK[m]); tl = time.time() - t0
            scale = max(abs(g["value"]), 1e-12)
            row[f"{m}_gap_rel"] = (g["value"] - l["value"]) / scale
            row[f"{m}_grid_s"] = tg; row[f"{m}_lbfgs_s"] = tl
        rows.append(row)
        # advance with pshi_e
        res = optimize_acq(make_acquisition("pshi_e", state, seed=t), problem.dim, seed=t, method="grid")
        X = np.vstack([X, res["x"][None, :]]); Y = np.vstack([Y, problem.f(res["x"][None, :])])
    (out / "optimiser.json").write_text(json.dumps(rows, indent=1, default=float))
    summary = {m: {"median_gap_rel": float(np.nanmedian([r[f"{m}_gap_rel"] for r in rows])),
                   "frac_gap_gt_5pct": float(np.mean([r[f"{m}_gap_rel"] > 0.05 for r in rows]))}
               for m in METHODS if m != "random"}
    print("optimiser: L-BFGS (8 starts) vs exhaustive grid, relative shortfall:")
    for m, s in summary.items():
        print(f"  {m:<10} median gap {s['median_gap_rel']:+.3f}   >5% on {s['frac_gap_gt_5pct']:.0%} of states")
    return summary


def stage_compare(problem, args, out: Path) -> Dict:
    recs: Dict[str, List[Dict]] = {m: [] for m in args.methods}
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        for m in args.methods:
            f = out / "runs" / f"{m}{args.tag}_seed{seed}.json"
            if f.exists():
                r = json.loads(f.read_text())
                if len(r["iterations"]) - 1 >= args.iterations:
                    print(f"-- {m} seed {seed}: found, skipped"); recs[m].append(r); continue
            print(f"-- {m} seed {seed}")
            recs[m].append(run_bo(problem, m, seed, args.iterations, S=args.S, L=args.L,
                                  alpha=args.alpha, optimizer=args.optimizer, J_eval=args.J,
                                  acq_cfg={"K": args.K}, tag=args.tag,
                                  out_dir=out / "runs", verbose=args.verbose))
    # summarise over every saved seed, not just this call's
    for m in args.methods:
        seen = {r["seed"] for r in recs[m]}
        for f in sorted((out / "runs").glob(f"{m}{args.tag}_seed*.json")):
            r = json.loads(f.read_text())
            if r["seed"] not in seen and len(r["iterations"]) - 1 >= args.iterations:
                recs[m].append(r)
    n_seeds = min(len(v) for v in recs.values())
    args.seeds = n_seeds
    summary = {}
    for m in args.methods:
        fin_mean = np.array([r["iterations"][-1]["mean"] for r in recs[m]])
        fin_cvar = np.array([r["iterations"][-1]["cvar"] for r in recs[m]])
        secs = np.array([sum(it.get("seconds", 0.0) for it in r["iterations"]) for r in recs[m]])
        summary[m] = {"final_mean": fin_mean.tolist(), "final_cvar": fin_cvar.tolist(),
                      "final_mean_avg": float(fin_mean.mean()), "final_cvar_avg": float(fin_cvar.mean()),
                      "seconds_per_run": float(secs.mean())}
    if "mars_lite" in summary:
        for m in args.methods:
            if m == "mars_lite":
                continue
            d_mean = np.array(summary[m]["final_mean"]) - np.array(summary["mars_lite"]["final_mean"])
            d_cvar = np.array(summary[m]["final_cvar"]) - np.array(summary["mars_lite"]["final_cvar"])
            summary[m]["vs_mars_mean_wins"] = int((d_mean > 0).sum())
            summary[m]["vs_mars_cvar_wins"] = int((d_cvar > 0).sum())
            summary[m]["vs_mars_mean_rel"] = float(d_mean.mean() / abs(np.mean(summary["mars_lite"]["final_mean"])))
            summary[m]["vs_mars_cvar_rel"] = float(d_cvar.mean() / abs(np.mean(summary["mars_lite"]["final_cvar"])))
    (out / "compare.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"\ncompare ({args.seeds} seeds x {args.iterations} iterations, realised-front HV at the end):")
    print(f"  {'method':<10}{'mean HV':>10}{'CVaR HV':>10}{'vs MARS mean':>14}{'vs MARS cvar':>14}{'s/run':>8}")
    for m, s in summary.items():
        vm = (f"{s['vs_mars_mean_rel']:+.1%} ({s['vs_mars_mean_wins']}/{args.seeds})"
              if "vs_mars_mean_rel" in s else "-")
        vc = (f"{s['vs_mars_cvar_rel']:+.1%} ({s['vs_mars_cvar_wins']}/{args.seeds})"
              if "vs_mars_cvar_rel" in s else "-")
        print(f"  {m:<10}{s['final_mean_avg']:>10.4g}{s['final_cvar_avg']:>10.4g}{vm:>14}{vc:>14}{s['seconds_per_run']:>8.0f}")
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for k, tgt in enumerate(("mean", "cvar")):
            for m in args.methods:
                T = np.array([[it[tgt] for it in r["iterations"]] for r in recs[m]])
                axes[k].plot(T.mean(0), label=m)
                axes[k].fill_between(range(T.shape[1]), T.mean(0) - T.std(0) / np.sqrt(len(T)),
                                     T.mean(0) + T.std(0) / np.sqrt(len(T)), alpha=0.2)
            axes[k].set_title(f"realised-front HV ({tgt})"); axes[k].set_xlabel("iteration")
        axes[0].legend(); fig.tight_layout(); fig.savefig(out / "compare.png", dpi=130)
        print(f"  plot: {out / 'compare.png'}")
    except Exception as err:  # noqa: BLE001
        print("  (no plot:", repr(err)[:80], ")")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--problem", default="toy")
    ap.add_argument("--stages", default="identity,oracle,optimiser,compare")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--first-seed", type=int, default=0,
                    help="run seeds first..first+seeds-1 (resumable; summary uses all saved seeds)")
    ap.add_argument("--iterations", type=int, default=15)
    ap.add_argument("--S", type=int, default=64, help="joint samples (paths x perturbations)")
    ap.add_argument("--L", type=int, default=64, help="hypervolume-scalarisation directions")
    ap.add_argument("--J", type=int, default=256, help="joint draws for the exact measures")
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--candidates", type=int, default=64)
    ap.add_argument("--optimizer", choices=["grid", "lbfgs"], default="grid")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="", help="suffix on run files, e.g. _S256 (lets one method run under several budgets)")
    ap.add_argument("--K", type=int, default=32, help="quadrature nodes for pshi_q / pshi_cvar_q / pshi_ucb")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    args.methods = [m for m in args.methods.split(",") if m]
    args.verbose = not args.quiet
    problem = make_problem(args.problem)
    out = Path(args.out or f"output_{args.problem}"); out.mkdir(parents=True, exist_ok=True)
    stages = args.stages.split(",")
    print(f"PSHI prototype | problem {problem.name} (d={problem.dim}, M={problem.M}, "
          f"noise std {problem.std_norm.round(3).tolist()}) | S={args.S} L={args.L} J={args.J} alpha={args.alpha}")
    t0 = time.time()
    if "identity" in stages:
        stage_identity(out)
    if "oracle" in stages:
        print("\n== oracle / fidelity ==")
        stage_oracle(problem, args, out)
    if "optimiser" in stages:
        print("\n== optimiser ==")
        stage_optimiser(problem, args, out)
    if "compare" in stages:
        print("\n== compare ==")
        stage_compare(problem, args, out)
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min; results in {out}/")


if __name__ == "__main__":
    main()
