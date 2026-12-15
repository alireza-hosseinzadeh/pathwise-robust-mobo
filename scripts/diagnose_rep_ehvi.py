#!/usr/bin/env python3
"""Which part of Rep-EHVI is failing?  Three diagnostics at laptop scale.

The campaigns show Rep-EHVI trailing MARS on its own metric, but cannot say
*why*.  Three hypotheses have different fixes, and this script separates
them on one short trajectory per seed, at settings that run on a CPU in
minutes:

  criterion   one-step expected improvement is the wrong thing to maximise
  estimator   the acquisition value is a noisy or biased proxy for it
  optimiser   the acquisition is fine but its maximiser is not found

At every iteration of a Rep-EHVI trajectory, with the surrogate fitted on
the current data, the script

  1. ORACLE       optimises Rep-EHVI, MARS and (if installed) Path-EHVI on the
                  *same* state, and computes the TRUE one-step EHVR gain of
                  each pick with the exact evaluation machinery -- plus the
                  best true gain over a Sobol candidate set (the greedy
                  oracle).  If Rep-EHVI's pick gains less than MARS's, it is
                  failing at its own one-step objective: not the criterion.
  2. FIDELITY     rank-correlates each acquisition with the true gain over
                  the candidate set.  A low correlation for Rep-EHVI is the
                  estimator hypothesis, directly.
  3. OPTIMISER    compares the acquisition value the optimiser returned with
                  the best value over the candidate set (and the refined
                  grid on d <= 2).  A gap is the optimiser hypothesis.
  4. VARIANCE     at a few iterations, rebuilds the Rep-EHVI acquisition
                  under different seeds and budgets (posterior samples S x
                  path samples R), and reports how stable the candidate
                  ranking is and how much of the noise each budget removes.
                  Also measures the inner contour solve: values at 18 fixed
                  steps versus 200, same seed.

Nothing here is a benchmark result; it is a diagnosis.  Settings are
deliberately small (the ``--fast`` defaults finish in ~10 min on toy).

    python scripts/diagnose_rep_ehvi.py                    # toy, 2 seeds
    python scripts/diagnose_rep_ehvi.py --problem gmm2_noise4x
    python scripts/diagnose_rep_ehvi.py --problem dtlz4 --optimizer lbfgs
    python scripts/diagnose_rep_ehvi.py --problem toy --iterations 12 --seeds 3

Run from the package root with the prmobo environment active.  Results
(JSON + a printed summary with an interpretation) go to ``--out``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from botorch.utils.sampling import draw_sobol_samples  # noqa: E402

from prmobo.config import load_config  # noqa: E402
from prmobo.acquisitions.registry import resolve_method  # noqa: E402
from prmobo.benchmark.evaluation import (  # noqa: E402
    DesignMeasureCache,
    evaluate_design_collection,
)
from prmobo.benchmark.initial_conditions import get_initial_data  # noqa: E402
from prmobo.benchmark.loop import optimize_acquisition_q1  # noqa: E402
from prmobo.models import build_and_fit_model  # noqa: E402
from prmobo.problems import build_context  # noqa: E402
from prmobo.utils.sampling import sobol_dirichlet_stick_breaking  # noqa: E402

try:  # v2.4+: the sample-path acquisitions, if present
    from prmobo.acquisitions.path_ehvi import (  # noqa: E402
        get_path_cvar_hvi, get_path_ehvi, get_path_ts)
    HAVE_PATH = True
except Exception:  # noqa: BLE001
    HAVE_PATH = False
try:
    from prmobo.benchmark.evaluation import realized_front_risk  # noqa: E402
except Exception:  # noqa: BLE001
    realized_front_risk = None


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation without scipy."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 3 or np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return float("nan")
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def eval_acq(acq, C: torch.Tensor, chunk: int = 8) -> np.ndarray:
    """Acquisition values on a candidate set ``N x d`` -> ``N``."""
    vals = []
    with torch.no_grad():
        for lo in range(0, C.shape[0], chunk):
            vals.append(acq(C[lo:lo + chunk].unsqueeze(-2)).reshape(-1))
    return torch.cat(vals).detach().cpu().numpy().astype(float)


def target_values(X: torch.Tensor, ctx, cfg, dirs, seed: int,
                  cache: DesignMeasureCache, realized: bool) -> Dict[str, float]:
    """Value of the collection X on every target we score against."""
    ev = evaluate_design_collection(X=X, ctx=ctx, cfg=cfg, eval_directions=dirs,
                                    seed=seed, cache=cache)
    out = {"contour": float(ev["ehvr"])}
    if realized and realized_front_risk is not None:
        rr = realized_front_risk(X=X, ctx=ctx, cfg=cfg, seed=seed)
        out["realized_mean"] = float(rr["ehvr_realized_mean"])
        out["realized_cvar"] = float(rr["ehvr_realized_cvar"])
    return out


def true_gain(X: torch.Tensor, x: torch.Tensor, ctx, cfg, dirs, seed: int,
              cache: DesignMeasureCache, base: Dict[str, float],
              realized: bool = False) -> Dict[str, float]:
    vals = target_values(torch.cat([X, x.reshape(1, -1)], dim=0), ctx, cfg,
                         dirs, seed, cache, realized)
    return {k: vals[k] - base[k] for k in vals}


def fmt(v: float, n: int = 4) -> str:
    return "nan" if v is None or (isinstance(v, float) and math.isnan(v)) \
        else f"{v:.{n}g}"


# ---------------------------------------------------------------------------
# The diagnostic trajectory
# ---------------------------------------------------------------------------

def build_acq(name, spec, mcfg, model, X, ctx, seed):
    if name.startswith("path_ts"):
        return get_path_ts(model=model, X_baseline=X, ctx=ctx, cfg=mcfg, seed=seed)
    if name.startswith("path_cvar"):
        return get_path_cvar_hvi(model=model, X_baseline=X, ctx=ctx, cfg=mcfg,
                                 seed=seed)
    if name.startswith("path"):
        return get_path_ehvi(model=model, X_baseline=X, ctx=ctx, cfg=mcfg,
                             seed=seed)
    return spec.factory(model=model, X_baseline=X, ctx=ctx, cfg=mcfg, seed=seed)


class Deadline:
    """Wall-clock budget; stages ask whether they still fit."""

    def __init__(self, hours: Optional[float]):
        self.t0 = time.time()
        self.limit = None if not hours else float(hours) * 3600.0

    def remaining(self) -> float:
        return float("inf") if self.limit is None else self.limit - (time.time() - self.t0)

    def fits(self, seconds: float, margin: float = 1.25) -> bool:
        return self.remaining() > margin * seconds + 120.0


def save_seed(path: Path, init_seed: int, X, Y, rows, var_rows, targets, methods,
              complete: bool) -> None:
    payload = {"init_seed": init_seed, "iterations": rows, "variance": var_rows,
               "targets": targets, "methods": methods, "complete": complete,
               "X": X.detach().cpu().tolist(), "Y": Y.detach().cpu().tolist()}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=1, default=float))
    tmp.replace(path)


def run_seed(cfg, init_seed: int, args, deadline: "Deadline",
             out_dir: Path) -> Dict[str, object]:
    ctx = build_context(cfg)
    tk = ctx.tkwargs
    dirs = sobol_dirichlet_stick_breaking(
        n=cfg.N_REPRESENTATIVES, m=ctx.M, simplex_eps=cfg.SIMPLEX_EPS,
        seed=12_345, dtype=cfg.DTYPE, device=ctx.device)
    X, Y = get_initial_data(ctx=ctx, cfg=cfg, init_seed=init_seed)
    X, Y = X.to(**tk), Y.to(**tk)
    eval_seed = 200_000 + 10_000 * init_seed
    cache = DesignMeasureCache()
    realized = bool(args.realized)
    seed_path = out_dir / f"seed_{init_seed}.json"
    rows: List[Dict[str, object]] = []
    var_rows: List[Dict[str, object]] = []
    start_it = 0
    if args.resume and seed_path.exists():
        try:
            prev = json.loads(seed_path.read_text())
            if prev.get("complete"):
                print(f"  [seed {init_seed}] already complete -- skipped")
                return prev
            if prev.get("X") and prev.get("iterations"):
                X = torch.tensor(prev["X"], **tk); Y = torch.tensor(prev["Y"], **tk)
                rows = list(prev["iterations"]); var_rows = list(prev.get("variance", []))
                start_it = len(rows)
                print(f"  [seed {init_seed}] resuming at iteration {start_it + 1} "
                      f"with {int(X.shape[0])} observations")
        except Exception as err:  # noqa: BLE001
            print(f"  [seed {init_seed}] could not resume ({err!r}); starting over")
            rows, var_rows, start_it = [], [], 0

    # Methods scored at every state: (display name, registry name, alpha override)
    wanted = set(args.methods)
    specs: Dict[str, tuple] = {}
    for name in ("rep_ehvi", "mars"):
        if name in wanted:
            specs[name] = (name, None)
    for a in args.acq_alpha:
        specs[f"rep_ehvi_a{a:g}"] = ("rep_ehvi", float(a))
    if HAVE_PATH:
        for name in ("path_ehvi", "path_cvar_hvi", "path_ts"):
            if name not in wanted:
                continue
            try:
                resolve_method(name, cfg); specs[name] = (name, None)
            except Exception:  # noqa: BLE001
                pass
    if "rep_ehvi" not in specs:
        specs["rep_ehvi"] = ("rep_ehvi", None)   # the trajectory needs it
    resolved = {}
    for disp, (reg, alpha) in specs.items():
        spec, mcfg = resolve_method(reg, cfg)
        if alpha is not None:
            mcfg = mcfg.with_overrides({"ACQ_ALPHA": alpha})
        resolved[disp] = (spec, mcfg)

    C = draw_sobol_samples(bounds=ctx.standard_bounds, n=args.candidates, q=1,
                           seed=777 + init_seed).squeeze(-2).to(**tk)
    C_sub = C[: args.variance_candidates]
    C_opt = (draw_sobol_samples(bounds=ctx.standard_bounds, n=args.opt_candidates, q=1,
                                seed=778 + init_seed).squeeze(-2).to(**tk)
             if args.opt_candidates > 0 else None)

    last_it_seconds = 0.0
    for it in range(start_it, args.iterations):
        if rows and not deadline.fits(last_it_seconds):
            print(f"  [seed {init_seed}] stopping before iteration {it + 1}: "
                  f"{deadline.remaining() / 60:.0f} min left, last iteration took "
                  f"{last_it_seconds / 60:.0f} min", flush=True)
            break
        t_it = time.time()
        base = target_values(X, ctx, cfg, dirs, eval_seed, cache, realized)
        row: Dict[str, object] = {"iteration": it, "n_obs": int(X.shape[0]),
                                  "ehvr_state": base["contour"]}
        for k, v in base.items():
            row[f"state_{k}"] = v

        # --- surrogates on the current state (one per model kind / N_W) ----
        models: Dict[tuple, object] = {}
        def model_for(spec, mcfg):
            key = (spec.model_kind, int(mcfg.N_W_MODEL))
            if key not in models:
                models[key] = build_and_fit_model(
                    train_x=X, train_y=Y, ctx=ctx, cfg=mcfg,
                    model_kind=spec.model_kind, seed=init_seed, iteration=it)
            return models[key]

        acq_seed = 50_000 + 100 * init_seed + it
        picks: Dict[str, torch.Tensor] = {}
        acq_on_C: Dict[str, np.ndarray] = {}
        for disp, (spec, mcfg) in resolved.items():
            t0 = time.time()
            try:
                acq = build_acq(disp, spec, mcfg, model_for(spec, mcfg), X, ctx, acq_seed)
                cand, val = optimize_acquisition_q1(acq=acq, ctx=ctx, cfg=mcfg, seed=acq_seed)
                vals = eval_acq(acq, C)
            except Exception as err:  # noqa: BLE001
                row[f"{disp}_error"] = repr(err)[:200]
                continue
            picks[disp] = cand.reshape(1, -1).to(**tk)
            acq_on_C[disp] = vals
            v_opt = float(val) if val is not None else float("nan")
            v_grid = float(np.nanmax(vals))
            if C_opt is not None:
                try:
                    v_dense = float(np.nanmax(eval_acq(acq, C_opt)))
                    row[f"{disp}_dense_best_value"] = v_dense
                    row[f"{disp}_optimiser_gap_dense_rel"] = (
                        (v_dense - v_opt) / max(abs(v_dense), abs(v_opt), 1e-12))
                    v_grid = max(v_grid, v_dense)
                except Exception as err:  # noqa: BLE001
                    row[f"{disp}_dense_error"] = repr(err)[:120]
            scale = max(abs(v_grid), abs(v_opt), 1e-12)
            row[f"{disp}_opt_value"] = v_opt
            row[f"{disp}_candidate_best_value"] = v_grid
            row[f"{disp}_optimiser_gap_rel"] = (v_grid - v_opt) / scale
            row[f"{disp}_acq_seconds"] = time.time() - t0
            del acq

        # --- true gains on every target, for the candidate set and the picks -
        gains_C = [true_gain(X, C[i], ctx, cfg, dirs, eval_seed, cache, base, realized)
                   for i in range(C.shape[0])]
        targets = list(base.keys())
        G = {t: np.array([g[t] for g in gains_C]) for t in targets}
        for t in targets:
            row[f"oracle_best_gain_{t}"] = float(G[t].max())
        row["oracle_best_gain"] = row["oracle_best_gain_contour"]
        row["candidate_gains"] = {t: [float(v) for v in G[t]] for t in targets}
        row["candidate_acq"] = {d: [float(v) for v in acq_on_C[d]] for d in acq_on_C}
        for disp, cand in picks.items():
            g = true_gain(X, cand, ctx, cfg, dirs, eval_seed, cache, base, realized)
            top5 = np.argsort(-acq_on_C[disp])[:5]
            for t in targets:
                row[f"{disp}_true_gain_{t}"] = g[t]
                row[f"{disp}_fidelity_{t}"] = spearman(acq_on_C[disp], G[t])
                # precision at the top: mean true gain of the acquisition's five
                # favourite candidates as a fraction of the best available gain
                best = float(G[t].max())
                row[f"{disp}_top5_precision_{t}"] = (
                    float(G[t][top5].mean() / best) if best > 0 else float("nan"))
            row[f"{disp}_true_gain"] = g["contour"]
            row[f"{disp}_gain_frac_of_oracle"] = (
                g["contour"] / row["oracle_best_gain"] if row["oracle_best_gain"] > 0
                else float("nan"))
            row[f"{disp}_fidelity_spearman"] = row[f"{disp}_fidelity_contour"]
            j = int(np.nanargmax(acq_on_C[disp]))
            row[f"{disp}_argmax_on_C_true_gain"] = float(G["contour"][j])

        # --- clairvoyant decomposition: the TRUE evaluator at the acquisition's
        #     own noise/path budget vs the full-budget truth. Isolates the loss
        #     from finite n_w and paths from the loss due to the surrogate.
        try:
            rep_cfg = resolved["rep_ehvi"][1]
            cv_cfg = cfg.with_overrides({
                "EVAL_NOISE_SAMPLES": int(rep_cfg.N_W_MODEL),
                "EHVR_PATH_SAMPLES": int(rep_cfg.PATH_SAMPLES_ACQ),
                "EHVR_EXACT_ENUM_THRESHOLD": 0})
            cv_cache = DesignMeasureCache()
            cv_base = float(evaluate_design_collection(
                X=X, ctx=ctx, cfg=cv_cfg, eval_directions=dirs, seed=eval_seed + 7,
                cache=cv_cache)["ehvr"])
            cv = np.array([float(evaluate_design_collection(
                X=torch.cat([X, C[i].reshape(1, -1)]), ctx=ctx, cfg=cv_cfg,
                eval_directions=dirs, seed=eval_seed + 7, cache=cv_cache)["ehvr"]) - cv_base
                for i in range(C.shape[0])])
            row["clairvoyant_fidelity"] = spearman(cv, G["contour"])
        except Exception as err:  # noqa: BLE001
            row["clairvoyant_error"] = repr(err)[:200]

        # --- variance decomposition over (S, R, N_W) budgets, at chosen states
        if it in set(args.variance_iterations) and "rep_ehvi" in resolved:
            spec_rep, cfg_rep = resolved["rep_ehvi"]
            sub_gains = G["contour"][: C_sub.shape[0]]
            last_budget_seconds = 0.0
            for S, R, W in args.budgets:
                if not deadline.fits(max(last_budget_seconds, 60.0) * args.variance_seeds):
                    var_rows.append(dict(iteration=it, S=int(S), R=int(R), W=int(W),
                                         error="skipped: time budget"))
                    print(f"      budget S={S} R={R} W={W}: skipped (time budget)", flush=True)
                    continue
                t_b = time.time()
                mcfg_b = cfg_rep.with_overrides(
                    {"MC_SAMPLES_ACQ": int(S), "PATH_SAMPLES_ACQ": int(R),
                     "N_W_MODEL": int(W)})
                try:
                    model_b = model_for(spec_rep, mcfg_b)
                    vals_by_seed, secs = [], []
                    for k in range(args.variance_seeds):
                        t0 = time.time()
                        acq = spec_rep.factory(model=model_b, X_baseline=X, ctx=ctx,
                                               cfg=mcfg_b, seed=90_000 + 1000 * k + it)
                        vals_by_seed.append(eval_acq(acq, C_sub))
                        secs.append(time.time() - t0)
                        del acq
                    V = np.stack(vals_by_seed)
                    pairs = [spearman(V[a], V[b]) for a in range(len(V))
                             for b in range(a + 1, len(V))]
                    D = V[:, :, None] - V[:, None, :]
                    mean_d = np.abs(D.mean(0)); sd_d = D.std(0)
                    iu = np.triu_indices(V.shape[1], 1)
                    snr = float(np.nanmedian(mean_d[iu] / (sd_d[iu] + 1e-12)))
                    fid = float(np.nanmean([spearman(v, sub_gains) for v in V]))
                    var_rows.append(dict(
                        iteration=it, S=int(S), R=int(R), W=int(W),
                        rank_stability=float(np.nanmean(pairs)),
                        difference_snr=snr, fidelity_mean=fid,
                        seconds_per_build=float(np.mean(secs))))
                    print(f"      budget S={S} R={R} W={W}: stability "
                          f"{var_rows[-1]['rank_stability']:.2f} SNR {snr:.2f} "
                          f"fidelity {fid:.2f} ({np.mean(secs):.0f}s)", flush=True)
                except Exception as err:  # noqa: BLE001
                    var_rows.append(dict(iteration=it, S=int(S), R=int(R), W=int(W),
                                         error=repr(err)[:200]))
                last_budget_seconds = (time.time() - t_b) / max(1, args.variance_seeds)

        # --- advance the trajectory ------------------------------------------
        adv = args.advance
        if adv == "oracle":
            x_new = C[int(np.argmax(G["contour"]))].reshape(1, -1)
        else:
            x_new = picks.get(adv, picks.get("rep_ehvi"))
        X = torch.cat([X, x_new], dim=0)
        Y = torch.cat([Y, ctx.eval_problem(x_new)], dim=0)
        row["advanced_by"] = adv
        row["seconds"] = time.time() - t_it
        last_it_seconds = row["seconds"]
        rows.append(row)
        save_seed(seed_path, init_seed, X, Y, rows, var_rows, list(base.keys()),
                  list(resolved.keys()), complete=False)
        print(f"  [seed {init_seed} | iter {it + 1}/{args.iterations}] "
              f"state EHVR {base['contour']:.4g} | true gain "
              + " ".join(f"{d} {fmt(row.get(f'{d}_true_gain'))}" for d in picks)
              + f" oracle {fmt(row['oracle_best_gain'])} | fidelity "
              + " ".join(f"{d} {fmt(row.get(f'{d}_fidelity_spearman'), 2)}" for d in picks)
              + f" | clairvoyant {fmt(row.get('clairvoyant_fidelity'), 2)}"
              f" ({row['seconds']:.0f}s)", flush=True)
        models.clear()

    complete = len(rows) >= args.iterations
    targets = list(rows[-1].keys()) if rows else []
    targets = [k[len("state_"):] for k in targets if k.startswith("state_")]
    save_seed(seed_path, init_seed, X, Y, rows, var_rows, targets,
              list(resolved.keys()), complete=complete)
    return {"init_seed": init_seed, "iterations": rows, "variance": var_rows,
            "targets": targets, "methods": list(resolved.keys()),
            "complete": complete}


# ---------------------------------------------------------------------------
# Summary and interpretation
# ---------------------------------------------------------------------------

def summarise(results: List[Dict[str, object]], problem: str,
              optimizer: str) -> Dict[str, object]:
    its = [r for res in results for r in res["iterations"]]
    var = [v for res in results for v in res["variance"] if "error" not in v]
    methods = sorted({m for res in results for m in res.get("methods", [])})
    targets = sorted({t for res in results for t in res.get("targets", [])})

    def col(key):
        return np.array([r.get(key, float("nan")) for r in its], float)

    out: Dict[str, object] = {"problem": problem, "optimizer": optimizer,
                              "n_states": len(its), "methods": methods,
                              "targets": targets}
    oracle = col("oracle_best_gain")
    informative = oracle > 0
    out["states_with_any_gain_available"] = int(informative.sum())
    rep, mars = col("rep_ehvi_true_gain"), col("mars_true_gain")
    both = informative & np.isfinite(rep) & np.isfinite(mars)
    out["rep_gt_mars_frac"] = float(np.mean(rep[both] > mars[both])) if both.any() else None
    out["rep_lt_mars_frac"] = float(np.mean(rep[both] < mars[both])) if both.any() else None
    out["tie_frac"] = float(np.mean(rep[both] == mars[both])) if both.any() else None
    per_method = {}
    for m in methods:
        d = {}
        d["gain_frac_of_oracle_median"] = float(np.nanmedian(col(f"{m}_gain_frac_of_oracle")))
        for t in targets:
            d[f"fidelity_{t}_median"] = float(np.nanmedian(col(f"{m}_fidelity_{t}")))
            d[f"top5_precision_{t}_median"] = float(np.nanmedian(col(f"{m}_top5_precision_{t}")))
        gap = col(f"{m}_optimiser_gap_rel")
        d["optimiser_beaten_frac"] = float(np.nanmean(gap > 0.05)) if np.isfinite(gap).any() else None
        d["seconds_median"] = float(np.nanmedian(col(f"{m}_acq_seconds")))
        per_method[m] = d
    out["per_method"] = per_method
    cv = col("clairvoyant_fidelity")
    out["clairvoyant_fidelity_median"] = float(np.nanmedian(cv)) if np.isfinite(cv).any() else None
    if var:
        agg: Dict[tuple, list] = {}
        for v in var:
            agg.setdefault((v["S"], v["R"], v["W"]), []).append(v)
        out["variance"] = [
            dict(S=S, R=R, W=W,
                 rank_stability=float(np.nanmean([v["rank_stability"] for v in vs])),
                 difference_snr=float(np.nanmedian([v["difference_snr"] for v in vs])),
                 fidelity=float(np.nanmean([v["fidelity_mean"] for v in vs])),
                 seconds=float(np.mean([v["seconds_per_build"] for v in vs])))
            for (S, R, W), vs in sorted(agg.items())]
    return out


def interpret(s: Dict[str, object]) -> List[str]:
    lines = []
    n_inf, n = s["states_with_any_gain_available"], s["n_states"]
    if n_inf < max(3, n // 2):
        lines.append(
            f"Only {n_inf} of {n} states had ANY candidate with a positive gain: "
            "the trajectory sat on a plateau where no acquisition can be "
            "judged. Re-run with --full, more iterations, or --advance mars.")
    if s.get("rep_gt_mars_frac") is not None:
        lines.append(
            f"On the {n_inf} informative states, Rep-EHVI's pick gained more than "
            f"MARS's on {s['rep_gt_mars_frac']:.0%}, less on {s['rep_lt_mars_frac']:.0%}, "
            f"tied on {s['tie_frac']:.0%}. Less on most = fails at its own "
            "one-step objective (estimator/optimiser); more on most with a worse "
            "final outcome = the criterion / trajectory.")
    pm = s["per_method"]
    for t in s["targets"]:
        parts = [f"{m} {pm[m].get(f'fidelity_{t}_median', float('nan')):.2f}"
                 for m in s["methods"]]
        lines.append(f"Fidelity vs the {t} target (rank corr, median): " + ", ".join(parts))
        parts = [f"{m} {pm[m].get(f'top5_precision_{t}_median', float('nan')):.2f}"
                 for m in s["methods"]]
        lines.append(f"Top-5 precision vs the {t} target (true gain of the acquisition's "
                     "5 favourites / best available, median): " + ", ".join(parts) +
                     ". Moderate fidelity with low top-5 precision = the surrogate is "
                     "confidently wrong at the top of the ranking (a stall), not noisy.")
    if s.get("clairvoyant_fidelity_median") is not None:
        lines.append(
            f"Clairvoyant fidelity {s['clairvoyant_fidelity_median']:.2f}: the TRUE "
            "evaluator at the acquisition's own noise/path budget vs the full "
            "budget. Compare with Rep-EHVI's fidelity: the gap between the two "
            "is the surrogate's share; the gap from 1 is the finite-budget share.")
    gaps = [(m, pm[m]["optimiser_beaten_frac"]) for m in s["methods"]
            if pm[m].get("optimiser_beaten_frac") is not None]
    lines.append("Optimiser beaten by a Sobol set (>5%) on: " +
                 ", ".join(f"{m} {g:.0%}" for m, g in gaps))
    if s.get("variance"):
        best = max(s["variance"], key=lambda v: v["rank_stability"])
        lines.append(
            f"Budget: most stable ranking at S={best['S']} R={best['R']} "
            f"N_W={best['W']} (stability {best['rank_stability']:.2f}, "
            f"fidelity {best['fidelity']:.2f}); read the table for which "
            "dimension moves stability and fidelity.")
    lines.append("Cost per acquisition (s, median): " + ", ".join(
        f"{m} {pm[m]['seconds_median']:.0f}" for m in s["methods"]))
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--problem", default="toy",
                    help="canonical config stem without the prefix")
    ap.add_argument("--iterations", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--first-seed", type=int, default=0,
                    help="first init seed (seeds run first .. first+seeds-1)")
    ap.add_argument("--candidates", type=int, default=64,
                    help="Sobol candidates scored with the TRUE evaluator (expensive)")
    ap.add_argument("--opt-candidates", type=int, default=0,
                    help="extra Sobol candidates scored by the acquisition only, for "
                         "the optimiser-gap test (cheap; use ~4096 for d >= 3)")
    ap.add_argument("--variance-candidates", type=int, default=16)
    ap.add_argument("--variance-seeds", type=int, default=4)
    ap.add_argument("--variance-iterations", type=int, nargs="*",
                    default=[1, 4, 7])
    ap.add_argument("--budgets", type=str, default="64x12x16,256x12x16,64x12x64,256x12x64",
                    help="comma list of SxRxW (posterior samples x paths x N_W_MODEL); "
                         "SxR keeps the config's N_W_MODEL")
    ap.add_argument("--advance", choices=["rep_ehvi", "mars", "oracle", "path_ehvi",
                                          "path_cvar_hvi"], default="rep_ehvi",
                    help="whose pick advances the trajectory (default rep_ehvi)")
    ap.add_argument("--realized", action="store_true",
                    help="also score every pick on the realised-front mean/CVaR targets")
    ap.add_argument("--acq-alpha", type=float, nargs="*", default=[],
                    help="extra rep_ehvi variants with ACQ_ALPHA set, e.g. 0.5 0.7")
    ap.add_argument("--optimizer", choices=["auto", "lbfgs", "grid"],
                    default="auto")
    ap.add_argument("--full", action="store_true",
                    help="campaign-scale acquisition budgets (slow)")
    ap.add_argument("--exact-eval", action="store_true",
                    help="campaign-scale evaluation (512 noise draws, 4096 paths) "
                         "for the true gains; slower, less MC noise in the truth")
    ap.add_argument("--methods", type=str, default="rep_ehvi,mars,path_ehvi,path_cvar_hvi,path_ts",
                    help="comma list of methods to score at every state")
    ap.add_argument("--time-budget", type=float, default=None,
                    help="hours; stop gracefully (with a summary) before exceeding it")
    ap.add_argument("--resume", action="store_true",
                    help="continue seeds from their per-iteration checkpoints")
    ap.add_argument("--summary-only", action="store_true",
                    help="rebuild the summary from existing seed_*.json and exit")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    budgets = []
    for b in args.budgets.split(","):
        parts = [int(v) for v in b.split("x")]
        budgets.append(tuple(parts) if len(parts) == 3 else (parts[0], parts[1], None))
    args.budgets = budgets

    cfg_path = ROOT / "configs" / f"canonical_{args.problem}.json"
    if not cfg_path.exists():
        sys.exit(f"no such config: {cfg_path}")
    cfg = load_config(cfg_path)
    overrides = {
        "CONFIG_NAME": f"diag_{args.problem}",
        "ITER_CHECKPOINT": False, "RESUME_COMPLETED": False,
        "ACQ_OPT_METHOD": args.optimizer,
        "EVAL_NOISE_SAMPLES": 512 if args.exact_eval else 128,
        "EHVR_PATH_SAMPLES": 4096 if args.exact_eval else 512,
        "EHVR_EXACT_ENUM_THRESHOLD": 4096 if args.exact_eval else 512,
    }
    if not args.full:
        overrides.update({
            "MC_SAMPLES_ACQ": 64, "PATH_SAMPLES_ACQ": 12, "N_W_MODEL": 16,
            "OPT_RAW_SAMPLES": 64, "OPT_NUM_RESTARTS": 4, "OPT_MAXITER": 40,
            "ACQ_GRID_N": 513, "ACQ_GRID_TOPK": 4,
        })
    for key in ("EVAL_REALIZED_RISK", "EVAL_RISK_NEUTRAL"):
        if hasattr(cfg, key):
            overrides[key] = False
    if args.realized and hasattr(cfg, "EVAL_REALIZED_DRAWS") and not args.full:
        overrides["EVAL_REALIZED_DRAWS"] = 128
    if hasattr(cfg, "DEVICE"):
        overrides["DEVICE"] = "cpu"
    if hasattr(cfg, "PATH_ACQ_SAMPLES") and not args.full:
        overrides["PATH_ACQ_SAMPLES"] = 64
    cfg = cfg.with_overrides(overrides)
    args.budgets = [(S, R, W if W is not None else int(cfg.N_W_MODEL))
                    for (S, R, W) in args.budgets]

    out_dir = Path(args.out or (ROOT / "output" / f"diag_{args.problem}"))
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.summary_only:
        results = [json.loads(p.read_text()) for p in sorted(out_dir.glob("seed_*.json"))]
        if not results:
            sys.exit(f"no seed_*.json in {out_dir}")
    else:
        deadline = Deadline(args.time_budget)
        print(f"diagnosing rep_ehvi on {args.problem}: {args.seeds} seeds x "
              f"{args.iterations} iterations, {args.candidates} candidates, "
              f"optimizer={args.optimizer}, methods={args.methods}, "
              f"time budget={args.time_budget or 'none'} h")
        results = []
        for s in range(args.first_seed, args.first_seed + args.seeds):
            if s > args.first_seed and results and not deadline.fits(
                    sum(r.get("seconds", 0.0) for r in results[-1]["iterations"])):
                print(f"stopping before seed {s}: not enough time left for another seed")
                break
            results.append(run_seed(cfg, s, args, deadline, out_dir))

    summary = summarise(results, args.problem, args.optimizer)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("\n" + "=" * 78)
    print(f"SUMMARY  {args.problem}  ({summary['n_states']} states)")
    print("=" * 78)
    for k, v in summary.items():
        if k == "variance":
            print("  variance table (Rep-EHVI acquisition, rebuilt under different seeds):")
            print(f"    {'S':>5} {'R':>4} {'N_W':>4} {'rank_stab':>10} {'diff_SNR':>9} {'fidelity':>9} {'sec/build':>10}")
            for r in v:
                print(f"    {r['S']:>5} {r['R']:>4} {r['W']:>4} {r['rank_stability']:>10.2f} "
                      f"{r['difference_snr']:>9.2f} {r['fidelity']:>9.2f} {r['seconds']:>10.1f}")
        elif k == "per_method":
            for m, d in v.items():
                print(f"  {m}: " + ", ".join(f"{kk}={vv:.3g}" if isinstance(vv, float) else f"{kk}={vv}" for kk, vv in d.items()))
        elif isinstance(v, float):
            print(f"  {k:<44}{v:.4g}")
        else:
            print(f"  {k:<44}{v}")
    print("-" * 78)
    for line in interpret(summary):
        print("* " + line)
    print(f"\nwritten: {out_dir}")


if __name__ == "__main__":
    main()
