"""Benchmark loop.

``run_one_method`` executes one BO trajectory for any registered method (or
config-defined ablation).  ``run_benchmark`` iterates methods x seeds with
checkpoint/resume and writes all reports.

Seed conventions (unchanged from the original protocol so that runs remain
comparable):

    initial design        : seed
    model perturbations   : 20_000 + 100 * seed + iteration
    GP init/fit           : 30_000 + 1_000 * seed + iteration
    sampler / acquisition : 40_000..70_000 families as below
    evaluation            : 300_000 + 10_000 * seed + iteration
    shared eval directions: 12_345

Batch selection (q = BATCH_SIZE > 1) is exact sequential greedy: the j-th
inner step optimises the same differentiable q = 1 acquisition with the j-1
already-selected (unobserved) batch points appended to ``X_baseline``, i.e.
qNEHVI-style pending-point conditioning.  With q = 1 the code path is
byte-identical to the pre-2.0 loop.  Within an iteration the j-th greedy
step perturbs the acquisition seed by ``17 * j`` so that
scalarisation-weight and Thompson-draw methods produce diverse batches.

Constrained protocols: under the default ``CONSTRAINT_HANDLING="masking"``
the loop is unchanged (hard-masked observations).  Under
``"feasibility_weighted"`` the surrogate is fit on ``[Y_raw, slack]``
(M + C outputs) and constraint-aware acquisitions apply the differentiable
soft mask / native BoTorch constraints; the EHVR evaluation layer is always
the exact hard-masked truth, identical across protocols.

Timing convention: ``algorithm_time`` covers model fitting, acquisition
construction/optimisation, and objective evaluation; ``evaluation_time``
covers the external EHVR metric only and is not charged to any method.
"""

from __future__ import annotations

import gc
import os
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

from botorch.optim.optimize import optimize_acqf
from botorch.utils.sampling import draw_sobol_samples

from .. import __version__ as PRMOBO_VERSION
from ..acquisitions import baselines
from ..acquisitions.feasibility import (
    compute_slack_scale,
    is_soft_constrained,
)
from ..acquisitions.registry import MethodSpec, resolve_method
from ..config import Config, config_as_json
from ..models import build_and_fit_model
from ..problems import ProblemContext, build_context
from ..utils.sampling import set_seed, sobol_dirichlet_stick_breaking
from .bias_variance import (
    bias_variance_analysis,
    print_bias_variance,
    write_bias_variance_csvs,
)
from .evaluation import DesignMeasureCache, evaluate_design_collection
from .initial_conditions import get_initial_data
from .reporting import (
    compute_statistical_analysis,
    print_aggregate_console_summary,
    print_statistical_analysis,
    write_aggregate_summary_csv,
    write_final_summary_csv,
    write_statistical_analysis_csvs,
    write_trajectory_csv,
)


# ---------------------------------------------------------------------------
# Acquisition optimisation
# ---------------------------------------------------------------------------

def make_candidate_set(ctx: ProblemContext, cfg: Config, seed: int
                       ) -> torch.Tensor:
    if cfg.USE_GRID_FOR_1D and ctx.dim == 1:
        return torch.linspace(0.0, 1.0, cfg.GRID_N, **ctx.tkwargs)\
            .unsqueeze(-1).unsqueeze(-2)
    return draw_sobol_samples(
        bounds=ctx.standard_bounds, n=cfg.CANDIDATE_SET_N, q=1, seed=seed
    ).to(**ctx.tkwargs)


def _acq_grid(ctx: ProblemContext, cfg: Config, seed: int) -> torch.Tensor:
    """Dense evaluation grid in the (N, q=1, d) candidate-set layout:
    exhaustive linspace for d = 1, scrambled Sobol otherwise."""
    n = int(cfg.ACQ_GRID_N)
    if ctx.dim == 1:
        return torch.linspace(0.0, 1.0, n, **ctx.tkwargs)\
            .unsqueeze(-1).unsqueeze(-2)
    return draw_sobol_samples(
        bounds=ctx.standard_bounds, n=n, q=1, seed=seed
    ).to(**ctx.tkwargs)


def _init_batch_limit(cfg: Config) -> int:
    """Candidates scored per forward pass during optimize_acqf's warm start.

    BoTorch's ``gen_batch_initial_conditions`` reads
    ``options.get("init_batch_limit", options.get("batch_limit"))``, so with
    ``batch_limit`` set the warm start already runs at ``OPT_BATCH_LIMIT``.
    ``OPT_INIT_BATCH_LIMIT`` only decouples the two; ``0`` keeps them equal.
    """
    value = int(getattr(cfg, "OPT_INIT_BATCH_LIMIT", 0) or 0)
    if value <= 0:
        value = max(int(cfg.OPT_BATCH_LIMIT), 1)
    return max(1, value)


def peak_rss_gb() -> float:
    """Peak resident set size of this process, in GiB (0.0 if unavailable)."""
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:  # pragma: no cover - platform dependent
        return 0.0
    # Linux reports kibibytes; macOS reports bytes.
    if sys.platform == "darwin":
        return float(peak) / (1024.0 ** 3)
    return float(peak) / (1024.0 ** 2)


def optimize_acquisition_q1(acq, ctx: ProblemContext, cfg: Config, seed: int):
    """Acquisition maximization: exhaustive/Sobol grid search with
    optional multi-start L-BFGS refinement (``ACQ_OPT_METHOD`` in
    {"auto", "grid"}), or plain multi-restart ``optimize_acqf``
    ("lbfgs"), with the legacy candidate-set fallback."""
    method = str(getattr(cfg, "ACQ_OPT_METHOD", "auto")).lower()
    use_grid = (method == "grid"
                or (method == "auto" and cfg.USE_GRID_FOR_1D
                    and ctx.dim <= int(getattr(cfg,
                                               "ACQ_GRID_MAX_DIM", 1))))
    if use_grid:
        set_seed(seed)
        grid = _acq_grid(ctx, cfg, seed)
        chunk = max(int(cfg.OPT_BATCH_LIMIT), 1)
        vals_parts = []
        with torch.no_grad():
            for lo in range(0, grid.shape[0], chunk):
                vals_parts.append(acq(grid[lo:lo + chunk]).reshape(-1))
        vals = torch.cat(vals_parts)
        k = min(int(cfg.ACQ_GRID_TOPK), grid.shape[0])
        top = torch.topk(vals, k=k).indices
        best_x = grid[top[0]].detach()
        best_v = float(vals[top[0]].cpu().item())
        if cfg.ACQ_GRID_REFINE and cfg.USE_OPTIMIZE_ACQF:
            try:
                with torch.enable_grad():
                    cand, val = optimize_acqf(
                        acq_function=acq,
                        bounds=ctx.standard_bounds,
                        q=1,
                        num_restarts=k,
                        raw_samples=cfg.OPT_RAW_SAMPLES,
                        batch_initial_conditions=grid[top].detach(),
                        options={"batch_limit": cfg.OPT_BATCH_LIMIT,
                                 "init_batch_limit": _init_batch_limit(cfg),
                                 "sample_around_best": bool(getattr(cfg, "OPT_SAMPLE_AROUND_BEST", False)),
                                 "maxiter": cfg.OPT_MAXITER},
                    )
                v = float(val.detach().cpu().reshape(-1)[0].item())
                if v >= best_v:
                    return cand.detach(), v
            except Exception as err:  # pragma: no cover - defensive
                print(f"[optimizer] grid refinement failed; keeping "
                      f"grid argmax. Error: {err}")
        return best_x, best_v
    if cfg.USE_OPTIMIZE_ACQF:
        set_seed(seed)
        try:
            with torch.enable_grad():
                cand, val = optimize_acqf(
                    acq_function=acq,
                    bounds=ctx.standard_bounds,
                    q=1,
                    num_restarts=cfg.OPT_NUM_RESTARTS,
                    raw_samples=cfg.OPT_RAW_SAMPLES,
                    options={"batch_limit": cfg.OPT_BATCH_LIMIT,
                             "init_batch_limit": _init_batch_limit(cfg),
                                 "sample_around_best": bool(getattr(cfg, "OPT_SAMPLE_AROUND_BEST", False)),
                             "maxiter": cfg.OPT_MAXITER},
                )
            return cand.detach(), float(
                val.detach().cpu().reshape(-1)[0].item()
            )
        except Exception as err:  # pragma: no cover - defensive fallback
            print(f"[optimizer] optimize_acqf failed; falling back to "
                  f"candidate-set search. Error: {err}")

    grid = make_candidate_set(ctx, cfg, seed)
    # Chunked, gradient-free scoring: the argmax selection needs no autograd
    # graph, and scoring the full set in one batch can exhaust memory for
    # acquisitions with large per-candidate perturbation expansions.
    chunk = max(int(cfg.OPT_BATCH_LIMIT), 1)
    vals_parts = []
    with torch.no_grad():
        for lo in range(0, grid.shape[0], chunk):
            vals_parts.append(acq(grid[lo:lo + chunk]).reshape(-1))
    vals = torch.cat(vals_parts)
    idx = torch.argmax(vals)
    return grid[idx].detach(), float(vals[idx].cpu().item())


def propose_greedy_batch(
    spec: MethodSpec,
    model,
    X_obs: torch.Tensor,
    ctx: ProblemContext,
    mcfg: Config,
    sampler_seed: int,
    acq_seed: int,
    opt_seed: int,
) -> Tuple[torch.Tensor, float]:
    """Select ``q = mcfg.BATCH_SIZE`` designs by exact sequential greedy.

    Each inner step rebuilds the acquisition with the pending batch points
    appended to the baseline (their outcomes marginalised by the posterior,
    exactly the NEHVI treatment of unobserved baseline designs) and solves
    the differentiable q = 1 problem.  Returns the ``q x d`` batch and the
    acquisition value of the final greedy step.
    """
    q = int(mcfg.BATCH_SIZE)
    pending: List[torch.Tensor] = []
    acq_value = float("nan")
    for j in range(q):
        X_baseline = (X_obs if not pending
                      else torch.cat([X_obs] + pending, dim=0))
        set_seed(sampler_seed + 17 * j)
        acq = spec.factory(
            model=model, X_baseline=X_baseline, ctx=ctx, cfg=mcfg,
            seed=acq_seed + 17 * j,
        )
        cand, acq_value = optimize_acquisition_q1(
            acq=acq, ctx=ctx, cfg=mcfg, seed=opt_seed + 17 * j,
        )
        # v2.9.7: a two-stage method (rmobo_iu_al) may move the maximiser of
        # its first-stage acquisition before it is evaluated.
        relocate = getattr(acq, "relocate", None)
        if callable(relocate):
            moved = relocate(cand.detach().reshape(1, -1))
            if getattr(acq, "last_relocated", False) and mcfg.VERBOSE_ITERATIONS:
                print(f"  [relocate] {cand.reshape(-1).tolist()} -> {moved.reshape(-1).tolist()}",
                      flush=True)
            cand = moved.reshape(cand.shape).detach()
        pending.append(cand)
        del acq
    return torch.cat(pending, dim=0), acq_value


# ---------------------------------------------------------------------------
# Constrained-data bookkeeping
# ---------------------------------------------------------------------------

def _evaluate_new(ctx: ProblemContext, X_new: torch.Tensor
                  ) -> Tuple[torch.Tensor, torch.Tensor,
                             torch.Tensor | None]:
    """(masked Y, raw Y, slack-or-None) for a batch of new designs."""
    Y_raw, slack = ctx.eval_problem_raw(X_new)
    if slack is None:
        return Y_raw, Y_raw, None
    feas = (slack >= 0).all(dim=-1)
    Y_masked = torch.where(
        feas.unsqueeze(-1), Y_raw, ctx.ref_point.to(Y_raw).expand_as(Y_raw)
    )
    return Y_masked, Y_raw, slack


def _validate_method_capabilities(spec: MethodSpec, ctx: ProblemContext,
                                  mcfg: Config) -> None:
    if mcfg.BATCH_SIZE > 1 and not spec.supports_batch:
        raise ValueError(
            f"Method {spec.name!r} does not support BATCH_SIZE > 1 "
            "(zeroth-order optimisers are one-ask-per-tell). Run it in a "
            "separate q = 1 config, or drop it from METHODS here.")
    if is_soft_constrained(ctx, mcfg) and not spec.constraint_aware \
            and not spec.is_model_free and spec.factory is not None:
        raise ValueError(
            f"Method {spec.name!r} is not supported under "
            "CONSTRAINT_HANDLING='feasibility_weighted' (risk-measure "
            "objectives are shape-incompatible with BoTorch constraint "
            "weighting; see acquisitions/feasibility.py). Supported: the "
            "rep_ehvi family, dir_rep_ei, qnehvi_nominal, qnparego_nominal, "
            "and model-free methods. Use CONSTRAINT_HANDLING='masking' to "
            "compare against the full method set.")


# ---------------------------------------------------------------------------
# One method x one seed
# ---------------------------------------------------------------------------

def run_one_method(
    method: str,
    init_seed: int,
    ctx: ProblemContext,
    cfg: Config,
    eval_directions: torch.Tensor,
    run_seed: int = 0,
) -> Dict[str, object]:
    """One BO trajectory of ``method``.

    ``init_seed`` selects the shared initial design (loaded from the shared
    initial-conditions archive, so all methods start from identical data and
    identical iteration-0 EHVR); ``run_seed`` indexes the algorithmic
    randomness only, enabling the two-level bias--variance protocol.
    """
    spec, mcfg = resolve_method(method, cfg)
    _validate_method_capabilities(spec, ctx, mcfg)
    X, Y = get_initial_data(ctx=ctx, cfg=mcfg, init_seed=init_seed)
    n_initial = int(X.shape[0])
    cache = DesignMeasureCache()

    # Feasibility-weighted protocol: recompute raw objectives and slacks for
    # the shared initial designs (deterministic problem evaluation, so the
    # archive stays canonical and the iteration-0 EHVR is unchanged).
    soft = is_soft_constrained(ctx, mcfg)
    if soft:
        Y_raw, slack = ctx.eval_problem_raw(X)
        ctx.slack_scale = compute_slack_scale(slack)
    else:
        Y_raw, slack = Y, None

    # Algorithmic-randomness key: run_seed perturbs every stochastic
    # component of the algorithm, but never the initial design or the
    # evaluation layer.
    akey = 1000 * init_seed + run_seed
    # Evaluation seeds depend only on the initial-design seed so that the
    # measure of a given design is identical across methods and run seeds.
    eval_base = 200_000 + 10_000 * init_seed

    optimizer = None
    if spec.is_ask_tell:
        optimizer = spec.ask_tell_factory(
            ctx=ctx, cfg=mcfg, seed=60_000 + akey
        )
        optimizer.initialize(X, Y)

    t0 = time.time()
    # NOTE: evaluation always uses the benchmark-level config (never the
    # method-resolved one), so the EHVR metric is identical for every method
    # regardless of per-method overrides -- a prerequisite for paired
    # comparisons and for the shared iteration-0 EHVR guarantee.
    initial_eval = evaluate_design_collection(
        X=X, ctx=ctx, cfg=cfg, eval_directions=eval_directions,
        seed=eval_base, cache=cache,
    )
    initial_evaluation_time = time.time() - t0

    ehvr_traj = [initial_eval["ehvr"]]
    ehvr_modes = [initial_eval["mode"]]
    rss_traj = [peak_rss_gb()]
    realized_mean_traj = [initial_eval.get("ehvr_realized_mean", float("nan"))]
    realized_cvar_traj = [initial_eval.get("ehvr_realized_cvar", float("nan"))]
    realized_var_traj = [initial_eval.get("ehvr_realized_var", float("nan"))]
    joint_mvar_traj = [initial_eval.get("ehvr_joint_mvar_hv", float("nan"))]
    union_mvar_traj = [initial_eval.get("ehvr_union_mvar_hv", float("nan"))]
    common_mean_traj = [initial_eval.get("ehvr_realized_mean_common", float("nan"))]
    common_cvar_traj = [initial_eval.get("ehvr_realized_cvar_common", float("nan"))]
    factor_mean_traj = [initial_eval.get("ehvr_realized_mean_factor", float("nan"))]
    factor_cvar_traj = [initial_eval.get("ehvr_realized_cvar_factor", float("nan"))]
    union_gap_traj = [initial_eval["union_hv_gap"]]
    violation_traj = [initial_eval["mean_contour_violation"]]
    active_reps_traj = [initial_eval["mean_active_representatives"]]

    candidate_traj: List[List[float]] = []
    acq_value_traj: List[float] = []
    algo_time_traj: List[float] = []
    eval_time_traj: List[float] = []

    label = f"{method} | init {init_seed} | run {run_seed}"

    # Resume an interrupted run from its last completed iteration.
    # Ask--tell optimizers carry opaque internal state and restart
    # from scratch instead.
    start_iter = 0
    if optimizer is None and getattr(mcfg, "ITER_CHECKPOINT", True):
        _st = load_run_state(cfg, method, init_seed, run_seed)
        if (_st is not None
                and int(_st.get("n_initial", -1)) == n_initial
                and int(_st.get("iteration", 0)) <= mcfg.ITERATIONS):
            X = _st["X"].to(**ctx.tkwargs)
            Y = _st["Y"].to(**ctx.tkwargs)
            if soft and _st.get("Y_raw") is not None:
                Y_raw = _st["Y_raw"].to(**ctx.tkwargs)
                slack = _st["slack"].to(**ctx.tkwargs)
                ctx.slack_scale = compute_slack_scale(slack)
            ehvr_traj = list(_st["ehvr_traj"])
            ehvr_modes = list(_st["ehvr_modes"])
            union_gap_traj = list(_st["union_gap_traj"])
            violation_traj = list(_st["violation_traj"])
            active_reps_traj = list(_st["active_reps_traj"])
            candidate_traj = [list(c) for c in _st["candidate_traj"]]
            acq_value_traj = list(_st["acq_value_traj"])
            algo_time_traj = list(_st["algo_time_traj"])
            eval_time_traj = list(_st["eval_time_traj"])
            # Older run states (v2.2.1) carry no memory trajectory; pad so
            # every trajectory in the record has the same length.
            rss_traj = list(_st.get("rss_traj") or [0.0] * len(ehvr_traj))
            realized_mean_traj = list(_st.get("realized_mean_traj")
                                      or [float("nan")] * len(ehvr_traj))
            realized_cvar_traj = list(_st.get("realized_cvar_traj")
                                      or [float("nan")] * len(ehvr_traj))
            realized_var_traj = list(_st.get("realized_var_traj") or [float("nan")] * len(ehvr_traj))
            joint_mvar_traj = list(_st.get("joint_mvar_traj") or [float("nan")] * len(ehvr_traj))
            union_mvar_traj = list(_st.get("union_mvar_traj") or [float("nan")] * len(ehvr_traj))
            common_mean_traj = list(_st.get("common_mean_traj") or [float("nan")] * len(ehvr_traj))
            common_cvar_traj = list(_st.get("common_cvar_traj") or [float("nan")] * len(ehvr_traj))
            # v2.9.8: the factor yardstick; states written before v2.9.8 carry none.
            factor_mean_traj = list(_st.get("factor_mean_traj") or [float("nan")] * len(ehvr_traj))
            factor_cvar_traj = list(_st.get("factor_cvar_traj") or [float("nan")] * len(ehvr_traj))
            initial_evaluation_time = float(
                _st.get("initial_evaluation_time",
                        initial_evaluation_time))
            start_iter = int(_st["iteration"])
            print(f"  [{label}] resumed from iteration "
                  f"{start_iter}/{mcfg.ITERATIONS}", flush=True)

    for iteration in range(start_iter, mcfg.ITERATIONS):
        iter_start = time.time()
        algo_start = time.time()

        if optimizer is not None:
            candidate = optimizer.ask(iteration).to(**ctx.tkwargs)
            acq_value = float("nan")
        elif spec.is_model_free:
            candidate = baselines.random_candidate(
                ctx=ctx, cfg=mcfg, seed=70_000 + 100 * akey + iteration,
                q=mcfg.BATCH_SIZE,
            )
            acq_value = float("nan")
        else:
            if mcfg.VERBOSE_ITERATIONS:
                print(f"  [{label} | iter {iteration + 1}/"
                      f"{mcfg.ITERATIONS}] fitting GP...", flush=True)
            train_y = (torch.cat([Y_raw, slack], dim=-1) if soft else Y)
            if soft:
                ctx.slack_scale = compute_slack_scale(slack)
            model = build_and_fit_model(
                train_x=X, train_y=train_y, ctx=ctx, cfg=mcfg,
                model_kind=spec.model_kind, seed=akey, iteration=iteration,
            )
            if mcfg.VERBOSE_ITERATIONS:
                print(f"  [{label} | iter {iteration + 1}/"
                      f"{mcfg.ITERATIONS}] optimizing acquisition"
                      + (f" (q={mcfg.BATCH_SIZE}, sequential greedy)"
                         if mcfg.BATCH_SIZE > 1 else "")
                      + "...", flush=True)
            acq_seed = (60_000 if spec.name.startswith(("rep_ehvi",
                                                        "dir_rep"))
                        else 50_000) + 100 * akey + iteration
            candidate, acq_value = propose_greedy_batch(
                spec=spec, model=model, X_obs=X, ctx=ctx, mcfg=mcfg,
                sampler_seed=40_000 + 100 * akey + iteration,
                acq_seed=acq_seed,
                opt_seed=70_000 + 100 * akey + iteration,
            )
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        candidate_traj.append(
            candidate.detach().cpu().numpy().ravel().tolist()
        )
        acq_value_traj.append(acq_value)

        new_y, new_raw, new_slack = _evaluate_new(ctx, candidate)
        X = torch.cat([X, candidate], dim=0)
        Y = torch.cat([Y, new_y], dim=0)
        if soft:
            Y_raw = torch.cat([Y_raw, new_raw], dim=0)
            slack = torch.cat([slack, new_slack], dim=0)
        if optimizer is not None:
            optimizer.tell(candidate, new_y)
        algo_time_traj.append(time.time() - algo_start)

        if mcfg.VERBOSE_ITERATIONS:
            print(f"  [{label} | iter {iteration + 1}/"
                  f"{mcfg.ITERATIONS}] evaluating EHVR...", flush=True)
        ev_start = time.time()
        ev = evaluate_design_collection(
            X=X, ctx=ctx, cfg=cfg, eval_directions=eval_directions,
            seed=eval_base, cache=cache,
        )
        eval_time_traj.append(time.time() - ev_start)

        ehvr_traj.append(ev["ehvr"])
        ehvr_modes.append(ev["mode"])
        union_gap_traj.append(ev["union_hv_gap"])
        violation_traj.append(ev["mean_contour_violation"])
        active_reps_traj.append(ev["mean_active_representatives"])
        rss_traj.append(peak_rss_gb())
        realized_mean_traj.append(ev.get("ehvr_realized_mean", float("nan")))
        realized_cvar_traj.append(ev.get("ehvr_realized_cvar", float("nan")))
        realized_var_traj.append(ev.get("ehvr_realized_var", float("nan")))
        joint_mvar_traj.append(ev.get("ehvr_joint_mvar_hv", float("nan")))
        union_mvar_traj.append(ev.get("ehvr_union_mvar_hv", float("nan")))
        common_mean_traj.append(ev.get("ehvr_realized_mean_common", float("nan")))
        common_cvar_traj.append(ev.get("ehvr_realized_cvar_common", float("nan")))
        factor_mean_traj.append(ev.get("ehvr_realized_mean_factor", float("nan")))
        factor_cvar_traj.append(ev.get("ehvr_realized_cvar_factor", float("nan")))
        if getattr(mcfg, "LOG_PEAK_MEMORY", True) and (
                mcfg.VERBOSE_ITERATIONS or iteration in (0, 1, 3, 7, 15, 31)
                or iteration + 1 == mcfg.ITERATIONS):
            print(f"  [{label} | iter {iteration + 1}/{mcfg.ITERATIONS}] "
                  f"ehvr={ev['ehvr']:.4f} peak_rss={rss_traj[-1]:.2f}GiB "
                  f"n_obs={int(X.shape[0])}", flush=True)

        if optimizer is None and getattr(mcfg, "ITER_CHECKPOINT",
                                         True):
            save_run_state(cfg, method, init_seed, run_seed, {
                "iteration": iteration + 1,
                "n_initial": n_initial,
                "X": X.detach().cpu(),
                "Y": Y.detach().cpu(),
                "Y_raw": (Y_raw.detach().cpu() if soft else None),
                "slack": (slack.detach().cpu() if soft else None),
                "ehvr_traj": list(ehvr_traj),
                "ehvr_modes": list(ehvr_modes),
                "union_gap_traj": list(union_gap_traj),
                "violation_traj": list(violation_traj),
                "active_reps_traj": list(active_reps_traj),
                "candidate_traj": [list(c) for c in candidate_traj],
                "acq_value_traj": list(acq_value_traj),
                "algo_time_traj": list(algo_time_traj),
                "eval_time_traj": list(eval_time_traj),
                "rss_traj": list(rss_traj),
                "realized_mean_traj": list(realized_mean_traj),
                "realized_cvar_traj": list(realized_cvar_traj),
                "realized_var_traj": list(realized_var_traj),
                "joint_mvar_traj": list(joint_mvar_traj),
                "union_mvar_traj": list(union_mvar_traj),
                "common_mean_traj": list(common_mean_traj),
                "common_cvar_traj": list(common_cvar_traj),
                "factor_mean_traj": list(factor_mean_traj),
                "factor_cvar_traj": list(factor_cvar_traj),
                "initial_evaluation_time": initial_evaluation_time,
            })

        if mcfg.VERBOSE_ITERATIONS:
            print(
                f"  [{label} | iter {iteration + 1}/"
                f"{mcfg.ITERATIONS}] EHVR={ev['ehvr']:.4f} | "
                f"mode={ev['mode']} | "
                f"paths={ev['n_paths_used']}/{ev['total_paths']} | "
                f"union_gap={ev['union_hv_gap']:.4f} | "
                f"active_reps={ev['mean_active_representatives']:.2f} | "
                f"algo={algo_time_traj[-1]:.1f}s | "
                f"eval={eval_time_traj[-1]:.1f}s | "
                f"iter={time.time() - iter_start:.1f}s",
                flush=True,
            )

    result: Dict[str, object] = {
        "method": method,
        # v2.9.8: the code version that produced the record; records written before
        # v2.9.8 carry none. scripts/build_rescored_results.py uses it to decide which
        # evaluator must reproduce the stored values.
        "prmobo_version": PRMOBO_VERSION,
        "seed": 1000 * init_seed + run_seed,
        "init_seed": int(init_seed),
        "run_seed": int(run_seed),
        "batch_size": int(mcfg.BATCH_SIZE),
        "constraint_handling": str(mcfg.CONSTRAINT_HANDLING
                                   if ctx.is_constrained else "n/a"),
        "X_final": X.detach().cpu(),
        "Y_final": Y.detach().cpu(),
        "candidate_trajectory": candidate_traj,
        "acquisition_trajectory": acq_value_traj,
        "ehvr_trajectory": ehvr_traj,
        "ehvr_modes": ehvr_modes,
        "peak_rss_trajectory": rss_traj,
        "ehvr_realized_mean_trajectory": realized_mean_traj,
        "ehvr_realized_cvar_trajectory": realized_cvar_traj,
        "final_ehvr_realized_mean": realized_mean_traj[-1],
        "final_ehvr_realized_cvar": realized_cvar_traj[-1],
        "ehvr_realized_var_trajectory": realized_var_traj,
        "ehvr_joint_mvar_hv_trajectory": joint_mvar_traj,
        "final_ehvr_realized_var": realized_var_traj[-1],
        "final_ehvr_joint_mvar_hv": joint_mvar_traj[-1],
        "ehvr_union_mvar_hv_trajectory": union_mvar_traj,
        "final_ehvr_union_mvar_hv": union_mvar_traj[-1],
        "ehvr_realized_mean_common_trajectory": common_mean_traj,
        "ehvr_realized_cvar_common_trajectory": common_cvar_traj,
        "final_ehvr_realized_mean_common": common_mean_traj[-1],
        "final_ehvr_realized_cvar_common": common_cvar_traj[-1],
        "ehvr_realized_mean_factor_trajectory": factor_mean_traj,
        "ehvr_realized_cvar_factor_trajectory": factor_cvar_traj,
        "final_ehvr_realized_mean_factor": factor_mean_traj[-1],
        "final_ehvr_realized_cvar_factor": factor_cvar_traj[-1],
        "union_hv_gap_trajectory": union_gap_traj,
        "contour_violation_trajectory": violation_traj,
        "active_representatives_trajectory": active_reps_traj,
        "initial_evaluation_time": initial_evaluation_time,
        "algorithm_time_trajectory": algo_time_traj,
        "evaluation_time_trajectory": eval_time_traj,
        "total_algorithm_time": float(sum(algo_time_traj)),
        "total_evaluation_time": float(
            initial_evaluation_time + sum(eval_time_traj)
        ),
        "wallclock_total_method_time": float(
            initial_evaluation_time + sum(algo_time_traj)
            + sum(eval_time_traj)
        ),
        "initial_ehvr": ehvr_traj[0],
        "final_ehvr": ehvr_traj[-1],
        "ehvr_gain": ehvr_traj[-1] - ehvr_traj[0],
        "final_union_hv_gap": union_gap_traj[-1],
    }
    if soft:
        result["Y_raw_final"] = Y_raw.detach().cpu()
        result["slack_final"] = slack.detach().cpu()
    clear_run_state(cfg, method, init_seed, run_seed)
    return result


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def output_dir(cfg: Config) -> Path:
    base = Path(cfg.OUTPUT_DIR).expanduser()
    if not base.is_absolute():
        base = Path.cwd() / base
    out = base / cfg.CONFIG_NAME
    out.mkdir(parents=True, exist_ok=True)
    return out


def _checkpoint_path(cfg: Config) -> Path:
    return output_dir(cfg) / "results_checkpoint.pkl"


def save_results_checkpoint(results: Sequence[Dict[str, object]],
                            cfg: Config) -> None:
    if not cfg.CHECKPOINT_RESULTS:
        return
    # Atomic write (tmp + rename): a job killed mid-write, or a polling
    # reader such as analyze_results.py, never sees a truncated pickle.
    path = _checkpoint_path(cfg)
    tmp = path.with_suffix(".pkl.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(list(results), fh)
    os.replace(tmp, path)


def load_results_checkpoint(cfg: Config) -> List[Dict[str, object]]:
    path = _checkpoint_path(cfg)
    if not (cfg.RESUME_COMPLETED and path.exists()):
        return []
    try:
        with open(path, "rb") as fh:
            return list(pickle.load(fh))
    except Exception:
        return []


def _runstate_path(cfg: Config, method: str, init_seed: int,
                   run_seed: int) -> Path:
    return (output_dir(cfg)
            / f"runstate_{method}_i{init_seed}_r{run_seed}.pkl")


def save_run_state(cfg: Config, method: str, init_seed: int,
                   run_seed: int, state: Dict[str, object]) -> None:
    """Atomic per-iteration checkpoint of an in-progress run."""
    if not getattr(cfg, "ITER_CHECKPOINT", True):
        return
    path = _runstate_path(cfg, method, init_seed, run_seed)
    tmp = path.with_suffix(".pkl.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(state, fh)
    os.replace(tmp, path)


def load_run_state(cfg: Config, method: str, init_seed: int,
                   run_seed: int):
    path = _runstate_path(cfg, method, init_seed, run_seed)
    if not (getattr(cfg, "ITER_CHECKPOINT", True) and path.exists()):
        return None
    try:
        with open(path, "rb") as fh:
            return pickle.load(fh)
    except Exception:  # pragma: no cover - corrupt/partial state
        return None


def clear_run_state(cfg: Config, method: str, init_seed: int,
                    run_seed: int) -> None:
    try:
        _runstate_path(cfg, method, init_seed, run_seed).unlink()
    except FileNotFoundError:
        pass


def write_metric_health(results: Sequence[Dict[str, object]], cfg: Config,
                        out: Path) -> Dict[str, object]:
    """Record whether the EHVR metric is informative, and say so loudly.

    A reference point that no attainable outcome dominates yields EHVR = 0 for
    every method and every seed.  The run still completes and every summary
    file is still written, which is how the v2.2.1 campaign produced nine
    families of perfectly formatted zeros.  This writes ``metric_health.json``
    next to the summaries and prints a banner when the metric is degenerate.
    """
    finals = [float(r.get("final_ehvr", 0.0)) for r in results]
    inits = [float(r.get("initial_ehvr", 0.0)) for r in results]
    n_nonzero = sum(1 for v in finals if abs(v) > 0.0)
    health = {
        "n_runs": len(results),
        "n_nonzero_final_ehvr": n_nonzero,
        "n_nonzero_initial_ehvr": sum(1 for v in inits if abs(v) > 0.0),
        "reference_point": list(getattr(cfg, "RESOLVED_REFERENCE_POINT", [])
                                or []),
        "reference_point_source": str(
            getattr(cfg, "RESOLVED_REFERENCE_POINT_SOURCE", "unset")),
        "reference_point_mode": str(
            getattr(cfg, "REFERENCE_POINT_MODE", "config")),
        "degenerate": bool(results) and n_nonzero == 0,
    }
    try:
        with open(out / "metric_health.json", "w") as fh:
            json.dump(health, fh, indent=2)
    except Exception as err:  # pragma: no cover - advisory only
        print(f"[metric-health] could not write metric_health.json: {err!r}")

    if health["degenerate"]:
        print("\n" + "!" * 72)
        print("DEGENERATE METRIC: every run finished with EHVR = 0.")
        print(f"  reference point : {health['reference_point']} "
              f"({health['reference_point_source']})")
        print("  Nothing attainable dominates it, so all methods tie at zero.")
        print("  Fix: set REFERENCE_POINT_MODE='auto' in the config, then")
        print("       python scripts/recompute_metrics.py <config stem>")
        print("       -- this repairs the metric from the stored designs")
        print("          without re-running any Bayesian optimisation.")
        print("!" * 72 + "\n", flush=True)
    return health


def _completed_keys(results: Sequence[Dict[str, object]]):
    return {
        (int(r.get("init_seed", r["seed"])), int(r.get("run_seed", 0)),
         str(r["method"]))
        for r in results
    }


# ---------------------------------------------------------------------------
# Full benchmark
# ---------------------------------------------------------------------------

def run_benchmark(cfg: Config) -> List[Dict[str, object]]:
    start = time.time()
    ctx = build_context(cfg)
    out = output_dir(cfg)

    if cfg.CONSTRAINT_HANDLING == "feasibility_weighted" \
            and not ctx.is_constrained:
        print("[config] CONSTRAINT_HANDLING='feasibility_weighted' on an "
              "unconstrained problem: no-op, proceeding as unconstrained.")

    with open(out / "resolved_config.json", "w") as fh:
        json.dump(config_as_json(cfg), fh, indent=2, default=str)

    eval_directions = sobol_dirichlet_stick_breaking(
        n=cfg.N_REPRESENTATIVES, m=ctx.M, simplex_eps=cfg.SIMPLEX_EPS,
        seed=12_345, dtype=cfg.DTYPE, device=ctx.device,
    )

    results = load_results_checkpoint(cfg)
    completed = _completed_keys(results)

    n_init = cfg.N_INIT_SEEDS if cfg.N_INIT_SEEDS is not None else cfg.N_SEEDS
    n_run = cfg.N_RUN_SEEDS if cfg.N_INIT_SEEDS is not None else 1

    for local_init in range(n_init):
        init_seed = cfg.SEED_OFFSET + local_init
        for local_run in range(n_run):
            run_seed = cfg.RUN_SEED_OFFSET + local_run
            tag = (f"init seed {init_seed} ({local_init + 1}/{n_init})"
                   + (f", run seed {run_seed} ({local_run + 1}/{n_run})"
                      if n_run > 1 or cfg.RUN_SEED_OFFSET else ""))
            print(f"\n=== {tag} ===")
            for method in cfg.METHODS:
                if (init_seed, run_seed, method) in completed:
                    print(f"Running method: {method} -- already completed; "
                          "skipping.", flush=True)
                    continue
                print(f"Running method: {method}", flush=True)
                m_start = time.time()
                try:
                    result = run_one_method(
                        method=method, init_seed=init_seed, run_seed=run_seed,
                        ctx=ctx, cfg=cfg, eval_directions=eval_directions,
                    )
                except (MemoryError, RuntimeError, ValueError) as err:
                    print(f"  METHOD FAILED: {method} (init {init_seed}, "
                          f"run {run_seed}): {err!r} -- continuing.",
                          flush=True)
                    continue
                results.append(result)
                completed.add((init_seed, run_seed, method))
                save_results_checkpoint(results, cfg)
                mem = (f", peak_rss={peak_rss_gb():.2f}GiB"
                       if getattr(cfg, "LOG_PEAK_MEMORY", True) else "")
                print(
                    f"  Final EHVR: {result['final_ehvr']:.4f}, "
                    f"Gain: {result['ehvr_gain']:.4f}, "
                    f"algorithm_time="
                    f"{result['total_algorithm_time']:.1f}s, "
                    f"evaluation_time="
                    f"{result['total_evaluation_time']:.1f}s, "
                    f"wallclock={time.time() - m_start:.1f}s{mem}",
                    flush=True,
                )

    write_trajectory_csv(results, cfg)
    write_final_summary_csv(results, cfg)
    write_aggregate_summary_csv(results, cfg)
    print_aggregate_console_summary(results)

    methods_run = {str(r["method"]) for r in results}
    if cfg.BASELINE_METHOD in methods_run and len(methods_run) >= 2:
        analysis = compute_statistical_analysis(results, cfg)
        write_statistical_analysis_csvs(analysis, cfg)
        print_statistical_analysis(analysis)
    else:
        print("\nPaired statistical comparison skipped: baseline "
              f"{cfg.BASELINE_METHOD!r} and at least one other method are "
              "required.")

    if cfg.N_INIT_SEEDS is not None and cfg.N_RUN_SEEDS > 1:
        bv = bias_variance_analysis(results, cfg)
        write_bias_variance_csvs(bv, cfg)
        print_bias_variance(bv)

    write_metric_health(results, cfg, out)

    print(f"\nOutputs written to: {out.resolve()}")
    if getattr(cfg, "LOG_PEAK_MEMORY", True):
        print(f"Peak RSS: {peak_rss_gb():.2f} GiB")
    print(f"Total runtime: {time.time() - start:.1f}s")
    return results
