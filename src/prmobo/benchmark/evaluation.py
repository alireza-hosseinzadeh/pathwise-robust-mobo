"""Offline EHVR evaluation of a design collection.

Per design, exact perturbed outcomes are drawn and reduced to a representative
measure -- either by the same smooth-contour construction used inside the
acquisition (``EVAL_CONTOUR_METHOD = "plain"``) or by the high-fidelity SMC
sampler of Algorithm 2 (``"smc"``).  The collection's path-averaged robust
hypervolume (EHVR) is then computed by exact path enumeration or path Monte
Carlo with unique-front aggregation, together with the union-hypervolume
over-crediting diagnostic (D7).

Because the exact-outcome measure of a design is a deterministic function of
the design and its seed, measures are memoised across iterations
(``EVAL_CACHE_DESIGN_MEASURES``): iteration ``t`` reuses the ``t-1`` measures
already computed and adds only the newest design, turning the per-run
evaluation cost from quadratic to linear in the number of iterations.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch

from ..config import Config
from ..contours.representatives import build_representative_measure
from ..contours.smc import smc_contour_representatives
from ..contours.sparse import prune_representative_measure
from ..hv.paths import exact_or_mc_ehvr, union_hypervolume
from ..problems import ProblemContext


class DesignMeasureCache:
    """Memoised per-design representative measures for evaluation."""

    def __init__(self) -> None:
        self._store: Dict[Tuple[int, bytes], Dict[str, object]] = {}

    def clear(self) -> None:
        self._store.clear()

    def get_or_build(
        self,
        design_index: int,
        x: torch.Tensor,
        ctx: ProblemContext,
        cfg: Config,
        eval_directions: torch.Tensor,
        seed: int,
    ) -> Dict[str, object]:
        key = (design_index, x.detach().cpu().numpy().tobytes())
        if cfg.EVAL_CACHE_DESIGN_MEASURES and key in self._store:
            return self._store[key]
        entry = _build_design_measure(
            x=x, ctx=ctx, cfg=cfg, eval_directions=eval_directions, seed=seed
        )
        if cfg.EVAL_CACHE_DESIGN_MEASURES:
            self._store[key] = entry
        return entry


def _build_design_measure(
    x: torch.Tensor,
    ctx: ProblemContext,
    cfg: Config,
    eval_directions: torch.Tensor,
    seed: int,
) -> Dict[str, object]:
    if cfg.EVAL_CONTOUR_METHOD == "smc":
        out = smc_contour_representatives(x=x, ctx=ctx, cfg=cfg, seed=seed)
        return {
            "reps": out["reps"],
            "weights": out["weights"],
            "contour_violation": out["mean_contour_violation"],
            "n_active": out["n_active"],
            "smc_ess": out["ess_trace"],
            "smc_acceptance": out["acceptance_trace"],
        }

    Y = ctx.exact_noisy_outcomes(x=x, n_noise=cfg.EVAL_NOISE_SAMPLES,
                                 seed=seed)
    use_radr = (cfg.RADR_USE_FOR_EVAL
                and cfg.REPRESENTATIVE_DIRECTION_MODE == "radr")
    eval_cfg = cfg if use_radr else cfg.with_overrides(
        {"REPRESENTATIVE_DIRECTION_MODE": "fixed"}
    )
    rep_info = build_representative_measure(
        Y=Y.unsqueeze(0),
        cfg=eval_cfg,
        alpha=ctx.alpha,
        differentiable=False,
        directions=None if use_radr else eval_directions,
    )
    reps = rep_info["reps"].squeeze(0).detach()
    weights = rep_info["weights"].squeeze(0).detach()
    active = rep_info.get("active_mask", None)
    if active is not None:
        active = active.squeeze(0).detach()
    reps, weights = prune_representative_measure(
        reps=reps, weights=weights, active_mask=active, cfg=cfg
    )
    return {
        "reps": reps,
        "weights": weights,
        "contour_violation": float(
            rep_info["contour_violation"].mean().detach().cpu().item()
        ),
        "n_active": int(reps.shape[0]),
    }


def evaluate_design_collection(
    X: torch.Tensor,
    ctx: ProblemContext,
    cfg: Config,
    eval_directions: torch.Tensor,
    seed: int,
    cache: DesignMeasureCache | None = None,
) -> Dict[str, object]:
    """EHVR (+ union-HV gap and diagnostics) of the evaluated designs."""
    reps_by_design: List[torch.Tensor] = []
    weights_by_design: List[torch.Tensor] = []
    violations: List[float] = []
    n_active: List[int] = []

    for i in range(X.shape[0]):
        design_seed = seed + 1000 * i
        if cache is not None:
            entry = cache.get_or_build(
                design_index=i, x=X[i], ctx=ctx, cfg=cfg,
                eval_directions=eval_directions, seed=design_seed,
            )
        else:
            entry = _build_design_measure(
                x=X[i], ctx=ctx, cfg=cfg,
                eval_directions=eval_directions, seed=design_seed,
            )
        reps_by_design.append(entry["reps"])
        weights_by_design.append(entry["weights"])
        violations.append(entry["contour_violation"])
        n_active.append(entry["n_active"])

    result = exact_or_mc_ehvr(
        reps_by_design=reps_by_design,
        weights_by_design=weights_by_design,
        ref_point=ctx.ref_point,
        mc_paths=cfg.EHVR_PATH_SAMPLES,
        exact_enum_threshold=cfg.EHVR_EXACT_ENUM_THRESHOLD,
        seed=seed + 99_999,
    )

    if cfg.UNION_HV_DIAGNOSTIC:
        uhv = union_hypervolume(reps_by_design, ctx.ref_point)
        result["union_hv"] = uhv
        result["union_hv_gap"] = uhv - result["ehvr"]
    else:
        result["union_hv"] = float("nan")
        result["union_hv_gap"] = float("nan")

    result["mean_contour_violation"] = float(np.mean(violations))
    result["mean_active_representatives"] = float(np.mean(n_active))
    result["active_representative_counts"] = n_active
    result["reps_by_design"] = reps_by_design
    result["weights_by_design"] = weights_by_design
    if cfg.EVAL_RISK_NEUTRAL:
        rn = risk_neutral_ehvr(X=X, ctx=ctx, cfg=cfg, seed=seed)
        result["ehvr_risk_neutral"] = rn["ehvr_risk_neutral"]
        result["price_of_robustness"] = (
            rn["ehvr_risk_neutral"] - result["ehvr"])
    return result


def risk_neutral_ehvr(
    X: torch.Tensor,
    ctx: ProblemContext,
    cfg: Config,
    seed: int,
) -> Dict[str, float]:
    """(D8) Risk-neutral counterpart of EHVR.

    Representatives are uniform subsamples of the exact outcome law itself
    (``EVAL_RISK_NEUTRAL_REPS`` per design, uniform weights), the case in
    which the path form of EHVR coincides with its direct definition.  The
    difference to the alpha-level value is the price of robustness.
    """
    L = max(1, int(cfg.EVAL_RISK_NEUTRAL_REPS))
    reps_by, w_by = [], []
    for i in range(X.shape[0]):
        Y = ctx.exact_noisy_outcomes(
            x=X[i], n_noise=cfg.EVAL_NOISE_SAMPLES, seed=seed + 1000 * i
        ).detach()
        g = torch.Generator()
        g.manual_seed(seed + 7000 + 131 * i)
        take = min(L, int(Y.shape[0]))
        idx = torch.randperm(int(Y.shape[0]), generator=g)[:take]
        reps_by.append(Y[idx])
        w_by.append(torch.full((take,), 1.0 / take, dtype=Y.dtype,
                               device=Y.device))
    out = exact_or_mc_ehvr(
        reps_by_design=reps_by, weights_by_design=w_by,
        ref_point=ctx.ref_point, mc_paths=cfg.EHVR_PATH_SAMPLES,
        exact_enum_threshold=cfg.EHVR_EXACT_ENUM_THRESHOLD,
        seed=seed + 77_777,
    )
    return {"ehvr_risk_neutral": float(out["ehvr"])}


def posterior_measure_intervals(
    model,
    X: torch.Tensor,
    ctx: ProblemContext,
    cfg: Config,
    eval_directions: torch.Tensor,
    seed: int,
    n_draws: int | None = None,
) -> Dict[str, float]:
    """Posterior credibility interval for surrogate-quoted EHVR (Sec. 9).

    Draws ``n_draws`` joint GP posterior outcome clouds at the perturbed
    evaluated designs, reduces each draw with the acquisition-matched
    constructor run non-differentiably, computes EHVR per draw, and returns
    the posterior mean, standard deviation, and central 90% interval.
    Surrogate-based numbers are reported next to this interval, never bare.
    """
    n = max(2, int(n_draws or cfg.EVAL_POSTERIOR_INTERVAL_DRAWS))
    n_w = max(8, int(cfg.EVAL_NOISE_SAMPLES) // 8)
    fixed_cfg = cfg.with_overrides(
        {"REPRESENTATIVE_DIRECTION_MODE": "fixed"})
    vals: List[float] = []
    with torch.no_grad():
        clouds = []
        for i in range(X.shape[0]):
            x = X[i].unsqueeze(0)
            perturbations = ctx.get_perturbations(
                n_w=n_w, seed=seed + 500 + 97 * i)
            noise = (perturbations(x).squeeze(0)
                     if callable(perturbations)
                     else perturbations.to(x))
            Xp = x.expand(n_w, -1) + noise
            post = model.posterior(Xp)
            draws = post.rsample(torch.Size([n]))  # (n, n_w, M)
            clouds.append(draws.reshape(n, n_w, -1))
        for d in range(n):
            reps_by, w_by = [], []
            for i in range(X.shape[0]):
                Yd = clouds[i][d]
                info = build_representative_measure(
                    Y=Yd.unsqueeze(0), cfg=fixed_cfg, alpha=ctx.alpha,
                    differentiable=False, directions=eval_directions,
                )
                r = info["reps"].squeeze(0).detach()
                w = info["weights"].squeeze(0).detach()
                a = info.get("active_mask", None)
                if a is not None:
                    a = a.squeeze(0).detach()
                r, w = prune_representative_measure(
                    reps=r, weights=w, active_mask=a, cfg=cfg)
                reps_by.append(r)
                w_by.append(w)
            out = exact_or_mc_ehvr(
                reps_by_design=reps_by, weights_by_design=w_by,
                ref_point=ctx.ref_point, mc_paths=cfg.EHVR_PATH_SAMPLES,
                exact_enum_threshold=cfg.EHVR_EXACT_ENUM_THRESHOLD,
                seed=seed + 40_000 + d,
            )
            vals.append(float(out["ehvr"]))
    t = torch.tensor(vals, dtype=torch.double)
    lo = torch.quantile(t, 0.05).item()
    hi = torch.quantile(t, 0.95).item()
    return {
        "posterior_mean": float(t.mean()),
        "posterior_sd": float(t.std(unbiased=True)) if n > 1 else 0.0,
        "ci90_low": lo,
        "ci90_high": hi,
        "n_draws": n,
    }
