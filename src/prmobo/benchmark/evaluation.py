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

import math
import warnings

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
    if getattr(cfg, "EVAL_REALIZED_RISK", False):
        result.update(realized_front_risk(X=X, ctx=ctx, cfg=cfg, seed=seed))
    else:
        result["ehvr_realized_mean"] = float("nan")
        result["ehvr_realized_cvar"] = float("nan")
        result["ehvr_realized_var"] = float("nan")
        result["ehvr_joint_mvar_hv"] = float("nan")
        result["ehvr_union_mvar_hv"] = float("nan")
        result["ehvr_realized_mean_common"] = float("nan")
        result["ehvr_realized_cvar_common"] = float("nan")
        result["ehvr_realized_mean_factor"] = float("nan")
        result["ehvr_realized_cvar_factor"] = float("nan")
    return result


def realized_front_risk(
    X: torch.Tensor,
    ctx: ProblemContext,
    cfg: Config,
    seed: int,
) -> Dict[str, float]:
    """Risk measures of the realised-front hypervolume, from exact outcomes.

    Draw ``J = EVAL_REALIZED_DRAWS`` joint realisations: realisation ``j``
    implements every design at its ``j``-th exact perturbed outcome (the
    per-design draws are independent pseudo-random streams, v2.9.8, as in
    eq. ehvr-direct), takes the nondominated set of the resulting ``n``
    outcome vectors and its exact hypervolume.  Returned are the mean over realisations (the direct
    path-averaged robust hypervolume) and the lower-tail CVaR at level
    ``ALPHA`` (the mean of the worst ``1 - alpha`` fraction).  Infeasible
    outcomes are masked to the reference point by ``exact_noisy_outcomes``.
    """
    from ..hv.hypervolume import hypervolume_general

    J = max(2, int(cfg.EVAL_REALIZED_DRAWS))
    n = int(X.shape[0])
    if n == 0:
        return {"ehvr_realized_mean": 0.0, "ehvr_realized_cvar": 0.0, "ehvr_realized_var": 0.0,
                "ehvr_joint_mvar_hv": 0.0, "ehvr_union_mvar_hv": 0.0,
                "ehvr_realized_mean_common": 0.0, "ehvr_realized_cvar_common": 0.0,
                "ehvr_realized_mean_factor": 0.0, "ehvr_realized_cvar_factor": 0.0}
    outcomes = []
    for i in range(n):
        # v2.9.8: pseudo-random draws, one stream per design. Up to v2.9.7 design i
        # took the scrambled Sobol sequence of seed + 1000 i, and such sequences are
        # strongly correlated draw for draw across seeds (|rho| about 0.6 to 0.7 per
        # coordinate, random sign), so the "independent" yardstick was a mixed coupling.
        Y = ctx.exact_noisy_outcomes(
            x=X[i], n_noise=J, seed=seed + 1000 * i, base="pseudo",
        ).detach()
        outcomes.append(Y[:J])
    Yall = torch.stack(outcomes, dim=1)                  # J x n x M
    hv = torch.tensor([hypervolume_general(Yall[j], ctx.ref_point)
                       for j in range(int(Yall.shape[0]))],
                      dtype=Yall.dtype)
    from ..hv.scalarization import cvar_lower as _cvar, var_lower as _var
    out = {"ehvr_realized_mean": float(hv.mean()),
           "ehvr_realized_cvar": float(_cvar(hv, float(ctx.alpha), dim=0)),
           "ehvr_realized_var": float(_var(hv, float(ctx.alpha), dim=0))}
    if bool(getattr(cfg, "EVAL_REALIZED_COMMON", True)):
        # Common-shock model: realisation j applies the SAME draw to every
        # design. exact_noisy_outcomes with one seed gives design i its j-th
        # draw; using seed 0 for all designs makes the j-th draw shared.
        common = torch.stack([ctx.exact_noisy_outcomes(x=X[i], n_noise=J, seed=seed).detach()[:J]
                              for i in range(n)], dim=1)                          # J x n x M
        hv_c = torch.tensor([hypervolume_general(common[j], ctx.ref_point) for j in range(J)],
                            dtype=common.dtype)
        out["ehvr_realized_mean_common"] = float(hv_c.mean())
        out["ehvr_realized_cvar_common"] = float(_cvar(hv_c, float(ctx.alpha), dim=0))
    share = getattr(cfg, "EVAL_FACTOR_SHARE", None)
    if share is not None:
        # The shared-factor model (v2.9.8): realisation j mixes the shared draw of
        # ``seed`` with design i's own draw of ``seed + 1000 i``, the draws of the
        # two yardsticks above, so share 0 and 1 reproduce them draw for draw.
        fac = torch.stack([ctx.exact_noisy_outcomes_factor(x=X[i], n_noise=J, seed_shared=seed,
                                                           seed_own=seed + 1000 * i, share=float(share)).detach()[:J]
                           for i in range(n)], dim=1)                             # J x n x M
        hv_f = torch.tensor([hypervolume_general(fac[j], ctx.ref_point) for j in range(J)], dtype=fac.dtype)
        out["ehvr_realized_mean_factor"] = float(hv_f.mean())
        out["ehvr_realized_cvar_factor"] = float(_cvar(hv_f, float(ctx.alpha), dim=0))
    # Hypervolume of the MVaR set of the realised front (the joint, realisable
    # MVaR): c_M E_w[ VaR_alpha( max_i s_w(y_i)^M ) ] by the radial theorem.
    try:
        from ..hv.scalarization import c_M, hv_scalarize, sample_directions, var_lower
        L = int(getattr(cfg, "EVAL_MVAR_DIRECTIONS", 256))
        W = sample_directions(L, int(ctx.M), seed=seed + 11, dtype=Yall.dtype, device=Yall.device)
        ref = ctx.ref_point.to(Yall)
        # v2.11.0 (EVAL_MVAR_NORMALIZE): rescale y - r by s_m, the largest realised value
        # above r in objective m. Both yardsticks are hypervolumes of sets that map onto
        # each other under the rescaling, so they scale by prod_m s_m exactly; only the
        # Monte Carlo error of the direction average changes.
        Yr, refr, vol = Yall, ref, 1.0
        if bool(getattr(cfg, "EVAL_MVAR_NORMALIZE", False)):
            s = Yall.reshape(-1, Yall.shape[-1]).max(dim=0).values - ref
            s = torch.where(s > 0, s, torch.ones_like(s))
            Yr, refr, vol = (Yall - ref) / s, torch.zeros_like(ref), float(s.prod())
        Smax = hv_scalarize(Yr, refr, W).max(dim=1).values                              # J x L
        out["ehvr_joint_mvar_hv"] = vol * float(c_M(int(ctx.M)) * var_lower(Smax, float(ctx.alpha), dim=0).mean())
        # The yardstick of Daulton et al. (2022): hypervolume of the UNION of the
        # per-design MVaR sets. Exact construction for M = 2; the radial identity
        # (c_M E_w[max_i VaR_alpha(s_w(y_i)^M)]) for any M.
        if int(ctx.M) == 2:
            out["ehvr_union_mvar_hv"] = union_mvar_hv_exact_2d(Yall, ref, float(ctx.alpha))
        else:
            Sd = hv_scalarize(Yr, refr, W)                                              # J x n x L
            out["ehvr_union_mvar_hv"] = vol * float(c_M(int(ctx.M)) * var_lower(Sd, float(ctx.alpha), dim=0).max(dim=0).values.mean())
    except Exception as err:  # noqa: BLE001
        # Recorded as NaN rather than aborting the run, but never silently:
        # the gate rejects NaN metric columns, and the warning names the cause.
        warnings.warn(f"MVaR-type metrics could not be computed: {err!r}", RuntimeWarning)
        out["ehvr_joint_mvar_hv"] = float("nan")
        out["ehvr_union_mvar_hv"] = float("nan")
    return out


def mvar_boundary_2d(Y: torch.Tensor, alpha: float) -> torch.Tensor:
    """Pareto boundary of the MVaR_alpha set of a 2-D sample ``Y`` (n x 2).

    ``z`` is in the set iff at least ``alpha * n`` sample points dominate it.
    Sort by y1 descending; for the j-th threshold the points with y1 >= z1
    are the first j, and z2 is the k-th largest y2 among them, k = ceil(alpha n).
    O(n^2 log k) with the prefix top-k below; ``n`` is the number of exact
    realisations (256 by default), so this costs milliseconds per design.
    Returns the boundary points including dominated ones; the hypervolume
    routine discards those.
    """
    from ..hv.scalarization import tail_size
    n = int(Y.shape[0]); k = int(math.ceil(n - tail_size(n, alpha)))   # ceil(alpha n), rounding-safe
    order = torch.argsort(Y[:, 0], descending=True)
    y1, y2 = Y[order, 0], Y[order, 1]
    pts = []
    for j in range(k, n + 1):
        z2 = torch.topk(y2[:j], k).values[-1]                    # k-th largest of the first j
        pts.append(torch.stack([y1[j - 1], z2]))
    return torch.stack(pts)


def union_mvar_hv_exact_2d(Yall: torch.Tensor, ref: torch.Tensor, alpha: float) -> float:
    """``Yall``: J x n x 2 exact outcomes. HV of the union of per-design MVaR sets."""
    from ..hv.hypervolume import hypervolume_general
    B = torch.cat([mvar_boundary_2d(Yall[:, i, :], alpha) for i in range(int(Yall.shape[1]))], dim=0)
    return hypervolume_general(B, ref)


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
