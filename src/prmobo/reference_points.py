"""Reference-point calibration and attainability checking.

Why this module exists
----------------------
The path-averaged robust hypervolume (EHVR) of a design collection is the
hypervolume of representative fronts measured against a reference point ``r``
in the maximisation convention used throughout the package.  Hypervolume only
counts outcomes that *strictly dominate* ``r``.  If no attainable outcome
dominates ``r``, then EHVR is identically zero -- for every design, every
iteration, every seed and every method.  Nothing raises, nothing warns: the
run completes and the whole comparison silently collapses to a tie at zero.

That is exactly what happened to nine problem families in the v2.2.1
campaign.  Their configurations inherited the reference point carried by the
upstream BoTorch test problem, and for several of those problems the upstream
value is an acknowledged placeholder (``BNH`` and ``SRN`` ship ``[0, 0]``,
which under negation cannot be dominated by any non-negative objective at
all).  Others -- ``DH1``--``DH4``, ``WeldedBeam``, ``OSY`` -- carry values
calibrated for the *noise-free* problem that are simply not attainable once
input noise is applied and the horizon is capped at 50 iterations.

Rather than replace one hand-set constant with another, this module derives
the reference point from the problem itself, deterministically:

1. Draw ``REF_PROBE_DESIGNS`` scrambled Sobol designs over the unit cube,
   using a fixed probe seed independent of any experiment seed.
2. Perturb each design with ``REF_PROBE_NOISE`` draws from the configured
   perturbation law, so the probe covers the *perturbed* outcome cloud that
   EHVR actually measures, not the noise-free objective surface.
3. Keep the feasible outcomes on constrained problems (all outcomes if none
   are feasible), take their non-dominated front, and place the reference
   point one ``REF_PROBE_MARGIN`` fraction of the observed range below the
   worst front coordinate in each objective.

Step 3 guarantees that every front point of the probe strictly dominates the
reference point, so the metric is non-degenerate by construction.  The result
depends only on the problem, the perturbation law and three fixed constants,
so every seed and every method on a given configuration derives the identical
value without needing to coordinate; the on-disk cache is a speed-up, never a
source of truth.

Calibrating the metric's origin from the true problem is a property of the
*measurement*, not of the optimiser: no method observes the probe, and the
same reference point is used for every method, so paired comparisons stay
exactly paired.  The derived values are recorded in ``resolved_config.json``
for every run, so any reported number can be traced back to the reference
point it was computed against.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from botorch.utils.sampling import draw_sobol_samples

CACHE_BASENAME = "reference_points.json"


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------

def _probe_outcomes(ctx, n_designs: int, n_noise: int, seed: int
                    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Perturbed outcomes (and slacks) over a Sobol probe of the domain."""
    X = draw_sobol_samples(
        bounds=ctx.standard_bounds, n=int(n_designs), q=1, seed=int(seed),
    ).squeeze(-2).to(**ctx.tkwargs)

    perturbations = ctx.get_perturbations(n_w=int(n_noise), seed=int(seed) + 7)
    ys: List[torch.Tensor] = []
    slacks: List[torch.Tensor] = []
    # Chunked over designs so the probe never allocates more than
    # ``n_noise`` rows of outcomes at a time.
    for i in range(X.shape[0]):
        x = X[i].unsqueeze(0)
        if callable(perturbations):
            noise = perturbations(x).squeeze(0)
        else:
            noise = perturbations.to(x)
        Xp = x.expand(int(n_noise), -1) + noise
        y, slack = ctx.eval_problem_raw(Xp)
        ys.append(y.detach())
        if slack is not None:
            slacks.append(slack.detach())
    Y = torch.cat(ys, dim=0)
    S = torch.cat(slacks, dim=0) if slacks else None
    return Y, S


def _nondominated(points: torch.Tensor) -> torch.Tensor:
    from botorch.utils.multi_objective.pareto import is_non_dominated
    P = points[torch.isfinite(points).all(dim=-1)]
    if P.numel() == 0:
        return P
    return P[is_non_dominated(P)]


def derive_reference_point(
    ctx,
    n_designs: int,
    n_noise: int,
    margin: float,
    seed: int,
    decimals: int = 6,
) -> List[float]:
    """Deterministic reference point for ``ctx``'s problem (maximisation)."""
    Y, slack = _probe_outcomes(ctx, n_designs=n_designs, n_noise=n_noise,
                               seed=seed)
    Y_all = Y
    if slack is not None:
        feasible = (slack >= 0).all(dim=-1)
        if bool(feasible.any()):
            Y = Y[feasible]
    if Y.numel() == 0:  # pragma: no cover - defensive
        Y = Y_all

    front = _nondominated(Y)
    if front.numel() == 0:  # pragma: no cover - defensive
        front = Y

    span = (Y_all.max(dim=0).values - Y_all.min(dim=0).values)
    span = torch.where(span > 0, span, torch.ones_like(span))
    ref = front.min(dim=0).values - float(margin) * span
    return [round(float(v), int(decimals)) for v in ref]


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

def _cache_path(cfg) -> Path:
    base = Path(getattr(cfg, "OUTPUT_DIR", "output")).expanduser()
    if not base.is_absolute():
        base = Path.cwd() / base
    return base / "shared_initial_conditions" / CACHE_BASENAME


def cache_key(cfg) -> str:
    """Key identifying the (problem, perturbation law, probe) combination."""
    pert = json.dumps(dict(getattr(cfg, "PERTURBATION_KWARGS", {}) or {}),
                      sort_keys=True, default=str)
    return "|".join([
        str(cfg.FUNCTION_NAME).lower(),
        pert,
        f"d{int(cfg.REF_PROBE_DESIGNS)}",
        f"w{int(cfg.REF_PROBE_NOISE)}",
        f"m{float(cfg.REF_PROBE_MARGIN):g}",
        f"s{int(cfg.REF_PROBE_SEED)}",
    ])


def _read_cache(path: Path) -> Dict[str, List[float]]:
    try:
        with open(path) as fh:
            return dict(json.load(fh))
    except Exception:
        return {}


def _write_cache(path: Path, store: Dict[str, List[float]]) -> None:
    """Atomic, merge-on-write update; concurrent tasks agree by construction."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        merged = _read_cache(path)
        merged.update(store)
        tmp = path.with_suffix(f".json.tmp.{os.getpid()}")
        with open(tmp, "w") as fh:
            json.dump(merged, fh, indent=2, sort_keys=True)
        os.replace(tmp, path)
    except Exception as err:  # pragma: no cover - cache is advisory only
        print(f"[ref-point] cache write skipped ({err!r}); the derived value "
              "is unaffected.", flush=True)


def cached_reference_point(ctx, cfg) -> List[float]:
    """Derived reference point for ``cfg``, memoised on disk."""
    key = cache_key(cfg)
    path = _cache_path(cfg)
    store = _read_cache(path)
    if key in store and len(store[key]) == ctx.M:
        return [float(v) for v in store[key]]

    ref = derive_reference_point(
        ctx,
        n_designs=int(cfg.REF_PROBE_DESIGNS),
        n_noise=int(cfg.REF_PROBE_NOISE),
        margin=float(cfg.REF_PROBE_MARGIN),
        seed=int(cfg.REF_PROBE_SEED),
    )
    print(f"[ref-point] derived {cfg.FUNCTION_NAME}: {ref}  "
          f"(probe {cfg.REF_PROBE_DESIGNS}x{cfg.REF_PROBE_NOISE}, "
          f"margin {cfg.REF_PROBE_MARGIN}, seed {cfg.REF_PROBE_SEED})",
          flush=True)
    _write_cache(path, {key: ref})
    return ref


# ---------------------------------------------------------------------------
# Attainability check
# ---------------------------------------------------------------------------

def attainability(ctx, cfg, ref_point: Sequence[float]) -> Dict[str, object]:
    """Fraction of probe outcomes that strictly dominate ``ref_point``."""
    Y, slack = _probe_outcomes(
        ctx,
        n_designs=max(32, int(cfg.REF_PROBE_DESIGNS) // 4),
        n_noise=max(8, int(cfg.REF_PROBE_NOISE) // 4),
        seed=int(cfg.REF_PROBE_SEED) + 1,
    )
    if slack is not None:
        feasible = (slack >= 0).all(dim=-1)
        if bool(feasible.any()):
            Y = Y[feasible]
    ref = torch.as_tensor(list(ref_point), dtype=Y.dtype, device=Y.device)
    dominating = (Y > ref).all(dim=-1)
    n = int(Y.shape[0])
    k = int(dominating.sum().item())
    return {
        "n_probe": n,
        "n_dominating": k,
        "fraction": (k / n) if n else 0.0,
        "ref_point": [float(v) for v in ref_point],
    }


DEGENERATE_MESSAGE = (
    "[ref-point] DEGENERATE METRIC: no probe outcome dominates the reference "
    "point {ref}, so EHVR will be identically zero for every method and every "
    "seed on {name}. Set REFERENCE_POINT_MODE='auto' in the config to derive "
    "an attainable reference point, or supply a corrected REFERENCE_POINT."
)


def check_or_raise(ctx, cfg, ref_point: Sequence[float]) -> Dict[str, object]:
    """Warn (or raise) when the reference point cannot be dominated."""
    info = attainability(ctx, cfg, ref_point)
    if info["n_dominating"] == 0:
        message = DEGENERATE_MESSAGE.format(ref=list(ref_point),
                                            name=cfg.FUNCTION_NAME)
        if bool(getattr(cfg, "REFERENCE_POINT_STRICT", True)):
            raise ValueError(message)
        print(message, flush=True)
    elif info["fraction"] < float(getattr(cfg, "REF_ATTAINABILITY_WARN", 0.0)):
        print(f"[ref-point] only {info['fraction']:.3%} of probe outcomes "
              f"dominate {list(ref_point)} on {cfg.FUNCTION_NAME}; the metric "
              "will be sparse but is not degenerate.", flush=True)
    return info
