"""Survival-contour representative solver.

For each outcome cloud the solver places ``L`` representatives on the smooth
``alpha``-survival contour by maximising, over a margin-extended normalised
box, the penalised directional program

    F(v; Y_norm, dirs) = sum_l  U(y_l(v), lambda_l)
                         - beta * (S_tau(y_l(v)) - alpha)^2
                         - diversity penalty,

with the box parameterised through a logistic map ``y = sigma(v)`` so that the
program is unconstrained and smooth.  ``U`` is either the linear utility
``lambda^T y`` or a smooth Chebyshev ``softmin_m lambda_m y_m``.

The representative is *defined* as a stationary point of this program.
Gradients with respect to the outcome cloud (and hence the candidate design)
are obtained by implicit differentiation at the stationary point -- see
``contours/implicit.py`` -- which removes the initialisation bias of the
legacy unrolled estimator.
"""

from __future__ import annotations

from typing import Dict

import torch

from ..config import Config
from .implicit import solve_and_differentiate
from .survival import (
    local_support_scores,
    logit_clamped,
    normalize_outcomes,
    smooth_survival,
)


def _contour_objective_factory(
    cfg: Config,
    alpha: float,
    L: int,
    margin: float,
    use_smooth_chebyshev: bool,
    rep_diversity_weight: float,
):
    """Build the scalar objective ``F(v, Y_norm, dirs)`` used by the solver."""

    def objective(v: torch.Tensor, Y_norm: torch.Tensor,
                  dirs_view: torch.Tensor) -> torch.Tensor:
        y_box = torch.sigmoid(v)
        y_norm = (1.0 + 2.0 * margin) * y_box - margin

        survival = smooth_survival(Y_norm=Y_norm, y_norm=y_norm,
                                   tau=cfg.SURVIVAL_TAU)

        if use_smooth_chebyshev:
            scaled = dirs_view * y_norm
            utility = -cfg.SMOOTH_CHEBYSHEV_TAU * torch.logsumexp(
                -scaled / cfg.SMOOTH_CHEBYSHEV_TAU, dim=-1
            )
        else:
            utility = (dirs_view * y_norm).sum(dim=-1)

        contour_penalty = (survival - alpha).pow(2)
        terms = utility - cfg.CONTOUR_PENALTY * contour_penalty

        if rep_diversity_weight > 0.0 and L > 1:
            diff_rep = y_norm.unsqueeze(-3) - y_norm.unsqueeze(-2)
            d2 = diff_rep.pow(2).sum(dim=-1)
            eye = torch.eye(L, dtype=torch.bool, device=v.device).view(
                *([1] * (d2.dim() - 2)), L, L
            )
            close = torch.exp(
                -d2 / (2.0 * cfg.RADR_REP_DIVERSITY_BANDWIDTH ** 2)
            ).masked_fill(eye, 0.0)
            terms = terms - rep_diversity_weight * close.sum(dim=-1)

        return terms.sum()

    return objective


def construct_contour_representatives(
    Y: torch.Tensor,
    directions: torch.Tensor,
    cfg: Config,
    alpha: float,
    differentiable: bool,
    use_smooth_chebyshev: bool = False,
    rep_diversity_weight: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Place ``L`` survival-contour representatives per outcome cloud.

    Parameters
    ----------
    Y:
        ``... x N x M`` outcome cloud(s).  In differentiable mode this tensor
        carries the autograd graph back to the candidate design.
    directions:
        Either global ``L x M`` simplex directions or per-batch adaptive
        directions of shape ``... x L x M``.
    differentiable:
        If True, ``reps`` and ``weights`` are differentiable functions of
        ``Y`` (and of adaptive ``directions``) through the gradient mode
        selected by ``cfg.GRAD_MODE``.

    Returns
    -------
    dict with keys ``reps``, ``reps_norm``, ``weights``, ``support``,
    ``contour_survival``, ``contour_violation``, ``solver_steps``,
    ``solver_grad_norm``.
    """
    if Y.shape[-1] != directions.shape[-1]:
        raise ValueError("Outcome dimension and direction dimension mismatch.")

    L = directions.shape[-2] if directions.dim() > 2 else directions.shape[0]
    Y_norm, y_min, scale = normalize_outcomes(Y)

    # Direction-aware warm start: coordinatewise lower quantile of the cloud.
    q_init = torch.quantile(Y_norm.detach(), q=cfg.CONTOUR_INIT_QUANTILE, dim=-2)
    q_init = q_init.unsqueeze(-2).expand(*q_init.shape[:-1], L, q_init.shape[-1])

    margin = cfg.CONTOUR_MARGIN
    y0_box = (q_init + margin) / (1.0 + 2.0 * margin)
    v0 = logit_clamped(y0_box)

    dirs = directions.to(dtype=Y.dtype, device=Y.device)
    if dirs.dim() == 2:
        dirs_view = dirs.view(*([1] * (v0.dim() - 2)), L, dirs.shape[-1])
        dirs_view = dirs_view.expand_as(v0)
    else:
        dirs_view = dirs
        if dirs_view.shape[-2:] != (L, Y.shape[-1]):
            raise ValueError(
                "Adaptive directions must have shape ... x L x M matching Y."
            )
        if dirs_view.dim() != v0.dim():
            raise ValueError(
                f"directions.dim()={dirs_view.dim()} but v.dim()={v0.dim()}."
            )

    objective = _contour_objective_factory(
        cfg=cfg,
        alpha=alpha,
        L=L,
        margin=margin,
        use_smooth_chebyshev=use_smooth_chebyshev,
        rep_diversity_weight=rep_diversity_weight,
    )

    v_star, info = solve_and_differentiate(
        v0,
        objective,
        params=(Y_norm, dirs_view),
        lr=cfg.CONTOUR_LR,
        forward_max_steps=cfg.CONTOUR_FORWARD_MAX_STEPS,
        forward_tol=cfg.CONTOUR_FORWARD_TOL,
        mode=cfg.GRAD_MODE,
        neumann_steps=cfg.IFT_NEUMANN_STEPS,
        cg_iters=cfg.IFT_CG_ITERS,
        cg_tol=cfg.IFT_CG_TOL,
        cg_damping=cfg.IFT_CG_DAMPING,
        unroll_steps=cfg.CONTOUR_STEPS,
        differentiable=differentiable,
    )

    y_box = torch.sigmoid(v_star)
    reps_norm = (1.0 + 2.0 * margin) * y_box - margin

    survival = smooth_survival(Y_norm=Y_norm, y_norm=reps_norm,
                               tau=cfg.SURVIVAL_TAU)
    support = local_support_scores(Y_norm=Y_norm, y_norm=reps_norm,
                                   bandwidth=cfg.SUPPORT_BANDWIDTH)

    raw = (support + cfg.SUPPORT_EPS).pow(cfg.SUPPORT_GAMMA)
    weights = raw / raw.sum(dim=-1, keepdim=True).clamp_min(cfg.SUPPORT_EPS)
    if cfg.SUPPORT_UNIFORM_MIX > 0:
        weights = (1.0 - cfg.SUPPORT_UNIFORM_MIX) * weights \
            + cfg.SUPPORT_UNIFORM_MIX / float(L)
        weights = weights / weights.sum(dim=-1, keepdim=True)

    reps = y_min.unsqueeze(-2) + reps_norm * scale.unsqueeze(-2)

    return {
        "reps": reps,
        "reps_norm": reps_norm,
        "weights": weights,
        "support": support,
        "contour_survival": survival,
        "contour_violation": (survival - alpha).abs(),
        "solver_steps": info.get("steps", -1),
        "solver_grad_norm": info.get("grad_norm", float("nan")),
    }
