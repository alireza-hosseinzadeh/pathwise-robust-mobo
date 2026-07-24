"""Support-intersection representatives (Hausdorff-motivated construction).

Theoretical motivation
----------------------
By the support-dimension theorem of the paper, the realised outcome law of a
design is supported on a set of Hausdorff dimension at most ``r`` (the
intrinsic dimension of the input perturbation), which is typically smaller
than the number of objectives ``M``.  The ``alpha``-survival contour is an
``(M-1)``-dimensional surface, so its intersection with the realisable
support is generically a set of dimension at most ``r - 1`` -- for the common
case ``r = 1`` a *finite set of points*.  There is therefore no need to
search an ``M``-dimensional ambient box for contour representatives: it
suffices to pick out the few realisable cloud points that sit on the contour.

Construction
------------
For each direction ``w_l`` (learned by RADR or fixed), representative ``l``
is the differentiable soft-argmax over the *cloud points themselves*,

    z_l = sum_b softmax(Phi_l / tau)_b * y_b,

with selection logits combining (i) contour proximity, (ii) directional
alignment via the smooth Chebyshev utility, (iii) local support (density),
and (iv) a sequential diversity penalty against representatives already
selected:

    Phi_l(b) = - w_c * (S_hat(y_b) - alpha)^2
               + w_a * u_{w_l}(y_b)
               + w_s * log rho_h(y_b)
               - w_d * sum_{k<l} exp(-||y_b - z_k||^2 / 2 sigma_d^2).

Because everything is a single softmax pass over the cloud, the construction
is (a) exactly supported on realisable outcomes as ``tau -> 0``, (b) fully
differentiable in the cloud (hence in the candidate design) with *no inner
solve and no implicit differentiation needed*, and (c) an order of magnitude
cheaper than the penalised contour program.  It is exposed as the acquisition
``rep_ehvi_si``.
"""

from __future__ import annotations

from typing import Dict

import torch

from ..config import Config
from ..utils.sampling import safe_log
from .radr import learn_radr_directions
from .sparse import apply_sparse_radr_compression
from .survival import (
    local_support_scores,
    normalize_outcomes,
    pairwise_diff,
    smooth_survival,
)


def construct_support_intersection_representatives(
    Y: torch.Tensor,
    directions: torch.Tensor,
    cfg: Config,
    alpha: float,
) -> Dict[str, torch.Tensor]:
    """Solver-free representatives restricted to the realisable cloud.

    Parameters
    ----------
    Y:
        ``... x N x M`` outcome cloud(s).
    directions:
        ``L x M`` global or ``... x L x M`` per-batch simplex directions.

    Returns
    -------
    Same schema as ``construct_contour_representatives``.
    """
    Y_norm, y_min, scale = normalize_outcomes(Y)
    N = Y_norm.shape[-2]

    L = directions.shape[-2] if directions.dim() > 2 else directions.shape[0]
    dirs = directions.to(dtype=Y.dtype, device=Y.device)
    if dirs.dim() == 2:
        dirs = dirs.view(*([1] * (Y_norm.dim() - 2)), L, dirs.shape[-1])
        dirs = dirs.expand(*Y_norm.shape[:-2], L, Y_norm.shape[-1])

    # Shared per-point quantities (one pairwise pass over the cloud).
    diff_cloud = pairwise_diff(Y_norm, Y_norm)
    survival_pts = smooth_survival(Y_norm, Y_norm, tau=cfg.SURVIVAL_TAU,
                                   diff=diff_cloud)                # ... x N
    support_pts = local_support_scores(Y_norm, Y_norm,
                                       bandwidth=cfg.SUPPORT_BANDWIDTH,
                                       diff=diff_cloud)            # ... x N
    contour_term = -cfg.SI_CONTOUR_WEIGHT \
        * (survival_pts - alpha).pow(2) / (cfg.SURVIVAL_TAU ** 2)
    support_term = cfg.SI_SUPPORT_WEIGHT * safe_log(support_pts)

    # Smooth Chebyshev alignment of each cloud point with each direction:
    #   u_w(y) = softmin_m w_m * y_m  (maximisation utility).
    scaled = dirs.unsqueeze(-2) * Y_norm.unsqueeze(-3)             # ...xLxNxM
    align = -cfg.SMOOTH_CHEBYSHEV_TAU * torch.logsumexp(
        -scaled / cfg.SMOOTH_CHEBYSHEV_TAU, dim=-1
    )                                                              # ... x L x N

    reps_norm_list = []
    weights_raw_list = []
    selected: list[torch.Tensor] = []
    for ell in range(L):
        logits = (contour_term + support_term
                  + cfg.SI_ALIGN_WEIGHT * align[..., ell, :])
        if selected:
            prev = torch.stack(selected, dim=-2)                   # ...xk xM
            d2 = (Y_norm.unsqueeze(-2) - prev.unsqueeze(-3)) \
                .pow(2).sum(dim=-1)                                # ...xN xk
            crowd = torch.exp(
                -d2 / (2.0 * cfg.SI_DIVERSITY_BANDWIDTH ** 2)
            ).sum(dim=-1)
            logits = logits - cfg.SI_DIVERSITY_WEIGHT * crowd
        soft = torch.softmax(logits / cfg.SI_TAU, dim=-1)          # ... x N
        z_ell = (soft.unsqueeze(-1) * Y_norm).sum(dim=-2)          # ... x M
        selected.append(z_ell)
        reps_norm_list.append(z_ell)
        # Raw weight: contour-and-support mass the soft selection carries.
        weights_raw_list.append(
            (soft * support_pts).sum(dim=-1)
        )

    reps_norm = torch.stack(reps_norm_list, dim=-2)                # ...xL xM
    raw_w = torch.stack(weights_raw_list, dim=-1).clamp_min(cfg.SUPPORT_EPS)

    survival = smooth_survival(Y_norm, reps_norm, tau=cfg.SURVIVAL_TAU)
    support = local_support_scores(Y_norm, reps_norm,
                                   bandwidth=cfg.SUPPORT_BANDWIDTH)

    weights = raw_w.pow(cfg.SUPPORT_GAMMA)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(
        cfg.SUPPORT_EPS
    )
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
        "solver_steps": 0,
        "solver_grad_norm": 0.0,
    }


def build_support_intersection_measure(
    Y: torch.Tensor,
    cfg: Config,
    alpha: float,
    differentiable: bool,
    directions: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    """Full measure builder (directions + SI construction + SparseRADR).

    Drop-in alternative to
    :func:`prmobo.contours.representatives.build_representative_measure`;
    the ``differentiable`` flag is accepted for interface parity (the
    construction is differentiable by design and needs no mode switch).
    """
    if cfg.REPRESENTATIVE_DIRECTION_MODE == "radr":
        dirs = learn_radr_directions(
            Y=Y, cfg=cfg, alpha=alpha, differentiable=differentiable
        )
    else:
        if directions is None:
            raise ValueError("Fixed-direction mode requires directions.")
        dirs = directions
    rep_info = construct_support_intersection_representatives(
        Y=Y, directions=dirs, cfg=cfg, alpha=alpha
    )
    rep_info["directions"] = dirs
    return apply_sparse_radr_compression(
        rep_info=rep_info, cfg=cfg, differentiable=differentiable
    )
