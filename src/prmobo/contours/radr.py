"""RADR: residual active directions via a Rayleigh--simplex program.

For each outcome cloud, ``L`` simplex directions are learned sequentially.
Stage ``ell`` maximises a penalised Rayleigh quotient of the contour-weighted,
residualised scatter matrix over the simplex (softmax parameterisation), with
orthogonality penalties against earlier directions and an entropy regulariser
that keeps directions in the simplex interior.

Each stage's direction is a stationary point of a smooth program in the
softmax logits ``u``; gradients with respect to the outcome cloud flow through
the same implicit-differentiation machinery as the contour solver.
"""

from __future__ import annotations

from typing import Dict, List

import torch

from ..config import Config
from ..utils.sampling import safe_log
from .implicit import solve_and_differentiate
from .survival import normalize_outcomes, smooth_survival


def _normalize_simplex(w: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    w = w.clamp_min(eps)
    return w / w.sum(dim=-1, keepdim=True).clamp_min(eps)


def inverse_simplex_map(Y_norm: torch.Tensor, eps: float) -> torch.Tensor:
    """Smooth MVaR-inverse heuristic ``psi(y) ~ 1 / (y - r)`` (r = 0 locally)."""
    inv = 1.0 / Y_norm.clamp_min(eps)
    return _normalize_simplex(inv, eps=eps)


def _rayleigh_objective_factory(cfg: Config, has_previous: bool):
    def objective(u: torch.Tensor, Mmat: torch.Tensor,
                  prev: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(u, dim=-1)
        rayleigh = (w.unsqueeze(-2) @ Mmat @ w.unsqueeze(-1)).squeeze(-1).squeeze(-1)
        if has_previous:
            orth = (w.unsqueeze(-2) * prev).sum(dim=-1).pow(2).sum(dim=-1)
        else:
            orth = torch.zeros_like(rayleigh)
        entropy = -(w * safe_log(w, eps=cfg.RADR_PSI_EPS)).sum(dim=-1)
        return (
            rayleigh
            - cfg.RADR_ORTHOGONALITY_WEIGHT * orth
            + cfg.RADR_ENTROPY_WEIGHT * entropy
        ).sum()

    return objective


def learn_radr_directions(
    Y: torch.Tensor,
    cfg: Config,
    alpha: float,
    differentiable: bool,
) -> torch.Tensor:
    """Learn ``... x L x M`` candidate-specific simplex directions."""
    dtype, device = Y.dtype, Y.device
    L = cfg.N_REPRESENTATIVES

    Y_norm, _, _ = normalize_outcomes(Y)
    M_out = Y_norm.shape[-1]

    survival_at_samples = smooth_survival(
        Y_norm=Y_norm, y_norm=Y_norm, tau=cfg.SURVIVAL_TAU
    )
    contour_weight = torch.exp(
        -((survival_at_samples - alpha).pow(2)) / (cfg.RADR_CONTOUR_TAU ** 2)
    )
    psi = inverse_simplex_map(Y_norm, eps=cfg.RADR_PSI_EPS)
    base_score = (
        cfg.RADR_CONTOUR_SCORE_WEIGHT
        * safe_log(contour_weight + cfg.SUPPORT_EPS)
        + cfg.RADR_MEAN_SCORE_WEIGHT * Y_norm.mean(dim=-1)
    )

    eye_m = torch.eye(M_out, dtype=dtype, device=device).view(
        *([1] * (Y_norm.dim() - 2)), M_out, M_out
    )

    learned: List[torch.Tensor] = []
    for ell in range(L):
        score = base_score
        if learned:
            prev = torch.stack(learned, dim=-2)  # ... x ell x M
            dist2 = (psi.unsqueeze(-2) - prev.unsqueeze(-3)).pow(2).sum(dim=-1)
            novelty = -cfg.RADR_NOVELTY_TAU * torch.logsumexp(
                -dist2 / cfg.RADR_NOVELTY_TAU, dim=-1
            )
            score = score + cfg.RADR_RESIDUAL_DIVERSITY_WEIGHT * novelty

        q = torch.softmax(score / cfg.RADR_SOFTMAX_TAU, dim=-1)
        mean = (q.unsqueeze(-1) * Y_norm).sum(dim=-2)
        centered = Y_norm - mean.unsqueeze(-2)
        Mmat = (
            q.unsqueeze(-1).unsqueeze(-1)
            * centered.unsqueeze(-1)
            * centered.unsqueeze(-2)
        ).sum(dim=-3)
        Mmat = Mmat + cfg.RADR_MATRIX_RIDGE * eye_m

        init_w = _normalize_simplex(
            (q.unsqueeze(-1) * psi).sum(dim=-2), eps=cfg.RADR_PSI_EPS
        )
        u0 = safe_log(init_w, eps=cfg.RADR_PSI_EPS)

        if learned:
            prev_param = torch.stack(learned, dim=-2)
        else:
            prev_param = torch.zeros(
                *u0.shape[:-1], 1, M_out, dtype=dtype, device=device
            )

        objective = _rayleigh_objective_factory(cfg, has_previous=bool(learned))
        u_star, _ = solve_and_differentiate(
            u0,
            objective,
            params=(Mmat, prev_param),
            lr=cfg.RADR_DIRECTION_LR,
            forward_max_steps=cfg.RADR_FORWARD_MAX_STEPS,
            forward_tol=cfg.RADR_FORWARD_TOL,
            mode=cfg.GRAD_MODE,
            neumann_steps=cfg.IFT_NEUMANN_STEPS,
            cg_iters=cfg.IFT_CG_ITERS,
            cg_tol=cfg.IFT_CG_TOL,
            cg_damping=cfg.IFT_CG_DAMPING,
            unroll_steps=cfg.RADR_DIRECTION_STEPS,
            differentiable=differentiable,
        )
        learned.append(torch.softmax(u_star, dim=-1))

    return torch.stack(learned, dim=-2)


def effective_dimension(A1: "torch.Tensor", threshold: float = 0.0) -> int:
    """Participation-ratio estimate of the intrinsic contour dimension.

    ``A1`` is the contour-weighted scatter matrix of the RADR active
    program.  The participation ratio ``(sum lam)^2 / sum lam^2`` of its
    (clipped) eigenvalues estimates how many directions carry contour
    mass; rounded and clipped to ``[1, M]`` it initializes the
    representative budget with the ``min(r, M-1)`` heuristic of the paper
    (Theorem 1 geometry).  Enable via ``RADR_BUDGET_FROM_EFFECTIVE_DIM``.
    """
    lam = torch.linalg.eigvalsh(A1.detach())
    lam = torch.clamp(lam, min=0.0)
    if threshold > 0.0:
        top = lam.max().clamp_min(1e-12)
        lam = torch.where(lam / top >= threshold, lam,
                          torch.zeros_like(lam))
    s1 = lam.sum()
    s2 = (lam * lam).sum().clamp_min(1e-24)
    pr = float(s1 * s1 / s2) if float(s1) > 0.0 else 1.0
    return max(1, min(int(round(pr)), int(A1.shape[-1])))


def budget_from_effective_dimension(A1: "torch.Tensor", cfg) -> int:
    """Representative budget ``min(N_REPRESENTATIVES, effective_dim)``."""
    return min(int(cfg.N_REPRESENTATIVES), effective_dimension(A1))
