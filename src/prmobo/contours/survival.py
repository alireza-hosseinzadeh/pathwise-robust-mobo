"""Smooth survival contours and local support scores.

These are the differentiable primitives shared by the representative solver,
the RADR direction learner, and the SparseRADR gate.
"""

from __future__ import annotations

from typing import Tuple

import torch


def normalize_outcomes(Y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map an outcome cloud to local ``[0, 1]`` coordinates per batch element.

    Returns ``(Y_norm, y_min, scale)`` with
    ``Y = y_min.unsqueeze(-2) + Y_norm * scale.unsqueeze(-2)``.
    """
    y_min = Y.min(dim=-2).values
    y_max = Y.max(dim=-2).values
    scale = (y_max - y_min).clamp_min(1e-8)
    Y_norm = (Y - y_min.unsqueeze(-2)) / scale.unsqueeze(-2)
    return Y_norm, y_min, scale


def pairwise_diff(Y_norm: torch.Tensor, y_norm: torch.Tensor) -> torch.Tensor:
    """``... x L x N x M`` differences between query points and the cloud."""
    return Y_norm.unsqueeze(-3) - y_norm.unsqueeze(-2)


def smooth_survival(
    Y_norm: torch.Tensor,
    y_norm: torch.Tensor,
    tau: float,
    diff: torch.Tensor | None = None,
) -> torch.Tensor:
    """Smooth estimator of the joint upper-orthant survival ``P(Y >= y)``.

    Shapes: ``Y_norm``: ... x N x M, ``y_norm``: ... x L x M -> ... x L.
    The orthant indicator is replaced by a product of logistic gates with
    temperature ``tau``; as ``tau -> 0`` this converges to the empirical
    survival function.
    """
    if diff is None:
        diff = pairwise_diff(Y_norm, y_norm)
    probs = torch.sigmoid(diff / tau)
    return probs.prod(dim=-1).mean(dim=-1)


def local_support_scores(
    Y_norm: torch.Tensor,
    y_norm: torch.Tensor,
    bandwidth: float,
    diff: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gaussian-kernel local support (realisability) score of query points."""
    if diff is None:
        diff = pairwise_diff(Y_norm, y_norm)
    d2 = diff.pow(2).sum(dim=-1)
    return torch.exp(-0.5 * d2 / (bandwidth ** 2)).mean(dim=-1)


def survival_and_support(
    Y_norm: torch.Tensor,
    y_norm: torch.Tensor,
    tau: float,
    bandwidth: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Survival and support in one pass, sharing the pairwise differences."""
    diff = pairwise_diff(Y_norm, y_norm)
    survival = smooth_survival(Y_norm, y_norm, tau=tau, diff=diff)
    support = local_support_scores(Y_norm, y_norm, bandwidth=bandwidth, diff=diff)
    return survival, support


def logit_clamped(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp(1e-5, 1.0 - 1e-5)
    return torch.log(p) - torch.log1p(-p)
