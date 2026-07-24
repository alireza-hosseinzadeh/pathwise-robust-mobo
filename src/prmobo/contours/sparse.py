"""SparseRADR: adaptive-cardinality compression of representative measures.

Up to ``L`` representatives are proposed per design; a sequential
continuation gate keeps a candidate-specific active prefix.  The forward pass
is hard (exact zeros for inactive representatives, so path sampling cannot
select them), while gradients flow through the smooth continuation
probabilities via a straight-through estimator.

The novelty scores are built without in-place writes on graph tensors -- the
legacy implementation's ``fill_`` on a stacked, gradient-carrying tensor is
replaced by pure functional construction.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch

from ..config import Config


def _normalise_unit_interval(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    xmin = x.min(dim=-1, keepdim=True).values
    xmax = x.max(dim=-1, keepdim=True).values
    return (x - xmin) / (xmax - xmin).clamp_min(eps)


def sequential_min_distance_score(reps_norm: torch.Tensor) -> torch.Tensor:
    """Novelty of each representative slot vs. earlier slots (first slot = 1)."""
    L = reps_norm.shape[-2]
    lead = reps_norm.shape[:-2]
    ones = torch.ones(*lead, 1, dtype=reps_norm.dtype, device=reps_norm.device)
    if L <= 1:
        return ones.squeeze(-1) if L == 1 else ones[..., :0]

    diff = reps_norm.unsqueeze(-3) - reps_norm.unsqueeze(-2)
    d2 = diff.pow(2).sum(dim=-1)  # ... x L x L

    tail_scores = [
        d2[..., ell, :ell].min(dim=-1).values for ell in range(1, L)
    ]
    tail = torch.stack(tail_scores, dim=-1)
    if L > 2:
        tail = _normalise_unit_interval(tail)
    else:
        tail = tail.clamp_min(0.0)
    novelty = torch.cat([ones, tail], dim=-1)
    return novelty.clamp(0.0, 1.0)


def sequential_direction_novelty_score(
    directions: torch.Tensor | None,
    target_shape: torch.Size,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """1 - max cosine similarity with earlier simplex directions."""
    if directions is None:
        return torch.ones(target_shape, dtype=dtype, device=device)
    L = directions.shape[-2]
    if L <= 1:
        return torch.ones(target_shape, dtype=dtype, device=device)

    dirs = directions / directions.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    sim = (dirs.unsqueeze(-3) * dirs.unsqueeze(-2)).sum(dim=-1)

    ones = torch.ones(*sim.shape[:-2], 1, dtype=dtype, device=device)
    tail = torch.stack(
        [(1.0 - sim[..., ell, :ell].max(dim=-1).values).clamp_min(0.0)
         for ell in range(1, L)],
        dim=-1,
    )
    return torch.cat([ones, tail], dim=-1).clamp(0.0, 1.0)


def apply_sparse_radr_compression(
    rep_info: Dict[str, torch.Tensor],
    cfg: Config,
    differentiable: bool,
) -> Dict[str, torch.Tensor]:
    """Attach straight-through active masks and renormalised sparse weights."""
    weights = rep_info["weights"]
    L = weights.shape[-1]

    if not cfg.SPARSE_RADR_ENABLED or L <= cfg.SPARSE_MIN_REPRESENTATIVES:
        ones = torch.ones_like(weights)
        rep_info["weights"] = weights / weights.sum(
            dim=-1, keepdim=True
        ).clamp_min(cfg.SUPPORT_EPS)
        rep_info["active_mask"] = ones
        rep_info["soft_active"] = ones
        rep_info["effective_n_reps"] = ones.sum(dim=-1)
        rep_info["soft_effective_n_reps"] = ones.sum(dim=-1)
        return rep_info

    reps_norm = rep_info["reps_norm"]
    support = rep_info["support"]
    violation = rep_info["contour_violation"]
    directions = rep_info.get("directions", None)
    dtype, device = weights.dtype, weights.device

    support_score = support / support.max(dim=-1, keepdim=True).values.clamp_min(
        cfg.SUPPORT_EPS
    )
    novelty_score = sequential_min_distance_score(reps_norm)
    direction_score = sequential_direction_novelty_score(
        directions=directions,
        target_shape=weights.shape,
        dtype=dtype,
        device=device,
    )
    contour_score = torch.exp(-((violation / cfg.SPARSE_GATE_TAU).pow(2)))

    delta = (
        cfg.SPARSE_SUPPORT_WEIGHT * support_score
        + cfg.SPARSE_NOVELTY_WEIGHT * novelty_score
        + cfg.SPARSE_DIRECTION_NOVELTY_WEIGHT * direction_score
        + cfg.SPARSE_CONTOUR_WEIGHT * contour_score
    )

    continuation = torch.sigmoid(
        (delta - cfg.SPARSE_SCORE_THRESHOLD) / cfg.SPARSE_GATE_TAU
    )
    if cfg.SPARSE_MIN_REPRESENTATIVES > 0:
        k = cfg.SPARSE_MIN_REPRESENTATIVES
        head = torch.ones_like(continuation[..., :k])
        continuation = torch.cat([head, continuation[..., k:]], dim=-1)

    soft_active = torch.cumprod(continuation, dim=-1)
    hard_continue = (continuation.detach() >= cfg.SPARSE_KEEP_THRESHOLD).to(dtype)
    if cfg.SPARSE_MIN_REPRESENTATIVES > 0:
        k = cfg.SPARSE_MIN_REPRESENTATIVES
        head = torch.ones_like(hard_continue[..., :k])
        hard_continue = torch.cat([head, hard_continue[..., k:]], dim=-1)
    hard_active = torch.cumprod(hard_continue, dim=-1)

    # Safety net: never allow an empty representative measure.
    hard_sum = hard_active.sum(dim=-1, keepdim=True)
    if bool((hard_sum <= 0).any()):
        best = torch.argmax(support_score.detach(), dim=-1, keepdim=True)
        fallback = torch.zeros_like(hard_active).scatter_(-1, best, 1.0)
        hard_active = torch.where(hard_sum <= 0, fallback, hard_active)

    if differentiable:
        active = hard_active + soft_active - soft_active.detach()
    else:
        active = hard_active

    sparse_raw = weights * active
    sparse_weights = sparse_raw / sparse_raw.sum(
        dim=-1, keepdim=True
    ).clamp_min(cfg.SUPPORT_EPS)

    rep_info["weights_dense_before_sparse"] = weights
    rep_info["weights"] = sparse_weights
    rep_info["sparse_delta"] = delta
    rep_info["continuation"] = continuation
    rep_info["active_mask"] = hard_active
    rep_info["soft_active"] = soft_active
    rep_info["effective_n_reps"] = hard_active.sum(dim=-1)
    rep_info["soft_effective_n_reps"] = soft_active.sum(dim=-1)
    return rep_info


def prune_representative_measure(
    reps: torch.Tensor,
    weights: torch.Tensor,
    active_mask: torch.Tensor | None,
    cfg: Config,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Physically remove inactive representatives (evaluation path only)."""
    if active_mask is None or not cfg.SPARSE_PRUNE_EVAL_REPS:
        w = weights / weights.sum().clamp_min(cfg.SUPPORT_EPS)
        return reps, w

    mask = active_mask.detach().to(dtype=torch.bool, device=reps.device)
    if mask.ndim > 1:
        mask = mask.reshape(-1)
    if weights.ndim > 1:
        weights = weights.reshape(-1)
    if reps.ndim > 2:
        reps = reps.reshape(-1, reps.shape[-1])

    if int(mask.sum().item()) == 0:
        idx = int(torch.argmax(weights.detach()).item())
        mask = torch.zeros_like(weights, dtype=torch.bool)
        mask[idx] = True

    reps_pruned = reps[mask]
    weights_pruned = weights[mask]
    weights_pruned = weights_pruned / weights_pruned.sum().clamp_min(
        cfg.SUPPORT_EPS
    )
    return reps_pruned, weights_pruned
