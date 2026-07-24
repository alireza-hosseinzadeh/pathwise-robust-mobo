"""General M-dimensional hypervolume and hypervolume-improvement utilities.

Exact hypervolume of detached fronts uses BoTorch's ``DominatedPartitioning``.
Differentiable candidate-side HVI against a fixed historical front uses the
qEHVI-style inclusion--exclusion-free box decomposition of the non-dominated
region (``NondominatedPartitioning``): for cells ``[l_k, u_k]``,

    HVI(z | F, r) = sum_k prod_m [ min(u_km, z_m) - l_km ]_+ ,

which is exact for q = 1 and differentiable in ``z``.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch

from botorch.utils.multi_objective.box_decompositions.dominated import (
    DominatedPartitioning,
)
from botorch.utils.multi_objective.box_decompositions.non_dominated import (
    NondominatedPartitioning,
)
from botorch.utils.multi_objective.pareto import is_non_dominated


def nondominated_front_detached(
    points: torch.Tensor, ref_point: torch.Tensor
) -> torch.Tensor:
    """Detached non-dominated subset dominating the reference point."""
    if points.numel() == 0:
        return points.detach().clone()
    P = points.detach().clone()
    P = P[torch.isfinite(P).all(dim=-1)]
    if P.numel() == 0:
        return P
    ref = ref_point.to(P)
    P = P[(P > ref).all(dim=-1)]
    if P.numel() == 0:
        return P
    return P[is_non_dominated(P)]


def hypervolume_general(points: torch.Tensor, ref_point: torch.Tensor) -> float:
    """Exact hypervolume of a finite set (detached; evaluation only)."""
    front = nondominated_front_detached(points, ref_point)
    if front.numel() == 0:
        return 0.0
    partitioning = DominatedPartitioning(ref_point=ref_point.to(front), Y=front)
    return float(partitioning.compute_hypervolume().detach().cpu().item())


def hypercell_bounds_for_fixed_front(
    front_points: torch.Tensor, ref_point: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Detached HVI hypercells ``(lower C x M, upper C x M, front)``.

    Infinite upper bounds are legal; ``torch.minimum`` clips them during the
    candidate-side evaluation.
    """
    front = nondominated_front_detached(front_points, ref_point)
    if front.numel() == 0:
        lower = ref_point.view(1, -1).detach().to(front_points)
        upper = torch.full_like(lower, float("inf"))
        return lower, upper, front
    partitioning = NondominatedPartitioning(
        ref_point=ref_point.to(front), Y=front
    )
    cell_bounds = partitioning.get_hypercell_bounds()
    lower = cell_bounds[0].detach().to(front_points)
    upper = cell_bounds[1].detach().to(front_points)
    return lower, upper, front


def hvi_against_fixed_front(
    candidate_points: torch.Tensor,
    front_points: torch.Tensor,
    ref_point: torch.Tensor,
) -> torch.Tensor:
    """Differentiable q=1 HVI of ``L x M`` candidates vs. a detached front."""
    z = candidate_points
    ref = ref_point.to(z)
    front = nondominated_front_detached(front_points, ref_point)
    if front.numel() == 0:
        return (z - ref).clamp_min(0.0).prod(dim=-1)
    lower, upper, _ = hypercell_bounds_for_fixed_front(front, ref_point)
    clipped_upper = torch.minimum(z.unsqueeze(-2), upper.unsqueeze(0))
    edges = (clipped_upper - lower.unsqueeze(0)).clamp_min(0.0)
    return edges.prod(dim=-1).sum(dim=-1)


def batched_hvi_against_cells(
    candidate_points: torch.Tensor,
    lower_cells: torch.Tensor,
    upper_cells: torch.Tensor,
    cell_mask: torch.Tensor,
) -> torch.Tensor:
    """HVI of candidates against many cached decompositions in one op.

    Parameters
    ----------
    candidate_points:
        ``... x L x M`` differentiable candidate representatives (arbitrary
        leading batch shape, e.g. optimisation batch).
    lower_cells / upper_cells:
        ``R x C x M`` padded, detached cell bounds for ``R`` cached fronts.
    cell_mask:
        ``R x C`` validity mask for padded cells.

    Returns
    -------
    ``... x R x L`` hypervolume improvements.
    """
    z = candidate_points.unsqueeze(-3).unsqueeze(-2)      # ... x 1 x L x 1 x M
    lower = lower_cells.to(candidate_points)
    upper = upper_cells.to(candidate_points)
    mask = cell_mask.to(candidate_points)
    lead = candidate_points.shape[:-2]
    lower = lower.view(*([1] * len(lead)), *lower.shape).unsqueeze(-3)
    upper = upper.view(*([1] * len(lead)), *upper.shape).unsqueeze(-3)
    mask = mask.view(*([1] * len(lead)), mask.shape[0], 1, mask.shape[1])

    clipped_upper = torch.minimum(z, upper)               # ... x R x L x C x M
    edges = (clipped_upper - lower).clamp_min(0.0)
    volumes = edges.prod(dim=-1) * mask                   # ... x R x L x C
    return volumes.sum(dim=-1)                            # ... x R x L


def front_state_key(front: torch.Tensor, decimals: int
                    ) -> Tuple[Tuple[float, ...], ...]:
    """Stable rounded hash key of a detached front (path-state merging)."""
    if front.numel() == 0:
        return tuple()
    arr = front.detach().cpu().numpy()
    arr = np.round(arr, decimals=decimals)
    if arr.ndim == 2 and arr.shape[0] > 1:
        arr = arr[np.lexsort(arr.T[::-1])]
    return tuple(tuple(float(v) for v in row)
                 for row in arr.reshape(-1, arr.shape[-1]))
