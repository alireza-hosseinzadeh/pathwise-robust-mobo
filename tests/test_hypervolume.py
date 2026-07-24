"""Hypervolume and HVI correctness."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from prmobo.hv.hypervolume import (
    batched_hvi_against_cells,
    hvi_against_fixed_front,
    hypercell_bounds_for_fixed_front,
    hypervolume_general,
    nondominated_front_detached,
)

REF = torch.tensor([0.0, 0.0], dtype=torch.double)


def test_hypervolume_rectangle():
    pts = torch.tensor([[2.0, 3.0]], dtype=torch.double)
    assert abs(hypervolume_general(pts, REF) - 6.0) < 1e-12


def test_hypervolume_two_points():
    pts = torch.tensor([[2.0, 3.0], [3.0, 1.0]], dtype=torch.double)
    # 2*3 + (3-2)*1 = 7
    assert abs(hypervolume_general(pts, REF) - 7.0) < 1e-12


def test_nondominated_filtering_drops_dominated_and_below_ref():
    pts = torch.tensor(
        [[2.0, 3.0], [1.0, 1.0], [-1.0, 5.0]], dtype=torch.double
    )
    front = nondominated_front_detached(pts, REF)
    assert front.shape[0] == 1
    assert torch.allclose(front[0], pts[0])


def test_hvi_matches_hv_difference():
    front = torch.tensor([[2.0, 3.0], [3.0, 1.0]], dtype=torch.double)
    cand = torch.tensor([[2.5, 2.5]], dtype=torch.double)
    hvi = hvi_against_fixed_front(cand, front, REF)
    joint = hypervolume_general(torch.cat([front, cand]), REF)
    assert abs(float(hvi) - (joint - hypervolume_general(front, REF))) < 1e-10


def test_batched_hvi_matches_single():
    front = torch.tensor([[2.0, 3.0], [3.0, 1.0]], dtype=torch.double)
    cand = torch.tensor([[2.5, 2.5], [4.0, 0.5]], dtype=torch.double)
    lower, upper, _ = hypercell_bounds_for_fixed_front(front, REF)
    batched = batched_hvi_against_cells(
        cand, lower.unsqueeze(0), upper.unsqueeze(0),
        torch.ones(1, lower.shape[0], dtype=torch.double),
    )
    single = hvi_against_fixed_front(cand, front, REF)
    assert torch.allclose(batched.squeeze(0), single, atol=1e-12)


def test_batched_hvi_gradients_flow():
    front = torch.tensor([[2.0, 3.0]], dtype=torch.double)
    lower, upper, _ = hypercell_bounds_for_fixed_front(front, REF)
    cand = torch.tensor([[2.5, 2.5]], dtype=torch.double,
                        requires_grad=True)
    out = batched_hvi_against_cells(
        cand, lower.unsqueeze(0), upper.unsqueeze(0),
        torch.ones(1, lower.shape[0], dtype=torch.double),
    ).sum()
    (grad,) = torch.autograd.grad(out, cand)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
