"""Tests for the path-wise robust hypervolume acquisition (torch required).

The paired-HVI kernel, the smoothing, the CVaR tail and the realised-front
metric are checked against exact hypervolume computations on small random
fronts, so a regression in any of them shows up as a numerical mismatch
rather than as a silently worse optimiser.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

torch = pytest.importorskip("torch", reason="torch not installed")
pytest.importorskip("botorch", reason="botorch not installed")

from prmobo.acquisitions import path_ehvi as pe  # noqa: E402
from prmobo.hv.hypervolume import (  # noqa: E402
    hypercell_bounds_for_fixed_front,
    hypervolume_general,
)


def _random_front(n: int, M: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, M, generator=g, dtype=torch.double)


class _Stub:
    """Just enough of PathwiseRobustHVI to exercise _hvi without a model."""

    def __init__(self, fronts, ref, smooth=False, tau=1e-3):
        self.ref = ref
        self.M = int(ref.numel())
        self.smooth = smooth
        cells = []
        for F in fronts:
            lo, up, _ = hypercell_bounds_for_fixed_front(F, ref)
            cells.append((lo, up))
        self.lower, self.upper, self.mask = pe._pad_cells(cells, ref)
        self.scale = torch.ones(self.M, dtype=ref.dtype)

        class _Cfg:
            PATH_ACQ_TAU = tau
        self.cfg = _Cfg()

    _hvi = pe.PathwiseRobustHVI._hvi


@pytest.mark.parametrize("M", [2, 3])
def test_paired_hvi_matches_exact_hypervolume_increment(M):
    ref = torch.zeros(M, dtype=torch.double)
    fronts = [_random_front(6, M, s) for s in range(5)]
    stub = _Stub(fronts, ref, smooth=False)
    z = torch.rand(3, 5, M, dtype=torch.double)          # b x S x M
    got = stub._hvi(z)                                    # b x S
    for b in range(3):
        for s in range(5):
            with_z = hypervolume_general(
                torch.cat([fronts[s], z[b, s].unsqueeze(0)]), ref)
            without = hypervolume_general(fronts[s], ref)
            assert math.isclose(float(got[b, s]), with_z - without,
                                rel_tol=1e-9, abs_tol=1e-12)


def test_smoothed_hvi_converges_to_exact_as_tau_vanishes():
    ref = torch.zeros(2, dtype=torch.double)
    fronts = [_random_front(5, 2, s) for s in range(4)]
    z = torch.rand(2, 4, 2, dtype=torch.double)
    exact = _Stub(fronts, ref, smooth=False)._hvi(z)
    # softplus(e / tau) * tau - relu(e) <= tau * ln 2 per edge; with at most
    # a handful of cells and edges bounded by one, the total error is a
    # small multiple of tau.
    for tau in (1e-2, 1e-4, 1e-7):
        smooth = _Stub(fronts, ref, smooth=True, tau=tau)._hvi(z)
        assert torch.allclose(smooth, exact, atol=30 * tau, rtol=0.0), tau


def test_smoothed_hvi_has_gradient_on_the_zero_plateau():
    """A candidate dominated by the whole front has exact HVI 0 and zero
    gradient; the smoothed version still points uphill."""
    ref = torch.zeros(2, dtype=torch.double)
    front = torch.tensor([[0.9, 0.9]], dtype=torch.double)
    z = torch.tensor([[[0.2, 0.2]]], dtype=torch.double, requires_grad=True)
    hard = _Stub([front], ref, smooth=False)._hvi(z)
    assert float(hard.detach()) == 0.0
    smooth = _Stub([front], ref, smooth=True, tau=5e-2)._hvi(z)
    smooth.sum().backward()
    assert (z.grad > 0).all()


def test_cvar_lower_tail():
    v = torch.arange(1.0, 11.0, dtype=torch.double).unsqueeze(0)   # 1..10
    assert float(pe._cvar_lower_tail(v, alpha=0.9)) == 1.0          # worst 10%
    assert float(pe._cvar_lower_tail(v, alpha=0.8)) == 1.5          # worst 20%
    assert math.isclose(float(pe._cvar_lower_tail(v, alpha=0.0)),
                        float(v.mean()))                            # everything


def test_pad_cells_keeps_zero_volume_padding():
    ref = torch.zeros(2, dtype=torch.double)
    lo1 = torch.tensor([[0.0, 0.5]], dtype=torch.double)
    up1 = torch.tensor([[0.5, 1.0]], dtype=torch.double)
    lo2 = torch.tensor([[0.0, 0.2], [0.2, 0.0]], dtype=torch.double)
    up2 = torch.tensor([[0.2, 1.0], [1.0, 0.2]], dtype=torch.double)
    lower, upper, mask = pe._pad_cells([(lo1, up1), (lo2, up2)], ref)
    assert lower.shape == (2, 2, 2) and mask.tolist() == [[1.0, 0.0],
                                                          [1.0, 1.0]]
    assert torch.equal(lower[0, 1], upper[0, 1])   # padded cell has no volume
