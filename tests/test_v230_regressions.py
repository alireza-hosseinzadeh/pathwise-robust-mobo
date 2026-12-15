"""Regression tests for the v2.2.1 campaign failures (torch required).

Each test corresponds to something that actually went wrong, and would have
caught it before 43,000 planned runs were committed to the cluster.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

torch = pytest.importorskip("torch", reason="torch not installed")
botorch = pytest.importorskip("botorch", reason="botorch not installed")

from botorch.sampling.normal import SobolQMCNormalSampler  # noqa: E402

from prmobo.hv.hypervolume import batched_hvi_against_cells  # noqa: E402
from prmobo.utils.samplers import (  # noqa: E402
    SOBOL_MAX_DIM,
    DimensionSafeNormalSampler,
)


# ---------------------------------------------------------------------------
# 1. The Sobol dimension cap (50 hard crashes on canonical_welded_beam_soft_q4)
# ---------------------------------------------------------------------------

class _FakePosterior:
    """Just enough of the BoTorch Posterior surface for base-sample shapes."""

    def __init__(self, q: int, o: int, batch=()):
        self.base_sample_shape = torch.Size([*batch, q, o])
        self.batch_range = (0, -2)
        self.device = torch.device("cpu")
        self.dtype = torch.double


def test_sampler_is_a_real_sobol_sampler():
    """BoTorch's cached-Cholesky acquisitions deepcopy the sampler, call
    _update_base_samples on it and check isinstance(base_sampler,
    self.__class__). Only a subclass satisfies all of that."""
    s = DimensionSafeNormalSampler(torch.Size([4]), seed=0)
    assert isinstance(s, SobolQMCNormalSampler)
    assert hasattr(s, "_update_base_samples")


def test_sampler_uses_sobol_below_the_cap():
    s = DimensionSafeNormalSampler(torch.Size([4]), seed=0)
    s._construct_base_samples(_FakePosterior(q=100, o=2))
    assert s.kind == "sobol"
    assert s.base_samples.shape == torch.Size([4, 100, 2])


def test_sampler_falls_back_to_iid_above_the_cap():
    """q*o = 21312 is the exact shape that crashed every seed of
    canonical_welded_beam_soft_q4 around iteration 26."""
    s = DimensionSafeNormalSampler(torch.Size([4]), seed=0)
    assert 3552 * 6 > SOBOL_MAX_DIM
    s._construct_base_samples(_FakePosterior(q=3552, o=6))
    assert s.kind == "iid"
    assert s.base_samples.shape == torch.Size([4, 3552, 6])
    assert torch.isfinite(s.base_samples).all()


def test_iid_fallback_is_seeded_and_reproducible():
    a = DimensionSafeNormalSampler(torch.Size([4]), seed=7)
    b = DimensionSafeNormalSampler(torch.Size([4]), seed=7)
    a._construct_base_samples(_FakePosterior(q=3552, o=6))
    b._construct_base_samples(_FakePosterior(q=3552, o=6))
    assert torch.equal(a.base_samples, b.base_samples)


def test_sampler_collapses_t_batches_like_botorch():
    """Base samples are shared across t-batches, exactly as in BoTorch."""
    s = DimensionSafeNormalSampler(torch.Size([3]), seed=0)
    s._construct_base_samples(_FakePosterior(q=5, o=2, batch=(7,)))
    assert s.base_samples.shape == torch.Size([3, 1, 5, 2])


# ---------------------------------------------------------------------------
# 2. Chunked hypervolume improvement (peak-memory bound)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("max_elements", [None, 1, 7, 64, 10_000_000])
def test_hvi_chunking_is_exact(max_elements):
    """Chunking over cells must be a pure memory optimisation."""
    torch.manual_seed(0)
    b, L, M, R, C = 3, 4, 2, 5, 11
    cand = torch.rand(b, L, M, dtype=torch.double)
    lower = torch.rand(R, C, M, dtype=torch.double) - 1.0
    upper = lower + torch.rand(R, C, M, dtype=torch.double)
    mask = (torch.rand(R, C) > 0.3).double()

    reference = batched_hvi_against_cells(cand, lower, upper, mask,
                                          max_elements=None)
    got = batched_hvi_against_cells(cand, lower, upper, mask,
                                    max_elements=max_elements)
    assert got.shape == (b, R, L)
    # chunked summation reorders the additions: equal up to rounding
    assert torch.allclose(reference, got, atol=0.0, rtol=1e-12)


def test_hvi_chunking_preserves_gradients():
    cand = torch.rand(2, 3, 2, dtype=torch.double, requires_grad=True)
    lower = torch.zeros(4, 9, 2, dtype=torch.double)
    upper = torch.full((4, 9, 2), 2.0, dtype=torch.double)
    mask = torch.ones(4, 9, dtype=torch.double)
    out = batched_hvi_against_cells(cand, lower, upper, mask, max_elements=8)
    out.sum().backward()
    assert cand.grad is not None
    assert torch.isfinite(cand.grad).all()
