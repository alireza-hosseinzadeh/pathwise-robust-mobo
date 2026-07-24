"""Gradient correctness of the inner solvers.

The central regression test of this release: autograd gradients through the
representative construction must match central finite differences.  The
``cg`` (exact IFT) and ``neumann`` modes are required to agree closely; the
legacy ``unroll`` mode is exercised only for smoke coverage since it is the
biased estimator this release replaces.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
import torch

from prmobo.config import Config
from prmobo.contours.representatives import build_representative_measure


def _functional(Y: torch.Tensor, cfg: Config) -> torch.Tensor:
    info = build_representative_measure(
        Y=Y, cfg=cfg, alpha=cfg.ALPHA, differentiable=True, directions=None
    )
    return (info["reps"] * info["weights"].unsqueeze(-1)).sum()


def _base_cfg(**overrides) -> Config:
    cfg = Config()
    cfg.N_REPRESENTATIVES = 3
    cfg.SPARSE_RADR_ENABLED = False
    cfg.CONTOUR_FORWARD_MAX_STEPS = 300
    cfg.CONTOUR_FORWARD_TOL = 1e-7
    cfg.RADR_FORWARD_MAX_STEPS = 150
    cfg.RADR_FORWARD_TOL = 1e-7
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def _cloud(seed: int = 0, n: int = 48, m: int = 2) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    Y = torch.randn(1, n, m, dtype=torch.double, generator=gen)
    return Y + 0.25 * torch.randn(1, 1, m, dtype=torch.double, generator=gen)


def _fd_probe(Y: torch.Tensor, cfg: Config, probes: int = 8,
              eps: float = 1e-4, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    flat = Y.reshape(-1)
    idx = torch.randperm(flat.numel(), generator=gen)[:probes]
    fd = torch.zeros(probes, dtype=Y.dtype)
    for k, i in enumerate(idx):
        for sign in (1.0, -1.0):
            Yp = flat.clone()
            Yp[i] += sign * eps
            fd[k] += sign * _functional(Yp.reshape(Y.shape), cfg).detach() \
                / (2 * eps)
    return idx, fd


@pytest.mark.parametrize("mode", ["cg", "neumann"])
def test_ift_gradients_match_finite_differences(mode):
    Y = _cloud(seed=3)
    cfg = _base_cfg(GRAD_MODE=mode)
    Yg = Y.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(_functional(Yg, cfg), Yg)

    idx, fd = _fd_probe(Y, cfg)
    ag = grad.reshape(-1)[idx]
    cos = torch.nn.functional.cosine_similarity(ag, fd, dim=0)
    rel = (ag - fd).norm() / fd.norm().clamp_min(1e-12)
    assert cos > 0.98, f"{mode}: cosine {cos:.4f}"
    assert rel < 0.15, f"{mode}: relative error {rel:.4f}"


def test_unroll_mode_runs_and_returns_gradients():
    Y = _cloud(seed=5)
    cfg = _base_cfg(GRAD_MODE="unroll")
    Yg = Y.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(_functional(Yg, cfg), Yg)
    assert torch.isfinite(grad).all()


def test_cg_and_neumann_agree():
    """cg and truncated Neumann agree on a well-conditioned cloud.

    (At ill-conditioned stationary points truncated Neumann is known to
    degrade -- that is why damped CG is the default GRAD_MODE.)
    """
    Y = _cloud(seed=7)
    grads = {}
    for mode in ("cg", "neumann"):
        cfg = _base_cfg(GRAD_MODE=mode)
        Yg = Y.clone().requires_grad_(True)
        (grads[mode],) = torch.autograd.grad(_functional(Yg, cfg), Yg)
    cos = torch.nn.functional.cosine_similarity(
        grads["cg"].reshape(-1), grads["neumann"].reshape(-1), dim=0
    )
    assert cos > 0.95


def test_forward_value_is_gradient_mode_independent():
    """All modes share the same converged forward value (unroll excepted)."""
    Y = _cloud(seed=11)
    vals = []
    for mode in ("cg", "neumann"):
        cfg = _base_cfg(GRAD_MODE=mode)
        vals.append(float(_functional(Y.clone().requires_grad_(True), cfg)))
    assert abs(vals[0] - vals[1]) < 1e-6


def test_sparse_gate_preserves_gradients():
    Y = _cloud(seed=13)
    cfg = _base_cfg(GRAD_MODE="cg", SPARSE_RADR_ENABLED=True)
    Yg = Y.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(_functional(Yg, cfg), Yg)
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0
