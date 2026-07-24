"""Every robust_mobo suite problem builds a context and evaluates finitely."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
import torch

from prmobo.config import Config
from prmobo.problems import build_context

SUITE = ["toy", "gmm2", "gmm3", "gmm4", "bc", "disc_brake", "penicillin"]


@pytest.mark.parametrize("name", SUITE)
def test_context_and_noisy_outcomes(name):
    cfg = Config()
    cfg.FUNCTION_NAME = name
    cfg.DEVICE = "cpu"
    cfg.REFERENCE_POINT = None  # fall back to canonical reference points
    ctx = build_context(cfg)
    X, Y = ctx.generate_initial_data(0)
    assert Y.shape == (cfg.N_INITIAL_POINTS, ctx.M)
    assert torch.isfinite(Y).all()
    cloud = ctx.exact_noisy_outcomes(X[0], n_noise=16, seed=0)
    assert cloud.shape == (16, ctx.M)
    assert torch.isfinite(cloud).all()


def test_feasibility_mask_maps_infeasible_to_ref():
    cfg = Config()
    cfg.FUNCTION_NAME = "bc"
    cfg.DEVICE = "cpu"
    cfg.REFERENCE_POINT = None
    ctx = build_context(cfg)
    assert ctx.is_constrained and ctx.num_constraints == 1
    X = torch.rand(64, ctx.dim, dtype=cfg.DTYPE)
    Y = ctx.eval_problem(X)
    at_ref = (Y == ctx.ref_point.to(Y)).all(dim=-1)
    assert at_ref.any(), "some sampled points should be infeasible"
    assert (~at_ref).any(), "some sampled points should be feasible"
