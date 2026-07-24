"""SMC contour sampler: shape, determinism, and contour proximity."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from prmobo.config import Config
from prmobo.contours.smc import smc_contour_representatives
from prmobo.problems import build_context


def _ctx_cfg():
    cfg = Config()
    cfg.FUNCTION_NAME = "toy"
    cfg.REFERENCE_POINT = (-14.1951, -3.1887)
    cfg.DEVICE = "cpu"
    cfg.SMC_PARTICLES = 96
    cfg.SMC_REFERENCE_SAMPLES = 256
    cfg.SMC_STAGES = 4
    cfg.N_REPRESENTATIVES = 3
    return build_context(cfg), cfg


def test_smc_returns_valid_measure():
    ctx, cfg = _ctx_cfg()
    x = torch.tensor([0.4], dtype=torch.double)
    out = smc_contour_representatives(x, ctx, cfg, seed=0)
    assert out["reps"].shape[-1] == ctx.M
    assert abs(float(out["weights"].sum()) - 1.0) < 1e-8
    assert out["n_active"] >= 1
    assert len(out["ess_trace"]) == cfg.SMC_STAGES


def test_smc_deterministic_given_seed():
    ctx, cfg = _ctx_cfg()
    x = torch.tensor([0.6], dtype=torch.double)
    a = smc_contour_representatives(x, ctx, cfg, seed=5)
    b = smc_contour_representatives(x, ctx, cfg, seed=5)
    assert torch.allclose(a["reps"], b["reps"])
    assert torch.allclose(a["weights"], b["weights"])


def test_smc_reps_near_alpha_contour():
    ctx, cfg = _ctx_cfg()
    x = torch.tensor([0.5], dtype=torch.double)
    out = smc_contour_representatives(x, ctx, cfg, seed=1)
    assert out["mean_contour_violation"] < 0.25
