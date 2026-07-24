"""Every registered method runs one benchmark iteration on ToyRobust."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
import torch

from prmobo.acquisitions.registry import available_methods, resolve_method
from prmobo.benchmark.loop import run_one_method
from prmobo.config import Config
from prmobo.problems import build_context
from prmobo.utils.sampling import sobol_dirichlet_stick_breaking


def _cfg(tmp_path) -> Config:
    cfg = Config()
    cfg.QUICK_TEST = True
    cfg.apply_quick_test_overrides()
    cfg.FUNCTION_NAME = "toy"
    cfg.REFERENCE_POINT = (-14.1951, -3.1887)
    cfg.DEVICE = "cpu"
    cfg.ITERATIONS = 1
    cfg.OPT_NUM_RESTARTS = 2
    cfg.OPT_RAW_SAMPLES = 8
    cfg.OPT_MAXITER = 5
    cfg.USE_GRID_FOR_1D = True
    cfg.GRID_N = 7
    cfg.USE_OPTIMIZE_ACQF = False  # grid fallback keeps the test fast
    cfg.VERBOSE_ITERATIONS = False
    cfg.OUTPUT_DIR = str(tmp_path)
    return cfg


@pytest.mark.parametrize("method", sorted(available_methods()))
def test_method_runs_one_iteration(method, tmp_path):
    cfg = _cfg(tmp_path)
    ctx = build_context(cfg)
    eval_dirs = sobol_dirichlet_stick_breaking(
        n=cfg.N_REPRESENTATIVES, m=ctx.M, simplex_eps=cfg.SIMPLEX_EPS,
        seed=12345, dtype=cfg.DTYPE, device=ctx.device,
    )
    result = run_one_method(
        method=method, init_seed=0, run_seed=0, ctx=ctx, cfg=cfg,
        eval_directions=eval_dirs,
    )
    assert len(result["ehvr_trajectory"]) == cfg.ITERATIONS + 1
    assert all(torch.isfinite(torch.tensor(v))
               for v in result["ehvr_trajectory"])
    assert result["X_final"].shape[0] == cfg.N_INITIAL_POINTS + cfg.ITERATIONS


def test_override_defined_ablation_resolves(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.METHOD_OVERRIDES = {
        "rep_ehvi_unroll": {"BASE_METHOD": "rep_ehvi",
                            "GRAD_MODE": "unroll"}
    }
    spec, mcfg = resolve_method("rep_ehvi_unroll", cfg)
    assert spec.name == "rep_ehvi"
    assert mcfg.GRAD_MODE == "unroll"
    assert cfg.GRAD_MODE == "cg"  # base config untouched
