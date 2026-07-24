"""Shared initial conditions: identical designs across methods & scripts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
import torch

from prmobo.benchmark.initial_conditions import (
    default_initial_conditions_path,
    get_initial_data,
)
from prmobo.config import Config
from prmobo.problems import build_context


def _cfg(tmp_path) -> Config:
    cfg = Config()
    cfg.FUNCTION_NAME = "toy"
    cfg.REFERENCE_POINT = (-14.1951, -3.1887)
    cfg.DEVICE = "cpu"
    cfg.N_INITIAL_POINTS = 3
    cfg.OUTPUT_DIR = str(tmp_path)
    return cfg


def test_lazy_creation_and_reload(tmp_path):
    cfg = _cfg(tmp_path)
    ctx = build_context(cfg)
    X1, Y1 = get_initial_data(ctx, cfg, init_seed=0)
    assert default_initial_conditions_path(ctx, cfg).exists()
    X2, Y2 = get_initial_data(ctx, cfg, init_seed=0)
    assert torch.equal(X1, X2) and torch.equal(Y1, Y2)


def test_distinct_seeds_distinct_designs(tmp_path):
    cfg = _cfg(tmp_path)
    ctx = build_context(cfg)
    X0, _ = get_initial_data(ctx, cfg, init_seed=0)
    X1, _ = get_initial_data(ctx, cfg, init_seed=1)
    assert not torch.equal(X0, X1)


def test_manifest_mismatch_raises(tmp_path):
    cfg = _cfg(tmp_path)
    ctx = build_context(cfg)
    get_initial_data(ctx, cfg, init_seed=0)
    cfg2 = _cfg(tmp_path)
    cfg2.N_INITIAL_POINTS = 5
    cfg2.INITIAL_CONDITIONS_FILE = str(
        default_initial_conditions_path(ctx, cfg))
    ctx2 = build_context(cfg2)
    with pytest.raises(ValueError):
        get_initial_data(ctx2, cfg2, init_seed=0)
