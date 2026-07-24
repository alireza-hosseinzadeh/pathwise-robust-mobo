"""Zeroth-order methods: ask/tell protocol sanity on ToyRobust."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
import torch

from prmobo.acquisitions.zeroth_order.cma_es import make_cma_es
from prmobo.acquisitions.zeroth_order.differential_evolution import (
    make_diff_evolution,
)
from prmobo.acquisitions.zeroth_order.nsga2 import make_nsga2
from prmobo.config import Config
from prmobo.problems import build_context


def _setup():
    cfg = Config()
    cfg.QUICK_TEST = True
    cfg.apply_quick_test_overrides()
    cfg.FUNCTION_NAME = "toy"
    cfg.REFERENCE_POINT = (-14.1951, -3.1887)
    cfg.DEVICE = "cpu"
    ctx = build_context(cfg)
    X0, Y0 = ctx.generate_initial_data(0)
    return ctx, cfg, X0, Y0


@pytest.mark.parametrize("factory",
                         [make_cma_es, make_diff_evolution, make_nsga2])
def test_ask_tell_cycle(factory):
    ctx, cfg, X0, Y0 = _setup()
    opt = factory(ctx=ctx, cfg=cfg, seed=0)
    opt.initialize(X0, Y0)
    for it in range(3):
        x = opt.ask(it)
        assert x.shape == (1, ctx.dim)
        assert float(x.min()) >= 0.0 and float(x.max()) <= 1.0
        y = ctx.eval_problem(x)
        opt.tell(x, y)
    assert opt.X.shape[0] == X0.shape[0] + 3


def test_smc_fitness_memoised_and_deterministic():
    ctx, cfg, X0, Y0 = _setup()
    opt = make_diff_evolution(ctx=ctx, cfg=cfg, seed=0)
    opt.initialize(X0, Y0)
    x = X0[0]
    f1 = opt.scalar_fitness(x)
    f2 = opt.scalar_fitness(x)
    assert f1 == f2
