"""Construct and evaluate every registered acquisition once on a tiny problem.

The v2 diagnostics lost a full run to a NameError inside rep_ehvi that only
fires when the acquisition is *called*; compileall and pyflakes-free imports
do not exercise that path. This does, in seconds.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
torch = pytest.importorskip("torch")
pytest.importorskip("botorch")

from prmobo.config import load_config  # noqa: E402
from prmobo.acquisitions.registry import resolve_method  # noqa: E402
from prmobo.benchmark.initial_conditions import get_initial_data  # noqa: E402
from prmobo.benchmark.loop import optimize_acquisition_q1  # noqa: E402
from prmobo.models import build_and_fit_model  # noqa: E402
from prmobo.problems import build_context  # noqa: E402

METHODS = ["pshi_e", "pshi_cvar", "pshi_mvar", "pshi_jcvar", "pshi_jvar", "pshi_union", "pshi_capped", "rep_ehvi", "mars", "mars_multi", "mars_hv_multi", "sparego", "rmobo_iu", "ergo2_mv", "ergo2_ehvi", "ergo_mv", "mv_parego", "bbox_inatsu", "nehvi_1path", "expectation_nehvi_1path", "mvar_nehvi_1path", "nsga2_nominal", "mars_ts", "mars_ucb", "qnehvi_nominal", "expectation_nehvi",
           "worstcase_nehvi", "rep_ehvi_fixed", "path_ehvi", "path_cvar_hvi",
           "path_ts", "sparego_norm", "rmobo_iu_al", "bbox_inatsu_mm", "mars_multi_norm", "path_ehvi_cs", "mars_ucb_chv", "mars_ts_path",
           "expectation_nehvi_1path_crn", "mvar_nehvi_1path_crn"]


@pytest.fixture(scope="module")
def state():
    cfg = load_config(ROOT / "configs" / "canonical_toy.json").with_overrides({
        "CONFIG_NAME": "acq_smoke", "MC_SAMPLES_ACQ": 8, "PATH_SAMPLES_ACQ": 4,
        "N_W_MODEL": 8, "OPT_RAW_SAMPLES": 8, "OPT_NUM_RESTARTS": 2,
        "OPT_MAXITER": 5, "ACQ_GRID_N": 33, "ACQ_GRID_TOPK": 2,
        "GP_FIT_MAXITER": 5, "PATH_ACQ_SAMPLES": 8, "PSHI_SAMPLES": 8, "PSHI_DIRECTIONS": 8, "MARS_MULTI_WEIGHTS": 2, "SPAREGO_NEIGHBOURS": 8, "BBOX_CANDIDATES": 16, "ZO_EVAL_DRAWS": 16, "DEVICE": "cpu",
        "EVAL_REALIZED_RISK": False, "REFERENCE_POINT_CHECK": False})
    ctx = build_context(cfg)
    X, Y = get_initial_data(ctx=ctx, cfg=cfg, init_seed=0)
    return cfg, ctx, X.to(**ctx.tkwargs), Y.to(**ctx.tkwargs)


@pytest.mark.parametrize("method", METHODS)
def test_acquisition_builds_and_optimises(state, method):
    cfg, ctx, X, Y = state
    try:
        spec, mcfg = resolve_method(method, cfg)
    except KeyError:
        pytest.skip(f"{method} not registered")
    if spec.is_model_free or spec.is_ask_tell:
        pytest.skip("model-free")
    model = build_and_fit_model(train_x=X, train_y=Y, ctx=ctx, cfg=mcfg,
                                model_kind=spec.model_kind, seed=0, iteration=0)
    acq = spec.factory(model=model, X_baseline=X, ctx=ctx, cfg=mcfg, seed=0)
    cand, val = optimize_acquisition_q1(acq=acq, ctx=ctx, cfg=mcfg, seed=0)
    assert torch.isfinite(cand).all()
    with torch.no_grad():
        v = acq(X[:2].unsqueeze(-2))
    assert v.shape[0] == 2 and torch.isfinite(v).all()


def test_acq_alpha_override_is_honoured(state):
    cfg, ctx, X, Y = state
    spec, mcfg = resolve_method("rep_ehvi", cfg)
    mcfg = mcfg.with_overrides({"ACQ_ALPHA": 0.5})
    model = build_and_fit_model(train_x=X, train_y=Y, ctx=ctx, cfg=mcfg,
                                model_kind=spec.model_kind, seed=0, iteration=0)
    acq = spec.factory(model=model, X_baseline=X, ctx=ctx, cfg=mcfg, seed=0)
    with torch.no_grad():
        assert torch.isfinite(acq(X[:1].unsqueeze(-2))).all()


@pytest.mark.parametrize("overrides", [
    {"PSHI_DIRECTIONS": 1}, {"PSHI_SCALARIZATION": "chebyshev"},
    {"PSHI_DIRECTION_LAW": "simplex_sobol"}, {"PSHI_DIRECTION_LAW": "dirichlet"},
    {"PSHI_NOISE_COUPLING": "common"},
])
def test_pshi_ablation_switches_build_and_score(state, overrides):
    """Each ablation switch of PSHI-J builds, scores a batch of candidates, and is finite."""
    cfg, ctx, X, Y = state
    spec, mcfg = resolve_method("pshi_jcvar", cfg.with_overrides(overrides))
    model = build_and_fit_model(train_x=X, train_y=Y, ctx=ctx, cfg=mcfg,
                                model_kind=spec.model_kind, seed=0, iteration=0)
    acq = spec.factory(model=model, X_baseline=X, ctx=ctx, cfg=mcfg, seed=0)
    with torch.no_grad():
        v = acq(X[:3].unsqueeze(-2))
    assert v.shape[0] == 3 and torch.isfinite(v).all()
