"""End-to-end feasibility-weighted runs on constrained_branin_currin."""

import pytest
import torch

from prmobo.benchmark.loop import run_one_method
from prmobo.config import load_config
from prmobo.problems import build_context
from prmobo.utils.sampling import sobol_dirichlet_stick_breaking

torch.set_default_dtype(torch.double)


def _run(method: str, handling: str, q: int = 1):
    cfg = load_config(extra={
        "FUNCTION_NAME": "constrained_branin_currin",
        "CONSTRAINT_HANDLING": handling, "BATCH_SIZE": q,
        "QUICK_TEST": True, "ITERATIONS": 1, "USE_OPTIMIZE_ACQF": False,
        "CANDIDATE_SET_N": 16, "METHODS": [method],
        "VERBOSE_ITERATIONS": False,
    })
    ctx = build_context(cfg)
    dirs = sobol_dirichlet_stick_breaking(
        n=cfg.N_REPRESENTATIVES, m=ctx.M, simplex_eps=cfg.SIMPLEX_EPS,
        seed=12_345, dtype=cfg.DTYPE, device=ctx.device)
    return run_one_method(method=method, init_seed=0, ctx=ctx, cfg=cfg,
                          eval_directions=dirs), ctx, cfg


@pytest.mark.parametrize("method", ["rep_ehvi", "qnehvi_nominal",
                                    "qnparego_nominal", "dir_rep_ei"])
def test_soft_mode_runs_and_records_raw_and_slack(method):
    res, ctx, cfg = _run(method, "feasibility_weighted")
    assert res["constraint_handling"] == "feasibility_weighted"
    n = res["X_final"].shape[0]
    assert res["Y_raw_final"].shape == (n, ctx.M)
    assert res["slack_final"].shape == (n, ctx.num_constraints)
    # masked view is consistent with raw + slack
    feas = (res["slack_final"] >= 0).all(dim=-1)
    ref = ctx.ref_point.cpu()
    for i in range(n):
        target = res["Y_raw_final"][i] if feas[i] else ref
        assert torch.allclose(res["Y_final"][i], target, atol=1e-8)
    assert all(torch.isfinite(torch.tensor(v))
               for v in res["ehvr_trajectory"])


def test_soft_and_masking_share_iteration0_ehvr():
    r_soft, _, _ = _run("qnehvi_nominal", "feasibility_weighted")
    r_mask, _, _ = _run("qnehvi_nominal", "masking")
    assert r_soft["initial_ehvr"] == pytest.approx(r_mask["initial_ehvr"])
    assert "Y_raw_final" not in r_mask


def test_soft_mode_with_batch():
    res, ctx, _ = _run("rep_ehvi", "feasibility_weighted", q=2)
    assert res["batch_size"] == 2
    assert res["X_final"].shape[0] == 3 + 2  # QUICK_TEST inits + q


def test_slack_scale_set_on_context():
    _, ctx, _ = _run("rep_ehvi", "feasibility_weighted")
    assert ctx.slack_scale is not None
    assert (ctx.slack_scale >= 1e-3).all()
