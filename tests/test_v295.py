"""v2.9.5: ERGO-II (hypervolume over the mean-variance front) and its place in the stage configs."""
import json
import runpy
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
torch = pytest.importorskip("torch")
pytest.importorskip("botorch")

from prmobo.acquisitions.literature import MeanVarianceObjectives, get_ergo2_ehvi  # noqa: E402
from prmobo.acquisitions.registry import resolve_method  # noqa: E402
from prmobo.benchmark.initial_conditions import get_initial_data  # noqa: E402
from prmobo.config import load_config  # noqa: E402
from prmobo.models import build_and_fit_model  # noqa: E402
from prmobo.problems import build_context  # noqa: E402


def test_moment_objectives_are_mean_then_minus_variance():
    S, q, n_w, M = 3, 2, 5, 2
    samples = torch.randn(S, q * n_w, M + 1, dtype=torch.double)             # one constraint output to drop
    obj = MeanVarianceObjectives(n_w=n_w, M=M)
    out = obj(samples)
    assert out.shape == (S, q, 2 * M)
    Y = samples[..., :M].view(S, q, n_w, M)
    assert torch.allclose(out[..., :M], Y.mean(dim=-2))
    assert torch.allclose(out[..., M:], -Y.var(dim=-2))


@pytest.fixture(scope="module")
def state():
    cfg = load_config(ROOT / "configs" / "canonical_gmm3.json").with_overrides({
        "CONFIG_NAME": "ergo2_test", "MC_SAMPLES_ACQ": 8, "N_W_MODEL": 8, "OPT_RAW_SAMPLES": 8,
        "OPT_NUM_RESTARTS": 2, "OPT_MAXITER": 5, "GP_FIT_MAXITER": 5, "DEVICE": "cpu",
        "EVAL_REALIZED_RISK": False, "REFERENCE_POINT_CHECK": False})
    ctx = build_context(cfg)
    X, Y = get_initial_data(ctx=ctx, cfg=cfg, init_seed=0)
    return cfg, ctx, X.to(**ctx.tkwargs), Y.to(**ctx.tkwargs)


def test_ergo2_ehvi_reference_point_has_2M_entries_and_negative_variance_refs(state):
    cfg, ctx, X, Y = state
    spec, mcfg = resolve_method("ergo2_ehvi", cfg)
    model = build_and_fit_model(train_x=X, train_y=Y, ctx=ctx, cfg=mcfg, model_kind=spec.model_kind, seed=0, iteration=0)
    acq = get_ergo2_ehvi(model, X, ctx, mcfg, seed=0)
    ref = torch.as_tensor(acq.ref_point)
    M = int(ctx.M)
    assert ref.numel() == 2 * M and torch.allclose(ref[:M].to(ctx.ref_point), ctx.ref_point) and (ref[M:] < 0).all()
    assert acq.alpha == pytest.approx(mcfg.ERGO2_EHVI_ALPHA)                   # M = 3: six outcomes, approximate partitioning
    with torch.no_grad():
        v = acq(X[:2].unsqueeze(-2))
    assert v.shape[0] == 2 and torch.isfinite(v).all()


def test_stage_generator_places_ergo2_ehvi_on_every_masking_problem(tmp_path, monkeypatch, capsys):
    (tmp_path / "configs").mkdir()
    for stem in ("gmm2", "gmm4", "dtlz2_m3", "bnh_soft"):
        shutil.copy(ROOT / "configs" / f"canonical_{stem}.json", tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["make_pshi_configs.py", "--seeds", "2", "--iterations", "3"])
    runpy.run_path(str(ROOT / "scripts" / "make_pshi_configs.py"), run_name="__main__")
    assert "4 stage-2 configs written" in capsys.readouterr().out
    m = {stem: json.load(open(tmp_path / "configs" / f"pshi_{stem}.json"))["METHODS"] for stem in ("gmm2", "gmm4", "dtlz2_m3", "bnh_soft")}
    assert "ergo2_ehvi" in m["gmm2"] and "ergo2_ehvi" in m["dtlz2_m3"] and "ergo2_ehvi" in m["gmm4"]
    assert "ergo2_ehvi" not in m["bnh_soft"]                                     # no feasibility weighting, like the NEHVI forms
    v297 = ["sparego_norm", "rmobo_iu_al", "bbox_inatsu_mm", "mars_multi_norm", "path_ehvi_cs", "mars_ucb_chv",
            "mars_ts_path", "expectation_nehvi_1path_crn", "mvar_nehvi_1path_crn"]
    assert [x for x in m["gmm2"] if x not in v297][-1] == "ergo2_ehvi"          # appended after the campaign's methods
