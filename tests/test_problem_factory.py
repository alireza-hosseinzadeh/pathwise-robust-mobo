"""Problem factory: many-objective DTLZ names and the multiplicative GMM law."""
import json
import runpy
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prmobo.problems import get_problem_from_name  # noqa: E402


@pytest.mark.parametrize("name,M,d", [("dtlz2_m3", 3, 7), ("dtlz7_m3", 3, 7), ("dtlz4_m4", 4, 8)])
def test_dtlz_many_objective_names(name, M, d):
    p = get_problem_from_name(name)
    assert p.num_objectives == M and p.dim == d
    X = torch.rand(4, d, dtype=torch.float64)
    assert p(X).shape == (4, M)


def test_dtlz_two_objective_name_unchanged():
    p = get_problem_from_name("dtlz2")
    assert p.num_objectives == 2 and p.dim == 6


def test_gmm2_mul_is_multiplicative(monkeypatch):
    """x + noise(x) == x * xi with xi ~ N(1, 0.07^2): the ratio noise / x has
    the same spread whatever x is, and no design is shifted off the domain."""
    from prmobo.config import parse_args_and_load_config
    from prmobo.problems import build_context

    monkeypatch.setattr(sys, "argv", ["x", str(ROOT / "configs" / "canonical_gmm2_mul.json")])
    cfg = parse_args_and_load_config()
    cfg.DEVICE = "cpu"             # login nodes can report a GPU they will not lend
    cfg.REFERENCE_POINT_CHECK = False
    ctx = build_context(cfg)
    law = ctx.get_perturbations(n_w=256, seed=3)
    assert callable(law)
    X = torch.tensor([[0.2, 0.9], [0.8, 0.3]], dtype=torch.float64)
    ratio = law(X) / X.unsqueeze(-2)              # n_w draws of xi - 1 per design
    std = ratio.std(dim=-2)
    assert torch.allclose(std, torch.full_like(std, 0.07), atol=0.01)
    assert torch.allclose(ratio.mean(dim=-2), torch.zeros_like(std), atol=0.02)
    Y = ctx.exact_noisy_outcomes(X[0], 64, 0)
    assert float(Y.std()) > 1e-3               # outcomes vary; not the clamped corner


def test_stage2_generator_lists_new_problems(tmp_path, monkeypatch, capsys):
    """Run the generator in this process, in a scratch copy of configs/.

    In-process on purpose: a child interpreter started from pytest inherits
    MKL_THREADING_LAYER=INTEL, which mkl-service sets when numpy loads in the
    parent, and then aborts if torch has loaded libgomp first (seen on CSF3)."""
    import shutil
    work = tmp_path / "configs"; work.mkdir()
    for f in (ROOT / "configs").glob("canonical_*.json"):
        shutil.copy(f, work / f.name)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["make_pshi_configs.py", "--seeds", "2", "--iterations", "3"])
    runpy.run_path(str(ROOT / "scripts" / "make_pshi_configs.py"), run_name="__main__")
    assert "54 stage-2 configs written" in capsys.readouterr().out
    for stem in ("gmm2_mul", "dtlz1_m3", "dtlz2_m3", "dtlz3_m3", "dtlz4_m3", "dtlz5_m3", "dtlz7_m3"):
        c = json.load(open(work / f"pshi_{stem}.json"))
        assert "pshi_jcvar" in c["METHODS"] and "mars" in c["METHODS"]
        assert "mvar_nehvi" not in c["METHODS"] and "mvar_nehvi_1path" in c["METHODS"]   # over the memory budget (v2.9.3)
    # compute budget from the pre-campaign probe: path_ehvi only off car_side_impact
    assert "path_ehvi" not in json.load(open(work / "pshi_car_side_impact.json"))["METHODS"]
    assert "path_ehvi" in json.load(open(work / "pshi_gmm4.json"))["METHODS"]


def test_soft_configs_exclude_methods_the_registry_rejects(tmp_path, monkeypatch, capsys):
    """Every method a feasibility-weighted config lists must be allowed by the registry there."""
    import shutil
    from prmobo.acquisitions.registry import resolve_method
    from prmobo.config import load_config
    work = tmp_path / "configs"; work.mkdir()
    for f in (ROOT / "configs").glob("canonical_*.json"):
        shutil.copy(f, work / f.name)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["make_pshi_configs.py", "--seeds", "2", "--iterations", "3"])
    runpy.run_path(str(ROOT / "scripts" / "make_pshi_configs.py"), run_name="__main__")
    soft = sorted(work.glob("pshi_*_soft.json"))
    assert len(soft) == 9
    for f in soft:
        cfg = load_config(f)
        for m in cfg.METHODS:
            spec, _ = resolve_method(m, cfg)
            assert spec.constraint_aware or spec.is_model_free or spec.factory is None, (f.name, m)
        assert "sparego" not in cfg.METHODS
    for f in work.glob("pshi_*.json"):
        assert "mvar_nehvi" not in json.load(open(f))["METHODS"]
