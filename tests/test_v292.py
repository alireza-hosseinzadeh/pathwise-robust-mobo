"""v2.9.2: the rank-deficient noise law, PSHI-tau (the capped form) and the new generators."""
import json
import math
import runpy
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
torch = pytest.importorskip("torch")
pytest.importorskip("botorch")

from prmobo.config import Config, load_config  # noqa: E402
from prmobo.hv.scalarization import RISK_FORMS, c_M, capped_mean, cvar_lower, var_lower  # noqa: E402
from prmobo.problems import build_context, rank_deficient_basis, rank_deficient_perturbations  # noqa: E402


# ---------------------------------------------------------------------------
# the noise law
# ---------------------------------------------------------------------------

def _bounds(d):
    b = torch.zeros(2, d, dtype=torch.double); b[1] = 1.0
    return b


@pytest.mark.parametrize("basis", ["axes", "random"])
def test_rank_deficient_basis_is_orthonormal(basis):
    B = rank_deficient_basis(6, 2, basis=basis, basis_seed=3)
    assert B.shape == (2, 6)
    assert torch.allclose(B @ B.T, torch.eye(2, dtype=torch.double), atol=1e-12)
    assert torch.equal(B, rank_deficient_basis(6, 2, basis=basis, basis_seed=3))   # a frame of the config, not of the draw


def test_rank_deficient_law_has_the_stated_rank_and_the_stated_scale():
    tk = {"dtype": torch.double, "device": torch.device("cpu")}
    xi = rank_deficient_perturbations(n_w=4096, dim=6, bounds=_bounds(6), seed=11, tkwargs=tk,
                                      std_dev=0.05, rank=2, basis="random", basis_seed=0)
    assert xi.shape == (4096, 6)
    C = xi.T @ xi / 4096
    ev = torch.linalg.eigvalsh(C)
    assert int((ev > 1e-6).sum()) == 2                                    # support of dimension 2
    assert torch.allclose(ev[-2:], torch.full((2,), 0.05 ** 2, dtype=torch.double), rtol=0.05)   # sigma along each spanning direction


def test_full_rank_axes_law_is_the_isotropic_law():
    from botorch.utils.sampling import draw_sobol_normal_samples
    tk = {"dtype": torch.double, "device": torch.device("cpu")}
    xi = rank_deficient_perturbations(n_w=64, dim=3, bounds=_bounds(3), seed=5, tkwargs=tk,
                                      std_dev=0.1, rank=3, basis="axes")
    base = draw_sobol_normal_samples(d=3, n=64, seed=5, **tk) * 0.1
    assert torch.allclose(xi, base)


def test_rank_law_through_the_context_and_the_evaluation():
    cfg = load_config(ROOT / "configs" / "canonical_dtlz2.json")
    cfg.DEVICE = "cpu"; cfg.REFERENCE_POINT_CHECK = False
    cfg.PERTURBATION_KWARGS = {"method": "sobol-normal-rank", "std_dev": 0.05, "rank": 1, "basis": "random", "basis_seed": 0}
    ctx = build_context(cfg)
    xi = ctx.get_perturbations(n_w=256, seed=1)
    assert tuple(xi.shape) == (256, ctx.dim)
    assert torch.linalg.matrix_rank(xi, atol=1e-9) == 1
    Y = ctx.exact_noisy_outcomes(torch.full((ctx.dim,), 0.5, dtype=torch.double), 32, 0)
    assert Y.shape == (32, 2) and bool(torch.isfinite(Y).all())
    with pytest.raises(ValueError):
        cfg.PERTURBATION_KWARGS = {"method": "sobol-normal-rank", "std_dev": 0.05, "rank": ctx.dim + 1}
        build_context(cfg).get_perturbations(n_w=4, seed=0)


# ---------------------------------------------------------------------------
# the capped form
# ---------------------------------------------------------------------------

def test_capped_mean_identity_with_cvar_and_var():
    """E[min(H, q)] = (1 - alpha) CVaR_alpha + alpha q at q = VaR_alpha (supplement, Theorem S4.1)."""
    v = torch.arange(1.0, 11.0, dtype=torch.double).unsqueeze(0)          # n = 10, alpha = 0.8: k = 2
    q = float(var_lower(v, 0.8, dim=1)); cv = float(cvar_lower(v, 0.8, dim=1))
    assert q == 3.0 and cv == 1.5
    assert math.isclose(float(capped_mean(v, q, dim=1)), 0.2 * cv + 0.8 * q)
    assert math.isclose(float(capped_mean(v, float("inf"), dim=1)), float(v.mean()))
    assert float(capped_mean(v, 0.5, dim=1)) == 0.5
    assert "capped" in RISK_FORMS


def test_capped_objective_is_submodular_on_sampled_builds():
    """F(X) = mean_s min(c_M mean_l max_{i in X} S_sil, tau) is submodular in X for every fixed tau."""
    g = torch.Generator().manual_seed(7)
    S = torch.rand(64, 8, 12, generator=g, dtype=torch.double)             # builds x designs x directions
    cM = c_M(2)

    def F(idx, tau):
        if not idx:
            return 0.0
        H = cM * S[:, list(idx), :].max(dim=1).values.mean(dim=1)          # per-build volume
        return float(capped_mean(H.unsqueeze(0), tau, dim=1))

    worst = 0.0
    for trial in range(300):
        perm = torch.randperm(8, generator=g).tolist()
        a = set(perm[:int(torch.randint(0, 4, (1,), generator=g))])
        b = a | set(perm[4:4 + int(torch.randint(0, 4, (1,), generator=g))])
        x = perm[7]
        tau = float(torch.rand(1, generator=g)) * cM
        worst = max(worst, (F(b | {x}, tau) - F(b, tau)) - (F(a | {x}, tau) - F(a, tau)))
    assert worst <= 1e-12


def _toy_state(tmp_path, overrides):
    from prmobo.acquisitions.registry import resolve_method
    from prmobo.benchmark.initial_conditions import get_initial_data
    from prmobo.models import build_and_fit_model
    cfg = load_config(ROOT / "configs" / "smoke_pshi_toy.json").with_overrides({
        "DEVICE": "cpu", "GP_FIT_MAXITER": 5, "PSHI_SAMPLES": 16, "PSHI_DIRECTIONS": 16,
        "EVAL_REALIZED_RISK": False, "REFERENCE_POINT_CHECK": False, "OUTPUT_DIR": str(tmp_path), **overrides})
    spec, mcfg = resolve_method("pshi_capped", cfg)
    ctx = build_context(mcfg)
    X, Y = get_initial_data(ctx=ctx, cfg=mcfg, init_seed=0)
    X, Y = X.to(**ctx.tkwargs), Y.to(**ctx.tkwargs)
    model = build_and_fit_model(train_x=X, train_y=Y, ctx=ctx, cfg=mcfg, model_kind=spec.model_kind, seed=0, iteration=0)
    return spec, mcfg, ctx, X, model


def test_capped_acquisition_brackets_between_zero_and_the_risk_neutral_gain(tmp_path):
    from prmobo.acquisitions.pshi import PSHIAcquisition
    spec, mcfg, ctx, X, model = _toy_state(tmp_path, {})
    cand = torch.linspace(0.05, 0.95, 7, dtype=torch.double).view(7, 1, 1)
    capped = PSHIAcquisition(model, X, ctx, mcfg, seed=0, risk="capped")
    mean = PSHIAcquisition(model, X, ctx, mcfg, seed=0, risk="mean")
    assert math.isfinite(capped.tau) and capped.tau > 0.0               # the cap is the incumbent's own quantile
    assert math.isclose(capped.tau, float(var_lower(capped.H0.unsqueeze(0), 0.9, dim=1)))
    with torch.no_grad():
        vc, vm = capped(cand), mean(cand)
    assert vc.shape == (7,) and bool(torch.isfinite(vc).all())
    assert bool((vc >= -1e-12).all()) and bool((vc <= vm + 1e-12).all())


def test_capped_acquisition_with_a_huge_cap_is_the_risk_neutral_form(tmp_path):
    from prmobo.acquisitions.pshi import PSHIAcquisition
    spec, mcfg, ctx, X, model = _toy_state(tmp_path, {"PSHI_CAP_MULT": 1e9})
    cand = torch.linspace(0.05, 0.95, 7, dtype=torch.double).view(7, 1, 1)
    capped = PSHIAcquisition(model, X, ctx, mcfg, seed=0, risk="capped")
    mean = PSHIAcquisition(model, X, ctx, mcfg, seed=0, risk="mean")
    with torch.no_grad():
        assert torch.allclose(capped(cand), mean(cand), atol=1e-10)


def test_cap_quantile_override_and_registry(tmp_path):
    from prmobo.acquisitions.pshi import PSHIAcquisition
    from prmobo.acquisitions.registry import available_methods
    assert "pshi_capped" in available_methods()
    spec, mcfg, ctx, X, model = _toy_state(tmp_path, {"PSHI_CAP_QUANTILE": 0.5, "PSHI_CAP_MULT": 2.0})
    acq = PSHIAcquisition(model, X, ctx, mcfg, seed=0, risk="capped")
    assert math.isclose(acq.tau, 2.0 * float(var_lower(acq.H0.unsqueeze(0), 0.5, dim=1)))
    assert Config().PSHI_CAP_QUANTILE is None and Config().PSHI_CAP_MULT == 1.0


def test_capped_runs_one_iteration_under_rank_deficient_noise(tmp_path):
    """The two new pieces together: PSHI-tau on gmm2 (d = 2, M = 2) with rank-1 noise."""
    from prmobo.benchmark.loop import run_one_method
    from prmobo.utils.sampling import sobol_dirichlet_stick_breaking
    cfg = load_config(ROOT / "configs" / "smoke_pshi_gmm2.json").with_overrides({
        "DEVICE": "cpu", "ITERATIONS": 1, "GP_FIT_MAXITER": 5, "PSHI_SAMPLES": 8, "PSHI_DIRECTIONS": 8,
        "OPT_RAW_SAMPLES": 8, "OPT_NUM_RESTARTS": 2, "OPT_MAXITER": 5, "EVAL_REALIZED_DRAWS": 16,
        "EVAL_NOISE_SAMPLES": 16, "N_REPRESENTATIVES": 2, "OUTPUT_DIR": str(tmp_path), "REFERENCE_POINT_CHECK": False,
        "PERTURBATION_KWARGS": {"method": "sobol-normal-rank", "std_dev": 0.05, "rank": 1, "basis": "axes"}})
    ctx = build_context(cfg)
    eval_dirs = sobol_dirichlet_stick_breaking(n=cfg.N_REPRESENTATIVES, m=ctx.M, simplex_eps=cfg.SIMPLEX_EPS,
                                               seed=12345, dtype=cfg.DTYPE, device=ctx.device)
    res = run_one_method(method="pshi_capped", init_seed=0, run_seed=0, ctx=ctx, cfg=cfg, eval_directions=eval_dirs)
    assert res["X_final"].shape[0] == cfg.N_INITIAL_POINTS + 1
    assert math.isfinite(res["final_ehvr_realized_cvar"])


# ---------------------------------------------------------------------------
# the generators and the audit
# ---------------------------------------------------------------------------

def _scratch_configs(tmp_path, stems):
    work = tmp_path / "configs"; work.mkdir()
    for stem in stems:
        c = json.load(open(ROOT / "configs" / f"canonical_{stem}.json"))
        c.update({"CONFIG_NAME": f"pshi_{stem}", "N_SEEDS": 2, "ITERATIONS": 3, "BATCH_SIZE": 1,
                  "METHODS": ["pshi_jcvar", "pshi_e", "mars", "qnehvi_nominal", "expectation_nehvi", "random"],
                  "EVAL_REALIZED_RISK": True, "EVAL_REALIZED_DRAWS": 16})
        json.dump(c, open(work / f"pshi_{stem}.json", "w"))
    return work


def test_regime_generator_writes_rank_deficient_arms(tmp_path, monkeypatch, capsys):
    work = _scratch_configs(tmp_path, ["dtlz2", "dtlz2_m3", "toy"])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["make_regime_configs.py", "--problems", "dtlz2,dtlz2_m3,toy", "--seeds", "2"])
    runpy.run_path(str(ROOT / "scripts" / "make_regime_configs.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "3 regime configs written" in out and "skip toy" in out              # toy: d = 1 < M
    c = json.load(open(work / "reg_dtlz2_m3_r1.json"))
    assert c["PERTURBATION_KWARGS"]["method"] == "sobol-normal-rank" and c["PERTURBATION_KWARGS"]["rank"] == 1
    assert c["METHODS"] == ["pshi_jcvar", "pshi_e", "mars", "expectation_nehvi", "qnehvi_nominal"]
    assert c["N_SEEDS"] == 2 and c["CONFIG_NAME"] == "reg_dtlz2_m3_r1"
    assert (work / "reg_dtlz2_m3_r2.json").exists() and (work / "reg_dtlz2_r1.json").exists()
    assert not (work / "reg_dtlz2_r2.json").exists()                           # M = 2: only r = 1
    cfg = load_config(work / "reg_dtlz2_m3_r1.json"); cfg.DEVICE = "cpu"; cfg.REFERENCE_POINT_CHECK = False
    ctx = build_context(cfg)
    assert torch.linalg.matrix_rank(ctx.get_perturbations(n_w=64, seed=0), atol=1e-9) == 1


def test_capped_generator_pairs_with_the_campaign(tmp_path, monkeypatch, capsys):
    work = _scratch_configs(tmp_path, ["gmm2", "toy"])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["make_capped_configs.py", "--problems", "gmm2,toy", "--variants", "capped,capped_q", "--seeds", "2"])
    runpy.run_path(str(ROOT / "scripts" / "make_capped_configs.py"), run_name="__main__")
    assert "4 PSHI-tau configs written" in capsys.readouterr().out
    c = json.load(open(work / "abl_pshi_capped_q_gmm2.json"))
    assert c["METHODS"] == ["pshi_capped"] and c["PSHI_CAP_QUANTILE"] == 0.5 and c["N_SEEDS"] == 2
    base = json.load(open(work / "pshi_gmm2.json"))
    assert c["REFERENCE_POINT"] == base["REFERENCE_POINT"] and c["N_INITIAL_POINTS"] == base["N_INITIAL_POINTS"]
    load_config(work / "abl_pshi_capped_gmm2.json")                             # every key is a Config field


def test_realizability_audit_separates_the_regimes(tmp_path, monkeypatch, capsys):
    """Full-rank noise on DTLZ2 (r >= M): the MVaR vertices are attainable outcomes (optimised distance ~ 0);
    rank-1 noise on the same designs (r = M - 1): they are not."""
    work = _scratch_configs(tmp_path, ["dtlz2"])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["make_regime_configs.py", "--problems", "dtlz2", "--seeds", "2"])
    runpy.run_path(str(ROOT / "scripts" / "make_regime_configs.py"), run_name="__main__")
    for stem in ("pshi_dtlz2", "reg_dtlz2_r1"):
        c = json.load(open(work / f"{stem}.json"))
        c["OUTPUT_DIR"] = str(tmp_path / "out"); c["REFERENCE_POINT_CHECK"] = False
        json.dump(c, open(work / f"{stem}.json", "w"))
    # the audit resolves configs/ relative to the package root: point it at the scratch copy
    ns = runpy.run_path(str(ROOT / "scripts" / "realizability_audit.py"), run_name="not_main")
    ns["audit_config"].__globals__["ROOT"] = tmp_path          # run_path returns a copy of the globals
    rows = {stem: ns["audit_config"](stem, 3, 1024, 128, 24, 200, 0.05, 0.01, 424_242)["summary"]
            for stem in ("pshi_dtlz2", "reg_dtlz2_r1")}
    full, deficient = rows["pshi_dtlz2"], rows["reg_dtlz2_r1"]
    assert full["regime"] == "r>=M" and deficient["regime"] == "r=M-1"
    assert full["fraction_attainable"] > 0.9 and full["optimised_distance"] < 0.01
    assert deficient["fraction_attainable"] < 0.1 and deficient["optimised_distance"] > 10 * full["optimised_distance"]
    assert deficient["nn_distance"] >= deficient["optimised_distance"] - 1e-9       # the optimisation only improves


# ---------------------------------------------------------------------------
# v2.9.4: the ablation generator on the whole suite, one variant at a time
# ---------------------------------------------------------------------------

def test_ablation_generator_all_problems_one_variant(tmp_path, monkeypatch, capsys):
    work = _scratch_configs(tmp_path, ["gmm2", "toy"])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["make_ablation_configs.py", "--all-problems", "--variants", "common", "--seeds", "2"])
    runpy.run_path(str(ROOT / "scripts" / "make_ablation_configs.py"), run_name="__main__")
    assert "2 ablation configs written" in capsys.readouterr().out
    c = json.load(open(work / "abl_pshi_common_gmm2.json"))
    assert c["METHODS"] == ["pshi_jcvar"] and c["PSHI_NOISE_COUPLING"] == "common" and c["N_SEEDS"] == 2
    assert c["CONFIG_NAME"] == "abl_pshi_common_gmm2" and not (work / "abl_pshi_L1_gmm2.json").exists()
    base = json.load(open(work / "pshi_gmm2.json"))
    assert c["REFERENCE_POINT"] == base["REFERENCE_POINT"] and c["N_INITIAL_POINTS"] == base["N_INITIAL_POINTS"]
    load_config(work / "abl_pshi_common_toy.json")                               # every key is a Config field


def test_ablation_generator_rejects_an_unknown_variant(tmp_path, monkeypatch):
    _scratch_configs(tmp_path, ["gmm2"])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["make_ablation_configs.py", "--problems", "gmm2", "--variants", "common,nosuch"])
    with pytest.raises(SystemExit, match="unknown variant"):
        runpy.run_path(str(ROOT / "scripts" / "make_ablation_configs.py"), run_name="__main__")
