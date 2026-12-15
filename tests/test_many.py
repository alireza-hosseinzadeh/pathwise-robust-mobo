"""The many-objective study (v2.10.0, extended in v2.11.0): problems, exact hypervolume, the
qNEHVI partitioning level, NEHVI beyond eight objectives, the rescaled radial estimates, the
configuration generator, the probe, the read-out and (v2.11.1) the Python of the jobs.

    sbatch slurm/run_tool.slurm -m pytest tests/test_many.py -q      # on CSF3 (never on a login node)

The comparisons with pymoo run where pymoo is installed (the checks were made with pymoo 0.6.2
when the problems were written) and are skipped elsewhere; every other check needs only the
package's own environment plus moocore.
"""
import importlib.util
import json
import math
import os
import re
import runpy
import shutil
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prmobo.problems import get_problem_from_name  # noqa: E402

D = torch.double


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rand(n, d, seed=0):
    return torch.rand(n, d, generator=torch.Generator().manual_seed(seed), dtype=D)


# ---------------------------------------------------------------------------
# problems
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name,M,d,C", [("dtlz1_m5", 5, 9, 0), ("dtlz2_m8", 8, 12, 0), ("dtlz7_m8", 8, 12, 0),
                                        ("dtlz4c_m5", 5, 9, 0), ("dtlz4c_m8", 8, 12, 0), ("c2dtlz2_m5", 5, 9, 1),
                                        ("c2dtlz2_m8", 8, 12, 1), ("polygon_m5", 5, 2, 0), ("polygon_m8", 8, 2, 0),
                                        ("re61", 6, 3, 0), ("re61n", 6, 3, 0), ("re91", 9, 7, 0), ("re91n", 9, 7, 0),
                                        ("polygon_m10", 10, 2, 0), ("dtlz2_m10", 10, 14, 0), ("invdtlz1_m5", 5, 9, 0),
                                        ("invdtlz1_m10", 10, 14, 0), ("cvxdtlz2_m10", 10, 14, 0), ("sdtlz2_m5", 5, 9, 0),
                                        ("wfg1_m5", 5, 8, 0), ("wfg2_m5", 5, 8, 0), ("wfg3_m5", 5, 8, 0),
                                        ("wfg9_m5", 5, 8, 0), ("wfg4_m10", 10, 13, 0)])
def test_names_resolve(name, M, d, C):
    p = get_problem_from_name(name).to(dtype=D)
    assert p.num_objectives == M and p.dim == d
    assert int(getattr(p, "num_constraints", 0) or 0) == C
    from botorch.utils.transforms import unnormalize
    X = unnormalize(_rand(7, d), p.bounds)
    assert p(X).shape == (7, M) and torch.isfinite(p(X)).all()


def test_paper_names_unchanged():
    """dtlz4_m3 stays BoTorch's DTLZ4 (which is DTLZ2) and c2dtlz2 stays BoTorch's C2DTLZ2."""
    X = _rand(50, 7)
    a, b = get_problem_from_name("dtlz4_m3"), get_problem_from_name("dtlz2_m3")
    assert torch.equal(a(X), b(X))
    from botorch.test_functions.multi_objective import C2DTLZ2
    assert type(get_problem_from_name("c2dtlz2")) is C2DTLZ2
    with pytest.raises(ValueError):
        get_problem_from_name("c2dtlz2_m2")       # the source's form is defined here for M >= 3 only


@pytest.mark.parametrize("M", [5, 8])
def test_dtlz4_corrected_is_dtlz2_of_the_powered_inputs(M):
    """f(x) = DTLZ2(x') with x'_i = x_i ** 100 for the M - 1 position variables."""
    X = _rand(200, M + 4, seed=M)
    Xp = X.clone()
    Xp[:, : M - 1] = X[:, : M - 1] ** 100
    assert torch.allclose(get_problem_from_name(f"dtlz4c_m{M}")(X), get_problem_from_name(f"dtlz2_m{M}")(Xp),
                          rtol=1e-12, atol=1e-14)
    # and BoTorch's DTLZ4 is not that function
    assert not torch.allclose(get_problem_from_name(f"dtlz4_m{M}")(X), get_problem_from_name(f"dtlz4c_m{M}")(X))


@pytest.mark.parametrize("M", [3, 5, 8])
def test_c2dtlz2_is_jain_and_deb(M):
    """The constraint of Jain and Deb (2014), written out independently: r = 0.4 at M = 3, else 0.5."""
    p = get_problem_from_name(f"c2dtlz2_m{M}")
    X = _rand(500, M + 4, seed=10 + M)
    f = -p(X)                                         # minimisation values
    r = 0.4 if M == 3 else 0.5
    v1 = torch.stack([(f[:, i] - 1) ** 2 + (f ** 2).sum(-1) - f[:, i] ** 2 - r * r for i in range(M)], -1).min(-1).values
    v2 = ((f - 1 / math.sqrt(M)) ** 2).sum(-1) - r * r
    assert torch.allclose(p.evaluate_slack(X)[:, 0], -torch.minimum(v1, v2), atol=1e-12)
    assert torch.allclose(f, -get_problem_from_name(f"dtlz2_m{M}")(X))   # the objectives are DTLZ2's
    frac = float((p.evaluate_slack(X) >= 0).double().mean())
    assert 0.05 < frac < 0.5


@pytest.mark.parametrize("M", [5, 8])
def test_polygon(M):
    p = get_problem_from_name(f"polygon_m{M}").to(dtype=D)
    V = p.vertices
    assert torch.allclose(V.norm(dim=-1), torch.ones(M, dtype=D))
    ang = torch.atan2(V[:, 1], V[:, 0])
    want = torch.tensor([math.pi / 2 - 2 * math.pi * (m + 1) / M for m in range(M)], dtype=D)
    assert torch.allclose(torch.remainder(ang - want + math.pi, 2 * math.pi) - math.pi, torch.zeros(M, dtype=D), atol=1e-12)
    f = -p(torch.zeros(1, 2, dtype=D))
    assert torch.allclose(f, torch.ones(1, M, dtype=D))                  # the centre is at distance 1 from every vertex
    f0 = -p(V[:1])
    assert float(f0[0, 0]) == pytest.approx(0.0, abs=1e-12)
    assert torch.allclose(p.bounds, torch.tensor([[-1.5, -1.5], [1.5, 1.5]], dtype=D))


def test_re61_against_the_source_formulas():
    """Tanabe and Ishibuchi's reference code transcribed in plain Python, violation max(0, -g)."""
    def ref(x1, x2, x3):
        f = [106780.37 * (x2 + x3) + 61704.67, 3000 * x1, 305700 * 2289 * x2 / math.pow(0.06 * 2289, 0.65),
             250 * 2289 * math.exp(-39.75 * x2 + 9.9 * x3 + 2.74), 25 * (1.39 / (x1 * x2) + 4940 * x3 - 80)]
        g = [1 - (0.00139 / (x1 * x2) + 4.94 * x3 - 0.08), 1 - (0.000306 / (x1 * x2) + 1.082 * x3 - 0.0986),
             50000 - (12.307 / (x1 * x2) + 49408.24 * x3 + 4051.02), 16000 - (2.098 / (x1 * x2) + 8046.33 * x3 - 696.71),
             10000 - (2.138 / (x1 * x2) + 7883.39 * x3 - 705.04), 2000 - (0.417 * x1 * x2 + 1721.26 * x3 - 136.54),
             550 - (0.164 / (x1 * x2) + 631.13 * x3 - 54.48)]
        return f + [sum(-v for v in g if v < 0)]
    p = get_problem_from_name("re61")
    pts = [(0.2, 0.05, 0.05), (0.45, 0.10, 0.01), (0.01, 0.01, 0.10), (0.3, 0.02, 0.03), (0.011, 0.012, 0.095)]
    F = -p(torch.tensor(pts, dtype=D))
    for i, x in enumerate(pts):
        for a, b in zip(F[i].tolist(), ref(*x)):
            assert a == pytest.approx(b, rel=1e-12, abs=1e-9)
    assert float(F[2, 5]) > 0 and float(F[0, 5]) == 0.0                  # one infeasible corner, one feasible design
    assert torch.allclose(p.bounds, torch.tensor([[0.01, 0.01, 0.01], [0.45, 0.10, 0.10]], dtype=D))
    # the placeholder reference point bounds every objective on the domain (corners attain the maxima)
    from botorch.utils.transforms import unnormalize
    X = unnormalize(_rand(4000, 3, seed=3), p.bounds)
    assert (-p(X) <= -p.ref_point.unsqueeze(0) + 1e-6).all()


@pytest.mark.parametrize("M", [5, 8])
def test_against_pymoo(M):
    pd_ = pytest.importorskip("pymoo.problems.many.dtlz")
    cd_ = pytest.importorskip("pymoo.problems.many.cdtlz")
    d = M + 4
    X = _rand(1000, d, seed=20 + M)
    for K, cls in ((1, pd_.DTLZ1), (2, pd_.DTLZ2), (3, pd_.DTLZ3), (5, pd_.DTLZ5), (7, pd_.DTLZ7)):
        F = -get_problem_from_name(f"dtlz{K}_m{M}")(X).numpy()
        assert abs(F - cls(n_var=d, n_obj=M).evaluate(X.numpy())).max() <= 1e-12 * max(1.0, abs(F).max())
    F = -get_problem_from_name(f"dtlz4c_m{M}")(X).numpy()
    assert abs(F - pd_.DTLZ4(n_var=d, n_obj=M).evaluate(X.numpy())).max() < 1e-12
    p = get_problem_from_name(f"c2dtlz2_m{M}")
    out = cd_.C2DTLZ2(n_var=d, n_obj=M).evaluate(X.numpy(), return_values_of=["F", "G"])
    assert abs(-p(X).numpy() - out[0]).max() < 1e-12
    assert abs(p.evaluate_slack(X).numpy()[:, 0] + out[1][:, 0]).max() < 1e-12


# ---------------------------------------------------------------------------
# exact hypervolume
# ---------------------------------------------------------------------------

def _front(n, M, seed):
    Y = -_rand(n, M, seed=seed) ** 0.5
    return Y / Y.norm(dim=-1, keepdim=True)            # points on the negative orthant of the sphere: mostly nondominated


@pytest.mark.parametrize("M", [5, 6])
def test_moocore_agrees_with_botorch(M, monkeypatch):
    pytest.importorskip("moocore", reason="pip install moocore: the exact hypervolume from five objectives on needs it")
    from prmobo.hv import hypervolume as H
    ref = torch.full((M,), -1.1, dtype=D)
    for seed in range(3):
        Y = _front(30, M, seed)
        monkeypatch.setenv("PRMOBO_HV_BACKEND", "botorch")
        a = H.hypervolume_general(Y, ref)
        monkeypatch.setenv("PRMOBO_HV_BACKEND", "moocore")
        b = H.hypervolume_general(Y, ref)
        assert b == pytest.approx(a, rel=1e-10) and a > 0


def test_backend_choice(monkeypatch):
    from prmobo.hv import hypervolume as H
    monkeypatch.delenv("PRMOBO_HV_BACKEND", raising=False)
    assert [H.hv_backend(M) for M in (2, 3, 4, 5, 8)] == ["botorch"] * 3 + ["moocore"] * 2
    monkeypatch.setenv("PRMOBO_HV_BACKEND", "botorch")
    assert H.hv_backend(8) == "botorch"


def test_moocore_installed_and_eight_objectives():
    """The study needs moocore; at M = 8 the value is checked against inclusion-exclusion on five points."""
    pytest.importorskip("moocore", reason="pip install moocore")
    import itertools
    from prmobo.hv import hypervolume as H
    ref = torch.full((8,), -1.0, dtype=D)
    Y = _front(5, 8, 7)
    F = H.nondominated_front_detached(Y, ref)
    tot = 0.0
    for k in range(1, F.shape[0] + 1):
        for S in itertools.combinations(range(F.shape[0]), k):
            tot += (-1) ** (k + 1) * float((F[list(S)].min(0).values - ref).clamp_min(0).prod())
    assert H.hypervolume_general(Y, ref) == pytest.approx(tot, rel=1e-10)


def test_paper_hypervolume_path_unchanged(monkeypatch):
    """Up to four objectives the value is BoTorch's DominatedPartitioning, bit for bit."""
    from botorch.utils.multi_objective.box_decompositions.dominated import DominatedPartitioning
    from prmobo.hv import hypervolume as H
    monkeypatch.delenv("PRMOBO_HV_BACKEND", raising=False)
    for M in (2, 3, 4):
        Y, ref = _front(25, M, M), torch.full((M,), -1.1, dtype=D)
        F = H.nondominated_front_detached(Y, ref)
        want = float(DominatedPartitioning(ref_point=ref, Y=F).compute_hypervolume())
        assert H.hypervolume_general(Y, ref) == want


# ---------------------------------------------------------------------------
# the qNEHVI partitioning level
# ---------------------------------------------------------------------------

def test_nehvi_partition_alpha():
    from types import SimpleNamespace
    from prmobo.acquisitions.baselines import nehvi_alpha_kwargs
    from prmobo.config import Config
    ctx = lambda M: SimpleNamespace(M=M)  # noqa: E731
    assert nehvi_alpha_kwargs(ctx(8), Config()) == {}                               # default: nothing passed
    c = Config(); c.NEHVI_PARTITION_ALPHA = "botorch"
    assert [nehvi_alpha_kwargs(ctx(M), c)["alpha"] for M in (2, 4, 5, 6, 8)] == [0.0, 0.0, 1e-3, 1e-2, 1e-2]
    c.NEHVI_PARTITION_ALPHA = 0.05
    assert nehvi_alpha_kwargs(ctx(5), c) == {"alpha": 0.05}
    for bad in ("exact", 1.5, -0.1):
        c = Config(); c.NEHVI_PARTITION_ALPHA = bad
        with pytest.raises(ValueError):
            c.validate()


def test_every_nehvi_form_takes_the_level():
    """Every qNEHVI construction outside ERGO-II passes nehvi_alpha_kwargs (a source-level check)."""
    for f in ("baselines.py", "literature.py"):
        src = (ROOT / "src" / "prmobo" / "acquisitions" / f).read_text()
        calls = re.findall(r"_qNEHVI\((.*?)\)\n", src, flags=re.S)
        assert calls
        for c in calls:
            assert "nehvi_alpha_kwargs" in c or "alpha=alpha" in c, c[:120]
    assert "nehvi_alpha_kwargs" not in re.search(r"def get_qnparego_nominal.*?\n\n\n",
                                                 (ROOT / "src/prmobo/acquisitions/baselines.py").read_text(), re.S).group(0)


# ---------------------------------------------------------------------------
# the generator
# ---------------------------------------------------------------------------

def _generate(tmp_path, *extra):
    work = tmp_path / "configs"
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "configs" / "canonical_dtlz2_m3.json", work / "canonical_dtlz2_m3.json")
    gen = _load_script("make_many_configs")
    rc = gen.main(["--configs-dir", str(work), "--lists-dir", str(tmp_path / "lists"),
                   "--manifest", str(tmp_path / "many_manifest.json"), *extra])
    assert rc == 0
    return gen, work, tmp_path / "lists"


def _lines(p):
    return [l.strip() for l in Path(p).read_text().splitlines() if l.strip()]


def test_generator_families(tmp_path):
    gen, work, lists = _generate(tmp_path)
    counts = {f: len(_lines(lists / f"{f}.txt")) for f in ("main", "variants", "soft", "nw", "ablation", "common",
                                                           "capped", "factor", "regime")}
    counts["norm"] = len(_lines(lists / "norm.txt"))
    assert counts == {"main": 35, "variants": 7, "soft": 2, "nw": 5, "ablation": 84, "common": 44, "capped": 42,
                      "factor": 114, "regime": 20, "norm": 35}
    assert len(_lines(lists / "all.txt")) == sum(counts.values())
    assert not (lists / "clamp.txt").exists()                       # optional family
    refs = {p: json.load(open(work / f"pshi_{p}.json"))["REFERENCE_POINT"]
            for p in ("dtlz2_m8", "dtlz4c_m5", "dtlz7_m5", "re61n", "re91n", "sdtlz2_m5", "invdtlz1_m10", "wfg3_m5")}
    assert refs["dtlz2_m8"] == [-1.4] * 8 and refs["dtlz4c_m5"] == [-1.4] * 5          # DTLZ4's front is DTLZ2's
    assert refs["dtlz7_m5"] is None and refs["re61n"] is None and refs["re91n"] is None   # derived ("auto")
    assert refs["sdtlz2_m5"] == [-1.4, -2.8, -5.6, -11.2, -22.4] and refs["invdtlz1_m10"] == [-400.0] * 10
    assert refs["wfg3_m5"] == [-3.0, -5.0, -7.0, -9.0, -11.0]                          # 2m + 1, the suite's usual value
    assert _lines(lists / "rescore_draws.txt") == [f"pshi_{p}" for p in gen.ABLATION if gen.PROBLEMS[p]["M"] <= 8]
    audit = set(_lines(lists / "audit.txt"))
    assert {"pshi_re91n", "pshi_polygon_m10", "reg_dtlz2_m10_r9"} <= audit and "pshi_wfg1_m5" not in audit
    manifest = json.load(open(tmp_path / "many_manifest.json"))
    assert manifest["problems"]["re91n"]["rank_case"] == "r < M - 1" and manifest["problems"]["re91n"]["noise_rank"] == 7
    assert manifest["problems"]["dtlz2_m10"]["regime"] == "r >= M"
    norm = json.load(open(work / "abl_pshi_norm_re91n.json"))
    assert norm["PSHI_NORMALIZE"] is True and norm["METHODS"] == ["pshi_jcvar"]
    from prmobo.acquisitions.registry import resolve_method
    from prmobo.config import load_config
    for s in _lines(lists / "all.txt"):
        cfg = load_config(work / f"{s}.json")
        assert cfg.N_SEEDS == 20 and cfg.ITERATIONS == 50 and cfg.BATCH_SIZE == 1
        assert cfg.EVAL_FACTOR_SHARE == 0.5 and cfg.NEHVI_PARTITION_ALPHA == "botorch" and cfg.EVAL_MVAR_DIRECTIONS == 2048
        assert cfg.EVAL_MVAR_NORMALIZE is True and cfg.PSHI_NORMALIZE is s.startswith("abl_pshi_norm_")
        for m in cfg.METHODS:
            spec, mcfg = resolve_method(m, cfg)
            if m == "rmobo_iu":
                assert mcfg.PERTURBATION_CLAMP is True and cfg.PERTURBATION_CLAMP is False
            if cfg.PERTURBATION_KWARGS["method"] in gen.CALLABLE_LAWS and m in gen.HET_METHODS:
                assert mcfg.PATH_CALLABLE_DRAWS == "independent"
            if cfg.CONSTRAINT_HANDLING == "feasibility_weighted":
                assert spec.constraint_aware or spec.is_model_free or spec.factory is None, (s, m)


def test_main_config_is_the_paper_stage_config_plus_documented_keys(tmp_path, monkeypatch, capsys):
    """make_pshi_configs.py on the paper's DTLZ2 at M = 3 against this generator's DTLZ2 at M = 5:
    the same keys and values except the problem, the field and the documented many-objective keys."""
    _, work, _ = _generate(tmp_path / "many")
    paper = tmp_path / "paper"
    (paper / "configs").mkdir(parents=True)
    for f in (ROOT / "configs").glob("canonical_*.json"):
        shutil.copy(f, paper / "configs" / f.name)
    monkeypatch.chdir(paper)
    monkeypatch.setattr(sys, "argv", ["make_pshi_configs.py", "--seeds", "20", "--iterations", "50"])
    runpy.run_path(str(ROOT / "scripts" / "make_pshi_configs.py"), run_name="__main__")
    capsys.readouterr()
    ref = json.load(open(paper / "configs" / "pshi_dtlz2_m3.json"))
    new = json.load(open(work / "pshi_dtlz2_m5.json"))
    differ = {k for k in set(ref) | set(new) if ref.get(k) != new.get(k)}
    assert differ == {"CONFIG_NAME", "FUNCTION_NAME", "REFERENCE_POINT", "METHODS", "NEHVI_PARTITION_ALPHA",
                      "EVAL_FACTOR_SHARE", "EVAL_MVAR_DIRECTIONS", "EVAL_MVAR_NORMALIZE", "METHOD_OVERRIDES"}
    assert new["EVAL_MVAR_DIRECTIONS"] == 2048 and new["EVAL_FACTOR_SHARE"] == 0.5
    assert new["REFERENCE_POINT"] == [-1.4] * 5
    assert [m for m in ref["METHODS"] if m in new["METHODS"]] == new["METHODS"]
    assert set(ref["METHODS"]) - set(new["METHODS"]) == {"expectation_nehvi_1path", "mvar_nehvi_1path"}


def test_field_is_the_paper_default_list():
    gen = _load_script("make_many_configs")
    src = (ROOT / "scripts" / "make_pshi_configs.py").read_text()
    default = re.search(r'add_argument\("--methods", default="([^"]+)"\)', src).group(1).split(",")
    assert gen.PAPER_FIELD == default
    assert [m for m in default if m not in gen.NOT_IN_FIELD] == gen.FIELD
    from prmobo.acquisitions.registry import available_methods
    assert set(gen.FIELD) <= set(available_methods())


def test_problem_table_matches_the_classes():
    gen = _load_script("make_many_configs")
    for stem, spec in gen.PROBLEMS.items():
        p = get_problem_from_name(stem)
        assert (p.num_objectives, p.dim) == (spec["M"], spec["d"]), stem
        span = (p.bounds[1] - p.bounds[0]).tolist()
        std = [round(0.05 * float(s), 6) for s in span]           # regen_configs.botorch_spec
        assert (std[0] if len(set(std)) == 1 else std) == spec["std"], stem
        assert spec["constrained"] == (int(getattr(p, "num_constraints", 0) or 0) > 0), stem


def test_regime_configs_equal_make_regime_configs(tmp_path, monkeypatch, capsys):
    _, work, _ = _generate(tmp_path / "many")
    other = tmp_path / "paper"
    (other / "configs").mkdir(parents=True)
    for p in ("dtlz2_m5", "dtlz2_m8", "dtlz2_m10"):
        shutil.copy(work / f"pshi_{p}.json", other / "configs" / f"pshi_{p}.json")
    monkeypatch.chdir(other)
    monkeypatch.setattr(sys, "argv", ["make_regime_configs.py", "--problems", "dtlz2_m5,dtlz2_m8,dtlz2_m10"])
    runpy.run_path(str(ROOT / "scripts" / "make_regime_configs.py"), run_name="__main__")
    capsys.readouterr()
    theirs = sorted(f.name for f in (other / "configs").glob("reg_*.json"))
    assert len(theirs) == 20
    for name in theirs:
        assert json.load(open(other / "configs" / name)) == json.load(open(work / name)), name


def test_probe_verdicts_are_applied(tmp_path):
    summary = {"meta": {"complete": True, "counts": {}},
               "configs": {"dtlz2_m5": {"path_ehvi": {"status": "TOO SLOW"}, "mars": {"status": "ok"}},
                           "dtlz2_m8": {"ergo2_mv": {"status": "KILLED"}},
                           "re61n": {"pshi_jcvar": {"status": "OVER BUDGET"}}}}
    f = tmp_path / "probe.json"
    f.write_text(json.dumps(summary))
    _, work, lists = _generate(tmp_path, "--probe", str(f))
    assert "path_ehvi" not in json.load(open(work / "pshi_dtlz2_m5.json"))["METHODS"]
    assert "path_ehvi" not in json.load(open(work / "pshi_dtlz2_m5_noise2x.json"))["METHODS"]    # a variant: same cost
    assert "path_ehvi" in json.load(open(work / "pshi_dtlz2_m8.json"))["METHODS"]
    assert "mars" in json.load(open(work / "pshi_dtlz2_m5.json"))["METHODS"]
    assert "ergo2_mv" not in json.load(open(work / "pshi_dtlz2_m8.json"))["METHODS"]
    assert not (work / "pilot_factor_mvtail_dtlz2_m8.json").exists()                             # the cost twin
    assert "pilot_factor_mvtail_dtlz2_m8" not in _lines(lists / "all.txt")
    assert not (work / "abl_pshi_common_re61n.json").exists() and not (work / "abl_pshi_L1_re61n.json").exists()
    assert not (work / "abl_pshi_norm_re61n.json").exists()                                      # PSHI-J's cost
    assert "pshi_jcvar" not in json.load(open(work / "pshi_re61n.json"))["METHODS"]
    manifest = json.load(open(tmp_path / "many_manifest.json"))
    assert "pshi_dtlz2_m5" in manifest["probe"]["dropped"]
    # an incomplete probe is refused
    summary["meta"] = {"complete": False, "counts": {"NOT RUN": 3}}
    f.write_text(json.dumps(summary))
    with pytest.raises(SystemExit):
        _generate(tmp_path / "again", "--probe", str(f))


def test_probe_listing_without_torch_matches_the_registry():
    pm = _load_script("probe_many")
    from prmobo.acquisitions.registry import resolve_method
    from prmobo.config import Config
    from prmobo.utils.memory_tiers import cores_for
    gen = _load_script("make_many_configs")
    for m in gen.FIELD:
        spec, _ = resolve_method(m, Config())
        assert (m in pm.UNPROBED) == (spec.is_model_free or spec.is_ask_tell), m
    for stem in ("pshi_dtlz2_m5", "pshi_dtlz2_m5_nw64", "pshi_dtlz2_m5_nw96", "pshi_dtlz2_m5_nw128", "pshi_re61n",
                 "pshi_re91n", "pshi_wfg9_m5", "abl_pshi_norm_dtlz2_m10"):
        assert pm.cores_for(stem) == cores_for(stem)


def test_probe_pending_and_collect(tmp_path, monkeypatch):
    """--list --pending leaves out the pairs with a verdict or a start marker on disk, and --collect
    covers every pair of the configurations and every verdict on disk (a probe run in two parts)."""
    _, work, lists = _generate(tmp_path / "gen", "--problems", "dtlz2_m5,polygon_m5", "--families", "main")
    pm = _load_script("probe_many")
    root = tmp_path / "gen"
    monkeypatch.setattr(pm, "ROOT", root)
    monkeypatch.setattr(pm, "LISTS", lists)
    monkeypatch.setattr(pm, "ROWS", root / "output" / "_gate" / "probe_many")
    monkeypatch.setattr(pm, "SUMMARY", root / "output" / "_gate" / "probe_many_summary.json")
    pm.ROWS.mkdir(parents=True)
    (pm.ROWS / "pshi_dtlz2_m5__mars.json").write_text(json.dumps({"status": "ok", "seconds": 9.0}))
    (pm.ROWS / "pshi_dtlz2_m5__path_ehvi.started").write_text("killed")
    (pm.ROWS / "pshi_old__mars.json").write_text(json.dumps({"status": "TOO SLOW"}))       # another version's verdict
    cfgs = lists / "probe_configs.txt"
    assert pm.main(["--list", "--configs", str(cfgs)]) == 0
    full = _lines(lists / "probe_tasks_c4.txt")
    assert pm.main(["--list", "--pending", "--configs", str(cfgs)]) == 0
    pending = _lines(lists / "probe_tasks_c4.txt")
    assert set(full) - set(pending) == {"pshi_dtlz2_m5 mars", "pshi_dtlz2_m5 path_ehvi"}
    assert pm.main(["--collect", "--configs", str(cfgs)]) == 1                           # incomplete: pairs not run
    for line in pending:
        stem, m = line.split()
        (pm.ROWS / f"{stem}__{m}.json").write_text(json.dumps({"status": "ok", "seconds": 1.0}))
    assert pm.main(["--collect", "--configs", str(cfgs)]) == 0
    summary = json.loads(pm.SUMMARY.read_text())
    assert summary["meta"]["complete"] is True and summary["meta"]["pairs"] == len(full) + 1
    assert summary["configs"]["dtlz2_m5"]["mars"]["status"] == "ok"
    assert summary["configs"]["dtlz2_m5"]["path_ehvi"]["status"] == "KILLED"
    assert summary["configs"]["old"]["mars"]["status"] == "TOO SLOW"


# ---------------------------------------------------------------------------
# a short run and the read-out
# ---------------------------------------------------------------------------

def test_short_run_on_eight_objectives(tmp_path, monkeypatch):
    """One iteration of three methods on the eight-objective polygon (quick settings), in-process."""
    pytest.importorskip("moocore")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    _, work, _ = _generate(tmp_path / "gen")
    from prmobo.benchmark.loop import run_benchmark
    from prmobo.config import load_config
    cfg = load_config(work / "pshi_polygon_m8.json", extra={
        "QUICK_TEST": True, "N_SEEDS": 1, "ITERATIONS": 1, "METHODS": ["pshi_jcvar", "qnehvi_nominal", "random"],
        "BASELINE_METHOD": "__skip_stats__", "OUTPUT_DIR": str(tmp_path / "out"), "DEVICE": "cpu"})
    run_benchmark(cfg)
    import pandas as pd
    f = next((tmp_path / "out").rglob("final_summary.csv"))
    d = pd.read_csv(f)
    assert set(d.method) == {"pshi_jcvar", "qnehvi_nominal", "random"}
    for c in ("final_ehvr_realized_cvar", "final_ehvr_realized_cvar_common", "final_ehvr_realized_cvar_factor",
              "final_ehvr_union_mvar_hv", "final_ehvr_realized_mean"):
        assert d[c].notna().all() and (d[c] >= 0).all(), c
    assert (d["final_ehvr_realized_mean"] > 0).all()


def test_report_on_synthetic_results(tmp_path):
    pd = pytest.importorskip("pandas")
    import numpy as np
    gen, _, _ = _generate(tmp_path / "gen")
    res = tmp_path / "results"
    rng = np.random.default_rng(0)
    cols = ["final_ehvr_realized_cvar", "final_ehvr_realized_cvar_common", "final_ehvr_realized_cvar_factor",
            "final_ehvr_union_mvar_hv", "final_ehvr_realized_mean"]

    def write(stem, methods, shift=0.0):
        rows = [dict(method=m, seed=s, wallclock_total_method_time=60.0, **{c: 1 + shift + 0.1 * rng.random() + 0.01 * i
                                                                           for c in cols})
                for i, m in enumerate(methods) for s in range(6)]
        (res / stem).mkdir(parents=True)
        pd.DataFrame(rows).to_csv(res / stem / "final_summary.csv", index=False)
    for p in ("dtlz2_m5", "polygon_m5", "re61n", "re91n"):
        write(f"pshi_{p}", ["pshi_jcvar", "mars", "qnehvi_nominal", "random"])
        write(f"abl_pshi_common_{p}", ["pshi_jcvar"], 0.05)
        write(f"abl_pshi_norm_{p}", ["pshi_jcvar"], 0.02)
        write(f"abl_pshi_L1_{p}", ["pshi_jcvar"], -0.05)
    write("pshi_dtlz2_m5_nw8", ["mars", "expectation_nehvi", "worstcase_nehvi"])
    write("reg_dtlz2_m5_r1", gen.TEN)
    rep = _load_script("report_many")
    out = tmp_path / "report"
    assert rep.main(["--results", str(res), "--out", str(out), "--manifest", str(tmp_path / "gen" / "many_manifest.json")]) == 0
    for f in ("field_means.csv", "field_ranks.csv", "pairs_pshi_j.csv", "common.csv", "norm.csv", "ablation.csv",
              "regime.csv", "nw_sweep.csv", "problems.csv"):
        assert (out / f).exists(), f
    pr = pd.read_csv(out / "problems.csv").set_index("problem")
    assert pr.loc["polygon_m5", "regime"] == "r < M" and pr.loc["dtlz2_m5", "regime"] == "r >= M"
    assert pr.loc["re91n", "rank_case"] == "r < M - 1" and pr.loc["dtlz2_m5", "rank_case"] == "r >= M"
    assert not pd.read_csv(out / "ablation.csv").comparison.str.startswith("abl_pshi_norm").any()


def test_ergo2_beyond_eight_outcomes_takes_the_python_path(tmp_path):
    """BoTorch 0.18.1's fused log-EHVI kernel stops at eight outcomes; ERGO-II has 2M, so from
    M = 5 on it runs on BoTorch's pure-Python path, which computes the same quantity."""
    from botorch.utils.sampling import draw_sobol_samples
    from prmobo.acquisitions import literature as L
    from prmobo.config import load_config
    from prmobo.models import build_and_fit_model
    from prmobo.problems import build_context
    assert L.FUSED_MAX_OUTCOMES == 8 and issubclass(L._PythonPathQNEHVI, L._qNEHVI)
    _, work, _ = _generate(tmp_path / "gen")
    vals = {}
    for stem in ("dtlz2_m5", "polygon_m8"):
        cfg = load_config(work / f"pshi_{stem}.json", extra={"N_W_MODEL": 4, "MC_SAMPLES_ACQ": 8, "DEVICE": "cpu",
                                                             "OUTPUT_DIR": str(tmp_path / "out")})
        ctx = build_context(cfg)
        X = draw_sobol_samples(bounds=ctx.standard_bounds, n=8, q=1, seed=1).squeeze(1).to(**ctx.tkwargs)
        model = build_and_fit_model(train_x=X, train_y=ctx.eval_problem(X), ctx=ctx, cfg=cfg,
                                    model_kind="perturbed", seed=0, iteration=0)
        acq = L.get_ergo2_ehvi(model, X, ctx, cfg, seed=0)
        assert type(acq) is L._PythonPathQNEHVI
        v = acq(draw_sobol_samples(bounds=ctx.standard_bounds, n=3, q=1, seed=2).to(**ctx.tkwargs))
        assert v.shape == (3,) and torch.isfinite(v).all()
        vals[stem] = v
    # and below the limit the fused and the Python path agree
    cfg = load_config(work / "pshi_dtlz2_m5.json", extra={"FUNCTION_NAME": "dtlz2_m3", "REFERENCE_POINT": [-1.4] * 3,
                                                           "N_W_MODEL": 4, "MC_SAMPLES_ACQ": 8, "DEVICE": "cpu",
                                                           "OUTPUT_DIR": str(tmp_path / "out3")})
    ctx = build_context(cfg)
    X = draw_sobol_samples(bounds=ctx.standard_bounds, n=8, q=1, seed=1).squeeze(1).to(**ctx.tkwargs)
    model = build_and_fit_model(train_x=X, train_y=ctx.eval_problem(X), ctx=ctx, cfg=cfg, model_kind="perturbed",
                                seed=0, iteration=0)
    acq = L.get_ergo2_ehvi(model, X, ctx, cfg, seed=0)
    assert type(acq) is L._qNEHVI
    Xc = draw_sobol_samples(bounds=ctx.standard_bounds, n=3, q=1, seed=2).to(**ctx.tkwargs)
    fused = acq(Xc)
    acq.__class__ = L._PythonPathQNEHVI
    assert torch.allclose(acq(Xc), fused, rtol=1e-6, atol=1e-9)


# ---------------------------------------------------------------------------
# v2.11.0: the added problems
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("M", [5, 8, 10])
def test_wfg_against_pymoo(M):
    """The torch port of WFG1-9 equals pymoo's on random points, the corners and a lattice of the
    kinks (k = M - 1 position and l = 4 distance parameters), and pymoo's Pareto sets lie on the
    known fronts (x_M = 0: sum (f_m / 2m)^2 = 1 for WFG4-9, sum f_m / 2m = 1 for WFG3)."""
    import numpy as np
    pw = pytest.importorskip("pymoo.problems.many.wfg")
    k, l = M - 1, 4
    S = 2.0 * np.arange(1, M + 1)
    for v in range(1, 10):
        P = getattr(pw, f"WFG{v}")(n_var=k + l, n_obj=M, k=k, l=l)
        ours = get_problem_from_name(f"wfg{v}_m{M}")
        assert torch.allclose(ours.bounds[1], torch.tensor(P.xu, dtype=D)) and (ours.bounds[0] == 0).all()
        X = _rand(300, k + l, seed=30 + v).numpy() * P.xu
        X[:10] = 0.0
        X[10:20] = P.xu
        X[20:40] = np.round(X[20:40] / P.xu * 4) / 4 * P.xu
        F = -ours(torch.tensor(X, dtype=D)).numpy()
        assert abs(F - P.evaluate(X.copy())).max() < 1e-10, v
        assert (F >= -1e-12).all() and (F <= S + 1 + 1e-12).all()                    # objective m in [0, 2m + 1]
        PS = P._calc_pareto_set(n_points=2 ** k + 50)
        G = -ours(torch.tensor(PS, dtype=D)).numpy()
        if v >= 4:
            assert abs(((G / S) ** 2).sum(1) - 1).max() < 1e-10, v
        elif v == 3:
            assert abs((G / S).sum(1) - 1).max() < 1e-10


def test_dtlz_variants_against_pymoo():
    dt = pytest.importorskip("pymoo.problems.many.dtlz")
    for M in (5, 10):
        d = M + 4
        X = _rand(500, d, seed=40 + M)
        for name, P in (("invdtlz1", dt.InvertedDTLZ1(n_var=d, n_obj=M)), ("cvxdtlz2", dt.ConvexDTLZ2(n_var=d, n_obj=M)),
                        ("sdtlz2", dt.ScaledProblem(dt.DTLZ2(n_var=d, n_obj=M), 2.0))):
            F = P.evaluate(X.numpy())
            assert abs(-get_problem_from_name(f"{name}_m{M}")(X).numpy() - F).max() <= 1e-12 * max(1.0, abs(F).max()), name


@pytest.mark.parametrize("M", [5, 10])
def test_dtlz_variants_fronts(M):
    """With the distance variables at 0.5 (g = 0): the inverted simplex sum f = (M - 1) / 2, the
    convex front sum_{i<M} sqrt(f_i) + f_M = 1; and scaled DTLZ2 is DTLZ2 times 2^(i-1)."""
    X = _rand(200, M + 4, seed=50 + M)
    X[:, M - 1:] = 0.5
    f = -get_problem_from_name(f"invdtlz1_m{M}")(X)
    assert torch.allclose(f.sum(-1), torch.full((200,), 0.5 * (M - 1), dtype=D)) and (f > -1e-12).all() and (f < 0.5 + 1e-12).all()
    f = -get_problem_from_name(f"cvxdtlz2_m{M}")(X)
    assert torch.allclose(f[:, :-1].sqrt().sum(-1) + f[:, -1], torch.ones(200, dtype=D))
    Xr = _rand(200, M + 4, seed=60 + M)
    scale = 2.0 ** torch.arange(M, dtype=D)
    p = get_problem_from_name(f"sdtlz2_m{M}")
    assert torch.allclose(p(Xr), get_problem_from_name(f"dtlz2_m{M}")(Xr) * scale)
    assert torch.allclose(p.ref_point, -1.1 * scale)


def test_re91_against_the_source_formulas():
    """Tanabe and Ishibuchi's reference code transcribed in plain Python, with the four stochastic
    parameters at their means (0.345, 0.192, 0, 0)."""
    def ref(x1, x2, x3, x4, x5, x6, x7, x8=0.345, x9=0.192, x10=0.0, x11=0.0):
        f = [1.98 + 4.9 * x1 + 6.67 * x2 + 6.98 * x3 + 4.01 * x4 + 1.75 * x5 + 0.00001 * x6 + 2.73 * x7,
             max(0.0, (1.16 - 0.3717 * x2 * x4 - 0.00931 * x2 * x10 - 0.484 * x3 * x9 + 0.01343 * x6 * x10) / 1.0),
             max(0.0, (0.261 - 0.0159 * x1 * x2 - 0.188 * x1 * x8 - 0.019 * x2 * x7 + 0.0144 * x3 * x5
                       + 0.87570001 * x5 * x10 + 0.08045 * x6 * x9 + 0.00139 * x8 * x11 + 0.00001575 * x10 * x11) / 0.32),
             max(0.0, (0.214 + 0.00817 * x5 - 0.131 * x1 * x8 - 0.0704 * x1 * x9 + 0.03099 * x2 * x6 - 0.018 * x2 * x7
                       + 0.0208 * x3 * x8 + 0.121 * x3 * x9 - 0.00364 * x5 * x6 + 0.0007715 * x5 * x10
                       - 0.0005354 * x6 * x10 + 0.00121 * x8 * x11 + 0.00184 * x9 * x10 - 0.018 * x2 * x2) / 0.32),
             max(0.0, (0.74 - 0.61 * x2 - 0.163 * x3 * x8 + 0.001232 * x3 * x10 - 0.166 * x7 * x9 + 0.227 * x2 * x2) / 0.32)]
        tmp = ((28.98 + 3.818 * x3 - 4.2 * x1 * x2 + 0.0207 * x5 * x10 + 6.63 * x6 * x9 - 7.77 * x7 * x8 + 0.32 * x9 * x10)
               + (33.86 + 2.95 * x3 + 0.1792 * x10 - 5.057 * x1 * x2 - 11 * x2 * x8 - 0.0215 * x5 * x10 - 9.98 * x7 * x8
                  + 22 * x8 * x9)
               + (46.36 - 9.9 * x2 - 12.9 * x1 * x8 + 0.1107 * x3 * x10)) / 3
        return f + [max(0.0, tmp / 32),
                    max(0.0, (4.72 - 0.5 * x4 - 0.19 * x2 * x3 - 0.0122 * x4 * x10 + 0.009325 * x6 * x10
                              + 0.000191 * x11 * x11) / 4.0),
                    max(0.0, (10.58 - 0.674 * x1 * x2 - 1.95 * x2 * x8 + 0.02054 * x3 * x10 - 0.0198 * x4 * x10
                              + 0.028 * x6 * x10) / 9.9),
                    max(0.0, (16.45 - 0.489 * x3 * x7 - 0.843 * x5 * x6 + 0.0432 * x9 * x10 - 0.0556 * x9 * x11
                              - 0.000786 * x11 * x11) / 15.7)]
    p = get_problem_from_name("re91")
    lb, ub = [0.5, 0.45, 0.5, 0.5, 0.875, 0.4, 0.4], [1.5, 1.35, 1.5, 1.5, 2.625, 1.2, 1.2]
    assert torch.allclose(p.bounds, torch.tensor([lb, ub], dtype=D))
    pts = [lb, ub, [1.0, 0.9, 1.0, 1.0, 1.75, 0.8, 0.8], [0.7, 1.2, 0.6, 1.4, 2.0, 0.5, 1.1]]
    F = -p(torch.tensor(pts, dtype=D))
    for i, x in enumerate(pts):
        for a, b in zip(F[i].tolist(), ref(*x)):
            assert a == pytest.approx(b, rel=1e-12, abs=1e-12)
    # the noise of rank 7 against M - 1 = 8: the Jacobian of the nine objectives has full rank 7
    from botorch.utils.transforms import unnormalize
    for x in unnormalize(_rand(20, 7, seed=9), p.bounds):
        J = torch.autograd.functional.jacobian(lambda z: p(z.unsqueeze(0)).squeeze(0), x)
        assert int(torch.linalg.matrix_rank(J)) == 7


@pytest.mark.parametrize("raw,unit", [("re61", "re61n"), ("re91", "re91n")])
def test_unit_scale_bounds(raw, unit):
    """LO and HI bound every objective on the domain (a Sobol sample and every corner), nearly
    tightly, and the unit form is the raw one under the affine map."""
    import itertools
    from botorch.utils.sampling import draw_sobol_samples
    pr, pu = get_problem_from_name(raw), get_problem_from_name(unit)
    lb, ub = pr.bounds
    U = draw_sobol_samples(bounds=torch.stack([torch.zeros(pr.dim), torch.ones(pr.dim)]).to(D), n=8192, q=1,
                           seed=7).squeeze(1)
    corners = torch.tensor(list(itertools.product(*zip(lb.tolist(), ub.tolist()))), dtype=D)
    X = torch.cat([lb + (ub - lb) * U, corners])
    f, g = -pr(X), -pu(X)
    lo, hi = torch.tensor(pu.LO, dtype=D), torch.tensor(pu.HI, dtype=D)
    assert torch.allclose(g, (f - lo) / (hi - lo), rtol=1e-12, atol=1e-12)
    assert (g >= 0).all() and (g <= 1).all()
    assert (g.min(0).values < 0.01).all() and (g.max(0).values > 0.99).all()


def test_nehvi_beyond_eight_objectives():
    """nehvi_guards: qLogNEHVI runs at nine and ten objectives on BoTorch's pure-Python path and
    gives that path's value; up to eight nothing changes. Where the fused kernel is loaded, the
    unguarded call raises at nine."""
    from botorch.acquisition.multi_objective import logei
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement as Q
    from botorch.models import SingleTaskGP
    from botorch.sampling import SobolQMCNormalSampler
    import prmobo.acquisitions  # noqa: F401  (installs the guard)
    from prmobo.acquisitions.nehvi_guards import FUSED_MAX_OUTCOMES
    cls = logei.qLogExpectedHypervolumeImprovement
    assert FUSED_MAX_OUTCOMES == 8 and cls._prmobo_fused_guard
    g = torch.Generator().manual_seed(0)
    for M in (4, 9, 10):
        X, Y = torch.rand(16, 3, generator=g, dtype=D), torch.randn(16, M, generator=g, dtype=D)
        acq = Q(model=SingleTaskGP(X, Y), ref_point=[-3.0] * M, X_baseline=X, prune_baseline=True,
                alpha=0.01 if M > 4 else 0.0, sampler=SobolQMCNormalSampler(torch.Size([16]), seed=0))
        Xc = torch.rand(4, 1, 3, generator=g, dtype=D)
        v = acq(Xc)
        saved = logei._C
        logei._C = None
        try:
            want = acq(Xc)
        finally:
            logei._C = saved
        assert torch.isfinite(v).all() and torch.allclose(v, want, rtol=1e-9, atol=1e-12), M
        if saved is not None and M > FUSED_MAX_OUTCOMES:
            guarded = cls._compute_log_qehvi
            cls._compute_log_qehvi = cls._prmobo_unguarded
            try:
                with pytest.raises(RuntimeError, match="too large"):
                    acq(Xc)
            finally:
                cls._compute_log_qehvi = guarded


def test_partition_fallback():
    """nehvi_guards: the NEHVI mixin builds its approximate decompositions with a class that
    refines alpha tenfold while a non-empty front leaves no cell, and that is BoTorch's class,
    cell for cell, whenever BoTorch's leaves cells. alpha = 0.5 leaves no cell on any spread front
    with more than a few points (the case BoTorch's default 1e-2 meets at ten objectives)."""
    import prmobo.acquisitions  # noqa: F401  (installs the guards)
    from botorch.utils.multi_objective import hypervolume as _hv
    from botorch.utils.multi_objective.box_decompositions.non_dominated import NondominatedPartitioning as Orig
    from botorch.utils.multi_objective.pareto import is_non_dominated
    from prmobo.acquisitions.nehvi_guards import MIN_ALPHA
    Adaptive = _hv.NondominatedPartitioning
    assert Adaptive is not Orig and issubclass(Adaptive, Orig) and MIN_ALPHA == 1e-6
    for M in (5, 10):
        Y = -_rand(3000, M, seed=M) ** 0.5
        Y = (Y / Y.norm(dim=-1, keepdim=True))
        Y = Y[is_non_dominated(Y)][:40]
        ref = torch.full((M,), -1.4, dtype=D)
        assert Orig(ref_point=ref, Y=Y, alpha=0.5).get_hypercell_bounds().shape[-2] == 0
        a = Adaptive(ref_point=ref, Y=Y, alpha=0.5)
        assert a.get_hypercell_bounds().shape[-2] > 0 and a.alpha_used < 0.5
        want = Orig(ref_point=ref, Y=Y, alpha=a.alpha_used).get_hypercell_bounds()
        assert torch.equal(a.get_hypercell_bounds(), want)
        for alpha in (1e-2, 1e-3):                     # where BoTorch's has cells: the same cells
            o, b = Orig(ref_point=ref, Y=Y, alpha=alpha), Adaptive(ref_point=ref, Y=Y, alpha=alpha)
            if o.get_hypercell_bounds().shape[-2] > 0:
                assert torch.equal(o.get_hypercell_bounds(), b.get_hypercell_bounds()) and b.alpha_used == alpha
    # an empty front keeps BoTorch's single cell, and the exact decomposition is not touched
    e = Adaptive(ref_point=torch.full((5,), -1.4, dtype=D), Y=torch.empty(0, 5, dtype=D), alpha=0.5)
    assert e.get_hypercell_bounds().shape[-2] == 1


def _ctx(work, stem, tmp_path, **extra):
    from prmobo.config import load_config
    from prmobo.problems import build_context
    cfg = load_config(work / f"pshi_{stem}.json", extra={"DEVICE": "cpu", "REFERENCE_POINT_CHECK": False,
                                                         "OUTPUT_DIR": str(tmp_path / "out"), **extra})
    return cfg, build_context(cfg)


def test_radial_yardsticks_rescaled(tmp_path):
    """EVAL_MVAR_NORMALIZE: scaling objective i by 2^(i-1) (scaled DTLZ2 against DTLZ2, the same
    draws) multiplies the two radial yardsticks by exactly prod 2^(i-1), as it does the exact
    realised-front hypervolumes; on the raw scale it does not. On DTLZ2 the rescaled and the raw
    estimates agree within their Monte Carlo error."""
    from botorch.utils.sampling import draw_sobol_samples
    from prmobo.benchmark.evaluation import realized_front_risk
    _, work, _ = _generate(tmp_path / "gen")
    keys = ("ehvr_joint_mvar_hv", "ehvr_union_mvar_hv")
    out = {}
    for stem in ("dtlz2_m5", "sdtlz2_m5"):
        for norm in (False, True):
            cfg, ctx = _ctx(work, stem, tmp_path, EVAL_REALIZED_DRAWS=64, EVAL_MVAR_DIRECTIONS=2048,
                            EVAL_MVAR_NORMALIZE=norm)
            X = draw_sobol_samples(bounds=ctx.standard_bounds, n=10, q=1, seed=3).squeeze(1).to(**ctx.tkwargs)
            out[stem, norm] = realized_front_risk(X=X, ctx=ctx, cfg=cfg, seed=11)
    k = float(torch.prod(2.0 ** torch.arange(5, dtype=D)))
    for norm in (False, True):
        assert out["sdtlz2_m5", norm]["ehvr_realized_mean"] == pytest.approx(k * out["dtlz2_m5", norm]["ehvr_realized_mean"], rel=1e-9)
    for key in keys:
        a, b = out["dtlz2_m5", True][key], out["sdtlz2_m5", True][key]
        assert a > 0 and b == pytest.approx(k * a, rel=1e-9), key
        assert out["sdtlz2_m5", False][key] != pytest.approx(k * out["dtlz2_m5", False][key], rel=1e-6), key
        assert out["dtlz2_m5", False][key] == pytest.approx(a, rel=0.1), key


def test_pshi_normalize_is_invariant_to_objective_scales(tmp_path, monkeypatch):
    """PSHI_NORMALIZE: on deterministic sample paths of DTLZ2 and of scaled DTLZ2 (each objective
    and the reference point times 2^(i-1)) the acquisition values coincide, for every risk form;
    on the raw scale they are not proportional."""
    from botorch.utils.sampling import draw_sobol_samples
    from prmobo.acquisitions import pshi as P
    _, work, _ = _generate(tmp_path / "gen")
    small = {"PSHI_SAMPLES": 8, "PSHI_DIRECTIONS": 16}

    def paths(ctx):
        def f(Z):
            y, _ = ctx.eval_problem_raw(Z.reshape(-1, Z.shape[-1]))
            return y.reshape(*Z.shape[:-1], y.shape[-1])
        return f
    vals = {}
    for stem in ("dtlz2_m5", "sdtlz2_m5"):
        for norm in (False, True):
            cfg, ctx = _ctx(work, stem, tmp_path, PSHI_NORMALIZE=norm, **small)
            monkeypatch.setattr(P, "_draw_path_model", lambda model, S, seed, _f=paths(ctx): (_f, int(seed)))
            X = draw_sobol_samples(bounds=ctx.standard_bounds, n=8, q=1, seed=1).squeeze(1).to(**ctx.tkwargs)
            Xc = draw_sobol_samples(bounds=ctx.standard_bounds, n=6, q=1, seed=2).to(**ctx.tkwargs)
            for risk in ("jcvar", "cvar", "mean"):
                acq = P.PSHIAcquisition(torch.nn.Module(), X, ctx, cfg, seed=0, risk=risk)
                assert (acq.scale is not None) == norm
                with torch.no_grad():
                    vals[stem, norm, risk] = acq(Xc)
    k = float(torch.prod(2.0 ** torch.arange(5, dtype=D)))
    for risk in ("jcvar", "cvar", "mean"):
        a, b = vals["dtlz2_m5", True, risk], vals["sdtlz2_m5", True, risk]
        assert torch.isfinite(a).all() and (a.abs() > 0).any() and torch.allclose(a, b, rtol=1e-9, atol=1e-15), risk
        assert not torch.allclose(vals["sdtlz2_m5", False, risk], k * vals["dtlz2_m5", False, risk], rtol=1e-3), risk


def test_short_run_on_ten_objectives(tmp_path, monkeypatch):
    """One iteration on DTLZ2 with ten objectives: an NEHVI form (the fused-kernel guard), PSHI-J
    on the raw and the rescaled scale, and the evaluation with the rescaled radial yardsticks."""
    pytest.importorskip("moocore")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    _, work, _ = _generate(tmp_path / "gen")
    from prmobo.benchmark.loop import run_benchmark
    from prmobo.config import load_config
    import pandas as pd
    for stem, methods, extra in (("pshi_dtlz2_m10", ["pshi_jcvar", "qnehvi_nominal"], {}),
                                 ("abl_pshi_norm_re91n", ["pshi_jcvar"], {})):
        cfg = load_config(work / f"{stem}.json", extra={
            "QUICK_TEST": True, "N_SEEDS": 1, "ITERATIONS": 1, "METHODS": methods, "EVAL_REALIZED_DRAWS": 32,
            "EVAL_MVAR_DIRECTIONS": 256, "BASELINE_METHOD": "__skip_stats__", "OUTPUT_DIR": str(tmp_path / "out" / stem),
            "DEVICE": "cpu", **extra})
        run_benchmark(cfg)
        d = pd.read_csv(next((tmp_path / "out" / stem).rglob("final_summary.csv")))
        assert set(d.method) == set(methods)
        for c in ("final_ehvr_realized_cvar", "final_ehvr_realized_cvar_common", "final_ehvr_realized_cvar_factor",
                  "final_ehvr_union_mvar_hv", "final_ehvr_realized_mean"):
            assert d[c].notna().all() and (d[c] >= 0).all(), (stem, c)
        assert (d["final_ehvr_realized_mean"] > 0).all()


# ---------------------------------------------------------------------------
# v2.11.1: the Python of the jobs
# ---------------------------------------------------------------------------

def test_job_scripts_choose_their_python(tmp_path):
    """Every job script sources slurm/python_env.sh after the module is loaded and activates no
    conda environment itself. python_env.sh prints the Python, lets a job on a Python with the
    packages pass, and stops a job on a Python without them with exit code 3."""
    import subprocess
    scripts = sorted((ROOT / "slurm").glob("*.slurm"))
    assert len(scripts) == 13
    for f in scripts:
        text = f.read_text()
        assert "source activate" not in text, f.name
        assert text.count("source slurm/python_env.sh") == 1, f.name
        assert text.index("module load apps/binapps/anaconda3/2023.09") < text.index("source slurm/python_env.sh"), f.name
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash here")
    env = {**os.environ, "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")}
    env.pop("PRMOBO_ENV", None)

    def run(needs):
        return subprocess.run([bash, "-c", "set -euo pipefail; source slurm/python_env.sh; echo reached"],
                              cwd=str(ROOT), env={**env, "PRMOBO_NEEDS": needs}, capture_output=True, text=True)
    ok = run("torch botorch gpytorch")
    assert ok.returncode == 0 and "reached" in ok.stdout and ok.stdout.startswith("python: "), ok.stdout + ok.stderr
    bad = run("torch no_such_package_xyz")
    assert bad.returncode == 3 and "reached" not in bad.stdout and "no_such_package_xyz" in bad.stdout


def test_probe_task_counts_as_started_after_its_imports(tmp_path, monkeypatch):
    """A probe task whose imports fail (a Python without the packages) leaves neither a start
    marker nor a row, so --collect reports the pair as NOT RUN and not as KILLED."""
    _, work, lists = _generate(tmp_path / "gen", "--problems", "dtlz2_m5", "--families", "main")
    pm = _load_script("probe_many")
    root = tmp_path / "gen"
    monkeypatch.setattr(pm, "ROOT", root)
    monkeypatch.setattr(pm, "LISTS", lists)
    monkeypatch.setattr(pm, "ROWS", root / "output" / "_gate" / "probe_many")
    monkeypatch.setattr(pm, "SUMMARY", root / "output" / "_gate" / "probe_many_summary.json")
    cfgs = lists / "probe_configs.txt"
    assert pm.main(["--list", "--configs", str(cfgs)]) == 0
    tasks = lists / "probe_tasks_c4.txt"
    monkeypatch.setitem(sys.modules, "stress_probe", None)            # the import of the probe's first module fails
    saved = list(sys.path)
    try:
        with pytest.raises(ImportError):
            pm.run_task(0, tasks, 10.0)
    finally:
        sys.path[:] = saved
    assert not list(pm.ROWS.glob("*.started")) and not list(pm.ROWS.glob("*.json"))
    assert pm.main(["--collect", "--configs", str(cfgs)]) == 1
    summary = json.loads(pm.SUMMARY.read_text())
    assert set(summary["meta"]["counts"]) == {"NOT RUN"} and summary["meta"]["complete"] is False
