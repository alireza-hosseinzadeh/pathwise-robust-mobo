"""EHVR path machinery: exactness, MC consistency, determinism, union gap."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from prmobo.config import Config
from prmobo.hv.paths import (
    build_cached_path_decompositions,
    exact_or_mc_ehvr,
    union_hypervolume,
)
from prmobo.utils.sampling import make_generator

REF = torch.tensor([0.0, 0.0], dtype=torch.double)


def _measures():
    reps = [
        torch.tensor([[2.0, 3.0], [3.0, 1.0]], dtype=torch.double),
        torch.tensor([[1.0, 4.0], [4.0, 2.0]], dtype=torch.double),
    ]
    weights = [
        torch.tensor([0.6, 0.4], dtype=torch.double),
        torch.tensor([0.3, 0.7], dtype=torch.double),
    ]
    return reps, weights


def test_exact_enumeration_value():
    reps, weights = _measures()
    out = exact_or_mc_ehvr(reps, weights, REF, mc_paths=10,
                           exact_enum_threshold=100, seed=0)
    # Manual enumeration of the 4 paths.
    from prmobo.hv.hypervolume import hypervolume_general

    expected = 0.0
    for i, wi in enumerate(weights[0]):
        for j, wj in enumerate(weights[1]):
            pts = torch.stack([reps[0][i], reps[1][j]])
            expected += float(wi * wj) * hypervolume_general(pts, REF)
    assert out["mode"] == "exact"
    assert abs(out["ehvr"] - expected) < 1e-10


def test_mc_estimator_approaches_exact():
    reps, weights = _measures()
    exact = exact_or_mc_ehvr(reps, weights, REF, mc_paths=10,
                             exact_enum_threshold=100, seed=0)["ehvr"]
    mc = exact_or_mc_ehvr(reps, weights, REF, mc_paths=4000,
                          exact_enum_threshold=1, seed=0)
    assert mc["mode"] == "mc"
    assert abs(mc["ehvr"] - exact) < 0.05 * max(exact, 1.0)


def test_mc_is_deterministic_given_seed():
    reps, weights = _measures()
    a = exact_or_mc_ehvr(reps, weights, REF, 500, 1, seed=42)["ehvr"]
    b = exact_or_mc_ehvr(reps, weights, REF, 500, 1, seed=42)["ehvr"]
    assert a == b


def test_union_hv_upper_bounds_ehvr():
    reps, weights = _measures()
    ehvr = exact_or_mc_ehvr(reps, weights, REF, 10, 100, seed=0)["ehvr"]
    assert union_hypervolume(reps, REF) >= ehvr - 1e-12


def test_cached_decompositions_deterministic():
    reps, weights = _measures()
    cfg = Config()
    caches = [
        build_cached_path_decompositions(
            reps, weights, REF, path_samples=16, cfg=cfg,
            generator=make_generator(7),
        )
        for _ in range(2)
    ]
    assert torch.equal(caches[0]["lower"], caches[1]["lower"])
    assert torch.equal(caches[0]["path_weights"], caches[1]["path_weights"])
