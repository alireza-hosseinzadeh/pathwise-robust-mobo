"""Bias--variance decomposition on synthetic two-level results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from prmobo.benchmark.bias_variance import bias_variance_analysis, decompose
from prmobo.config import Config


def _fake_results(mu, sd_init, sd_run, method, I=6, R=5, seed=0,
                  init_effects=None):
    """Two-level synthetic results; pass init_effects to pair methods on
    shared initial designs (as the shared-IC protocol does)."""
    rng = np.random.default_rng(seed)
    if init_effects is None:
        init_effects = rng.normal(0.0, sd_init, size=I)
    rows = []
    for i in range(I):
        for r in range(R):
            v = mu + init_effects[i] + rng.normal(0.0, sd_run)
            rows.append({
                "method": method, "seed": 1000 * i + r,
                "init_seed": i, "run_seed": r,
                "final_ehvr": float(v), "ehvr_gain": float(v),
                "ehvr_trajectory": [0.0, float(v)],
            })
    return rows


def test_decompose_recovers_components():
    rng = np.random.default_rng(1)
    I, R = 200, 40
    a = rng.normal(0, 2.0, size=(I, 1))
    e = rng.normal(0, 0.5, size=(I, R))
    V = 10.0 + a + e
    out = decompose(V)
    assert abs(out["grand_mean"] - 10.0) < 0.5
    assert abs(out["sd_init"] - 2.0) < 0.25
    assert abs(out["sd_run"] - 0.5) < 0.05
    assert 0.9 < out["init_share_icc"] < 1.0


def test_analysis_reports_relative_bias():
    cfg = Config()
    cfg.BASELINE_METHOD = "mars"
    cfg.ORACLE_EHVR = 12.0
    shared = np.random.default_rng(7).normal(0.0, 0.5, size=6)
    results = (_fake_results(10.0, 0.5, 0.2, "mars", seed=2,
                             init_effects=shared)
               + _fake_results(10.4, 0.5, 0.2, "rep_ehvi", seed=3,
                               init_effects=shared))
    out = bias_variance_analysis(results, cfg)
    rep = out["methods"]["rep_ehvi"]["final_ehvr"]
    assert abs(rep["bias_vs_oracle"] - (rep["grand_mean"] - 12.0)) < 1e-12
    rel = rep["relative_to_baseline"]
    assert 0.1 < rel["bias_mean_difference"] < 0.7
    assert rel["paired_t_pvalue_cluster"] < 0.05
