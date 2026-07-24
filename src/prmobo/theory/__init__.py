"""Theory utilities: submodular EHVR, greedy constants, and bound validation.

Backs the paper's non-asymptotic lower bound (submodularity of the
path-averaged robust hypervolume + curvature-refined greedy guarantee +
information-gain error budget) and its empirical validation experiments
BV-1/BV-2/BV-3.  This subpackage is numpy-only; the torch/botorch adapter
for the full benchmark suite lives in :mod:`prmobo.theory.torch_backend`
and is imported lazily.
"""

from .bound import (
    beta_t,
    hv_lipschitz,
    info_gain_error_budget,
    theoretical_floor,
)
from .submodular import (
    EHVRSetFunction,
    epsilon_greedy_floor,
    hv_exact,
    hvi_2d_batch,
    kappa_curvature,
)
from .validate import ValidationConfig, run_validation

__all__ = [
    "EHVRSetFunction",
    "ValidationConfig",
    "beta_t",
    "epsilon_greedy_floor",
    "hv_exact",
    "hvi_2d_batch",
    "hv_lipschitz",
    "info_gain_error_budget",
    "kappa_curvature",
    "run_validation",
    "theoretical_floor",
]
