"""prmobo: path-wise robust multi-objective Bayesian optimization.

Reference implementation for the paper "Path-wise Robust Multi-Objective
Bayesian Optimization under Input Noise: Survival-Contour Representatives and
Path-Averaged Hypervolume".

The benchmark harness requires torch / botorch / gpytorch.  The
:mod:`prmobo.theory` subpackage (submodular lower bound + validation
experiments BV-1/2/3) is deliberately numpy-only and remains importable when
torch is absent; in that case the torch-backed top-level symbols are simply
unavailable.
"""

__version__ = "2.2.1"

try:  # torch-backed core (benchmark harness)
    from .config import Config, load_config, parse_args_and_load_config  # noqa: F401
    from .problems import ProblemContext, build_context  # noqa: F401
except ModuleNotFoundError as _err:  # pragma: no cover - torch-free installs
    if _err.name not in {"torch", "botorch", "gpytorch"}:
        raise
    Config = load_config = parse_args_and_load_config = None  # type: ignore
    ProblemContext = build_context = None  # type: ignore
