"""Benchmark problems, input-noise models, and the run context.

The :class:`ProblemContext` bundles everything problem-specific that used to
live in module-level globals of the monolithic runner: the objective, its
bounds, the number of objectives, the MVaR level, the hypervolume reference
point, tensor kwargs, and the perturbation factory.  Every other module
receives an explicit context instead of reading globals.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Tuple, Union

import numpy as np
import torch

from botorch.test_functions.base import ConstrainedBaseTestProblem
from botorch.test_functions.multi_objective import (
    GMM,
    ConstrainedBraninCurrin,
    DiscBrake,
    Penicillin,
    ToyRobust,
    WeldedBeam,
)
from botorch.utils.sampling import draw_sobol_normal_samples, draw_sobol_samples
from botorch.utils.transforms import unnormalize
from gpytorch.distributions import MultivariateNormal

from .config import Config

# Optional MARS-repository integration --------------------------------------
_mars_utils = None
try:  # pragma: no cover - optional dependency
    _mars_utils = importlib.import_module("robust_mobo.experiment_utils")
except ImportError:
    _mars_utils = None

mars_get_problem = getattr(_mars_utils, "get_problem", None)
mars_get_perturbations = getattr(_mars_utils, "get_perturbations", None)


# Default reference points for the standard benchmark suite (maximisation).
_DEFAULT_REFERENCE_POINTS: Dict[str, Tuple[float, ...]] = {
    "toy": (-14.1951, -3.1887),
    "toyrobust": (-14.1951, -3.1887),
    "1d_toy": (-14.1951, -3.1887),
}


def get_problem_from_name(name: str):
    """Return the benchmark problem, using the MARS factory when installed."""
    if mars_get_problem is not None:
        return mars_get_problem(name=name)

    key = name.lower()
    if key in {"toy", "toyrobust", "1d_toy"}:
        return ToyRobust(negate=True)
    if key == "gmm2":
        return GMM(num_objectives=2, negate=True)
    if key == "gmm3":
        return GMM(num_objectives=3, negate=True)
    if key in {"gmm4", "gmm_4obj"}:
        return GMM(num_objectives=4, negate=True)
    if key in {"constrained_branin_currin", "bc", "bc_v2"}:
        return ConstrainedBraninCurrin(negate=True)
    if key == "welded_beam":
        return WeldedBeam(negate=True)
    if key == "disc_brake":
        return DiscBrake(negate=True)
    if key in {"penicillin", "penicillin_v2"}:
        return Penicillin(negate=True)
    if key == "dtlz2":
        from botorch.test_functions.multi_objective import DTLZ2
        return DTLZ2(dim=6, num_objectives=2, negate=True)
    if key == "zdt1":
        from botorch.test_functions.multi_objective import ZDT1
        return ZDT1(dim=6, num_objectives=2, negate=True)
    if key == "vehicle_safety":
        from botorch.test_functions.multi_objective import VehicleSafety
        return VehicleSafety(negate=True)
    if key == "car_side_impact":
        from botorch.test_functions.multi_objective import CarSideImpact
        return CarSideImpact(negate=True)
    # ---- remaining BoTorch multi-objective catalogue -----------------------
    _simple = {
        "branin_currin": "BraninCurrin", "bnh": "BNH", "constr": "CONSTR",
        "srn": "SRN", "osy": "OSY", "welded_beam": "WeldedBeam",
    }
    _scalable_d6 = {
        "dh1": "DH1", "dh2": "DH2", "dh3": "DH3", "dh4": "DH4",
        "zdt2": "ZDT2", "zdt3": "ZDT3", "c2dtlz2": "C2DTLZ2",
        "mw7": "MW7",
    }
    _dtlz = {"dtlz1": "DTLZ1", "dtlz3": "DTLZ3", "dtlz4": "DTLZ4",
             "dtlz5": "DTLZ5", "dtlz7": "DTLZ7"}
    if key in _simple:
        from botorch.test_functions import multi_objective as _mo
        return getattr(_mo, _simple[key])(negate=True)
    if key in _scalable_d6:
        from botorch.test_functions import multi_objective as _mo
        return getattr(_mo, _scalable_d6[key])(dim=6, negate=True)
    if key in _dtlz:
        from botorch.test_functions import multi_objective as _mo
        return getattr(_mo, _dtlz[key])(dim=6, num_objectives=2, negate=True)
    raise ValueError(
        f"Unknown FUNCTION_NAME={name!r}. Install the MARS repository for its "
        "full problem factory, or add the problem to get_problem_from_name()."
    )


@dataclass
class ProblemContext:
    """Explicit run context threaded through all modules."""

    cfg: Config
    problem: Any
    device: torch.device
    dtype: torch.dtype
    M: int
    alpha: float
    ref_point: torch.Tensor
    standard_bounds: torch.Tensor
    is_constrained: bool = False
    num_constraints: int = 0
    # Per-constraint slack standard deviation of the observed data; set each
    # iteration by the benchmark loop under CONSTRAINT_HANDLING =
    # "feasibility_weighted" and read by acquisitions/feasibility.py.
    slack_scale: torch.Tensor | None = None
    _pert_cache: Dict[Tuple[int, int], Any] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------
    @property
    def tkwargs(self) -> Dict[str, Any]:
        return {"dtype": self.dtype, "device": self.device}

    @property
    def dim(self) -> int:
        return int(self.problem.dim)

    # ------------------------------------------------------------------
    def eval_problem(self, X: torch.Tensor) -> torch.Tensor:
        """Evaluate the objective from normalised ``[0, 1]^d`` inputs.

        Constrained problems use *feasibility masking*: any realisation that
        violates a constraint is mapped to the reference point, so it carries
        zero hypervolume and enters the GP data as a penalised observation.
        This makes every method constraint-aware through the data itself and
        keeps the EHVR semantics of the unconstrained protocol; the fully
        feasibility-weighted acquisition is described in the paper's
        constrained-extension section.
        """
        Y, slack = self.eval_problem_raw(X)
        if slack is not None:
            feas = (slack >= 0).all(dim=-1)
            Y = torch.where(
                feas.unsqueeze(-1), Y, self.ref_point.to(Y).expand_as(Y)
            )
        return Y

    def eval_problem_raw(
        self, X: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        """Raw objectives and (for constrained problems) constraint slacks.

        Returns ``(Y_raw, slack)`` with ``slack`` of shape ``N x C`` (BoTorch
        convention: feasible iff every slack ``>= 0``), or ``(Y_raw, None)``
        for unconstrained problems.  This is the single true-function entry
        point; :meth:`eval_problem` derives the hard-masked view used by the
        default protocol and by the exact EHVR evaluation.
        """
        X_orig = unnormalize(X, self.problem.bounds)
        X_orig = X_orig.clamp(min=self.problem.bounds[0], max=self.problem.bounds[1])
        Y = self.problem(X_orig)
        slack = (self.problem.evaluate_slack(X_orig)
                 if self.is_constrained else None)
        return Y, slack

    def generate_initial_data(self, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
        X = draw_sobol_samples(
            bounds=self.standard_bounds, n=self.cfg.N_INITIAL_POINTS, q=1, seed=seed
        ).squeeze(-2).to(**self.tkwargs)
        Y = self.eval_problem(X)
        return X, Y

    # ------------------------------------------------------------------
    # Perturbation generation.  Mirrors robust_mobo.experiment_utils but is
    # deterministic through explicit seeds and never touches the global RNG.
    # ------------------------------------------------------------------
    def get_perturbations(
        self, n_w: int, seed: int
    ) -> Union[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        key = (int(n_w), int(seed))
        if key in self._pert_cache:
            return self._pert_cache[key]
        out = self._build_perturbations(n_w=n_w, seed=seed)
        self._pert_cache[key] = out
        return out

    def _build_perturbations(self, n_w: int, seed: int):
        cfg = self.cfg
        kwargs = dict(cfg.PERTURBATION_KWARGS)
        method = kwargs.pop("method")

        if mars_get_perturbations is not None:
            state = torch.random.get_rng_state()
            torch.manual_seed(seed)
            np.random.seed(seed)
            out = mars_get_perturbations(
                n_w=n_w,
                dim=self.dim,
                tkwargs=self.tkwargs,
                bounds=self.problem.bounds.to(self.device),
                method=method,
                **kwargs,
            )
            torch.random.set_rng_state(state)
            return out

        bounds = self.problem.bounds.to(self.device)
        span = bounds[1] - bounds[0]
        tk = self.tkwargs

        if "mean" in kwargs:
            scaled_mean = torch.tensor(kwargs["mean"], **tk) / span
        elif "scaled_mean" in kwargs:
            scaled_mean = torch.tensor(kwargs["scaled_mean"], **tk)
        else:
            scaled_mean = torch.zeros_like(span)

        if method == "sobol-normal":
            std = kwargs.get("std_dev")
            if std is None:
                raise ValueError("std_dev is required for sobol-normal perturbations.")
            scaled_std = torch.tensor(std, **tk) / span
            base = draw_sobol_normal_samples(d=self.dim, n=n_w, seed=seed, **tk)
            return scaled_mean + base * scaled_std
        if method == "sobol-mvn":
            covar = kwargs.get("covariance_matrix")
            if covar is None:
                raise ValueError("covariance_matrix is required for sobol-mvn.")
            scaled_covar = torch.tensor(covar, **tk) / (
                span.unsqueeze(0) * span.unsqueeze(1)
            )
            base = draw_sobol_normal_samples(d=self.dim, n=n_w, seed=seed, **tk)
            mvn = MultivariateNormal(mean=scaled_mean, covariance_matrix=scaled_covar)
            return mvn.sample(sample_shape=torch.Size([n_w]), base_samples=base)
        if method == "uniform":
            delta = kwargs.get("delta")
            if delta is None:
                raise ValueError("delta is required for uniform perturbations.")
            std_bounds = torch.zeros(2, self.dim, **tk)
            std_bounds[1] = 1.0
            scaled_delta = torch.tensor(delta, **tk) / span
            u = draw_sobol_samples(bounds=std_bounds, n=n_w, q=1, seed=seed).squeeze(1)
            return scaled_mean + (u - 0.5) * (2.0 * scaled_delta)
        if method == "heteroscedastic_linear_normal":
            base = draw_sobol_normal_samples(d=self.dim, n=n_w, seed=seed, **tk)
            base = base * kwargs.get("scale")
            offset = kwargs.get("constant_offset", 0.0)

            def out(X: torch.Tensor) -> torch.Tensor:
                return scaled_mean.to(X) + (offset + X.unsqueeze(-2)) * base.to(X)

            return out
        if method == "heteroscedastic_sigmoid_1d":
            base = draw_sobol_normal_samples(d=self.dim, n=n_w, seed=seed, **tk)
            base = base * kwargs.get("scale")

            def out(X: torch.Tensor) -> torch.Tensor:
                gate = 1 + torch.sigmoid((0.5 - X[..., :1].unsqueeze(-2)) / 0.5)
                return scaled_mean.to(X) + gate * base.to(X)

            return out
        raise ValueError(f"Unknown perturbation method: {method}")

    # ------------------------------------------------------------------
    def exact_noisy_outcomes(self, x: torch.Tensor, n_noise: int, seed: int
                             ) -> torch.Tensor:
        """Exact perturbed outcomes ``Y_x = f(x + xi)`` for evaluation."""
        if x.ndim == 1:
            x = x.unsqueeze(0)
        perturbations = self.get_perturbations(n_w=n_noise, seed=seed)
        if callable(perturbations):
            noise = perturbations(x).squeeze(0)
        else:
            noise = perturbations.to(x)
        X_perturbed = x.expand(n_noise, -1) + noise
        return self.eval_problem(X_perturbed)


def build_context(cfg: Config) -> ProblemContext:
    if cfg.DEVICE == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.DEVICE)
    tkwargs = {"dtype": cfg.DTYPE, "device": device}

    problem = get_problem_from_name(cfg.FUNCTION_NAME).to(**tkwargs)
    is_constrained = isinstance(problem, ConstrainedBaseTestProblem)
    M = int(getattr(problem, "num_objectives", 2))

    if cfg.REFERENCE_POINT is not None:
        if len(cfg.REFERENCE_POINT) != M:
            raise ValueError(
                f"REFERENCE_POINT has length {len(cfg.REFERENCE_POINT)} but the "
                f"problem has M={M} objectives."
            )
        ref_point = torch.tensor(cfg.REFERENCE_POINT, **tkwargs)
    else:
        default = _DEFAULT_REFERENCE_POINTS.get(cfg.FUNCTION_NAME.lower())
        if default is not None and len(default) == M:
            ref_point = torch.tensor(default, **tkwargs)
        elif getattr(problem, "ref_point", None) is not None:
            # BoTorch problems carry a canonical (negated) reference point.
            ref_point = problem.ref_point.to(**tkwargs)
        else:
            raise ValueError(
                "Set REFERENCE_POINT in the config; the problem "
                f"{cfg.FUNCTION_NAME!r} has M={M} objectives."
            )

    standard_bounds = torch.ones(2, problem.dim, **tkwargs)
    standard_bounds[0] = 0.0

    return ProblemContext(
        cfg=cfg,
        problem=problem,
        device=device,
        dtype=cfg.DTYPE,
        M=M,
        alpha=cfg.ALPHA,
        ref_point=ref_point,
        standard_bounds=standard_bounds,
        is_constrained=is_constrained,
        num_constraints=int(getattr(problem, "num_constraints", 0) or 0),
    )
