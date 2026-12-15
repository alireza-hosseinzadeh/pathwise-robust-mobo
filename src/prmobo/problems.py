"""Benchmark problems, input-noise models, and the run context.

The :class:`ProblemContext` bundles everything problem-specific that used to
live in module-level globals of the monolithic runner: the objective, its
bounds, the number of objectives, the MVaR level, the hypervolume reference
point, tensor kwargs, and the perturbation factory.  Every other module
receives an explicit context instead of reading globals.
"""

from __future__ import annotations

import importlib
import math
import re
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
    # v2.10.0: the many-objective problems (problems_many.py). New names only, so
    # they resolve before the optional MARS factory, which does not know them.
    from .problems_many import many_problem_from_name
    _new = many_problem_from_name(name)
    if _new is not None:
        return _new
    if mars_get_problem is not None:
        return mars_get_problem(name=name)

    key = name.lower()
    # DTLZ at three or more objectives: "dtlz2_m3" is DTLZ2 with M=3 and
    # d = M + 4 (the same k = 5 distance variables as the two-objective
    # "dtlz2" at d=6, so the families differ in M only).
    _many = re.fullmatch(r"(dtlz[1-7])_m(\d+)", key)
    if _many is not None:
        from botorch.test_functions import multi_objective as _mo
        m = int(_many.group(2))
        if m < 2:
            raise ValueError(f"{name!r}: DTLZ needs at least two objectives.")
        return getattr(_mo, _many.group(1).upper())(dim=m + 4, num_objectives=m, negate=True)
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
        # BoTorch's definitions; SRN, CONSTR, C2DTLZ2 and DiscBrake depart from
        # their literature sources (supplement, Section S6.3).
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
        self, n_w: int, seed: int, base: str = "sobol"
    ) -> Union[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        """``n_w`` draws of the law from ``seed``: an ``n_w x d`` tensor for an
        additive law, or a callable ``pert(X) -> n x n_w x d`` for a law that
        scales a base draw by the design.

        ``base`` names the base draws (v2.9.8). ``"sobol"`` is one scrambled
        Sobol sequence, the draws of the campaigns up to v2.9.7: a proper sample
        of the law for ONE design, or for every design when the same draws are
        applied to all (the common shock). ``"pseudo"`` draws the base from a
        pseudo-random generator seeded with ``seed``, which is what independent
        streams for different designs need: scrambled Sobol sequences with
        different seeds are strongly correlated draw for draw (the scrambling
        keeps the stratification of the index and only flips signs), so two
        designs given two seeds are not independent under ``"sobol"``.
        """
        if base not in ("sobol", "pseudo"):
            raise ValueError(f"base must be 'sobol' or 'pseudo'; got {base!r}")
        key = (int(n_w), int(seed), str(base))
        if key in self._pert_cache:
            return self._pert_cache[key]
        out = self._build_perturbations(n_w=n_w, seed=seed, base=base)
        self._pert_cache[key] = out
        return out

    def _base_normal(self, d: int, n_w: int, seed: int, base: str) -> torch.Tensor:
        """``n_w x d`` standard-normal base draws."""
        if base == "pseudo":
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            return torch.randn(int(n_w), int(d), generator=gen, dtype=torch.double).to(**self.tkwargs)
        return draw_sobol_normal_samples(d=int(d), n=int(n_w), seed=int(seed), **self.tkwargs)

    def _base_uniform(self, d: int, n_w: int, seed: int, base: str) -> torch.Tensor:
        """``n_w x d`` base draws uniform on the unit cube."""
        if base == "pseudo":
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            return torch.rand(int(n_w), int(d), generator=gen, dtype=torch.double).to(**self.tkwargs)
        std_bounds = torch.zeros(2, int(d), **self.tkwargs)
        std_bounds[1] = 1.0
        return draw_sobol_samples(bounds=std_bounds, n=int(n_w), q=1, seed=int(seed)).squeeze(1)

    def _build_perturbations(self, n_w: int, seed: int, base: str = "sobol"):
        cfg = self.cfg
        kwargs = dict(cfg.PERTURBATION_KWARGS)
        method = kwargs.pop("method")

        if method == "sobol-normal-rank":
            # Handled here, before the optional MARS factory, which does not
            # know this law (v2.9.2; see rank_deficient_perturbations).
            return rank_deficient_perturbations(
                n_w=n_w, dim=self.dim, bounds=self.problem.bounds.to(self.device),
                seed=seed, tkwargs=self.tkwargs, base=base, **kwargs)

        if mars_get_perturbations is not None and base == "sobol":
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
            z = self._base_normal(self.dim, n_w, seed, base)
            return scaled_mean + z * scaled_std
        if method == "sobol-mvn":
            covar = kwargs.get("covariance_matrix")
            if covar is None:
                raise ValueError("covariance_matrix is required for sobol-mvn.")
            scaled_covar = torch.tensor(covar, **tk) / (
                span.unsqueeze(0) * span.unsqueeze(1)
            )
            z = self._base_normal(self.dim, n_w, seed, base)
            mvn = MultivariateNormal(mean=scaled_mean, covariance_matrix=scaled_covar)
            return mvn.sample(sample_shape=torch.Size([n_w]), base_samples=z)
        if method == "uniform":
            delta = kwargs.get("delta")
            if delta is None:
                raise ValueError("delta is required for uniform perturbations.")
            scaled_delta = torch.tensor(delta, **tk) / span
            u = self._base_uniform(self.dim, n_w, seed, base)
            return scaled_mean + (u - 0.5) * (2.0 * scaled_delta)
        if method == "heteroscedastic_linear_normal":
            z = self._base_normal(self.dim, n_w, seed, base) * kwargs.get("scale")
            offset = kwargs.get("constant_offset", 0.0)

            def out(X: torch.Tensor) -> torch.Tensor:
                return scaled_mean.to(X) + (offset + X.unsqueeze(-2)) * z.to(X)

            return out
        if method == "heteroscedastic_sigmoid_1d":
            z = self._base_normal(self.dim, n_w, seed, base) * kwargs.get("scale")

            def out(X: torch.Tensor) -> torch.Tensor:
                gate = 1 + torch.sigmoid((0.5 - X[..., :1].unsqueeze(-2)) / 0.5)
                return scaled_mean.to(X) + gate * z.to(X)

            return out
        raise ValueError(f"Unknown perturbation method: {method}")

    # ------------------------------------------------------------------
    def exact_noisy_outcomes(self, x: torch.Tensor, n_noise: int, seed: int,
                             base: str = "sobol") -> torch.Tensor:
        """Exact perturbed outcomes ``Y_x = f(x + xi)`` for evaluation."""
        if x.ndim == 1:
            x = x.unsqueeze(0)
        X_perturbed = x.expand(n_noise, -1) + self.exact_perturbations(x, n_noise, seed, base)
        return self.eval_problem(X_perturbed)

    def exact_perturbations(self, x: torch.Tensor, n_noise: int, seed: int,
                            base: str = "sobol") -> torch.Tensor:
        """``n_noise x d`` draws of the law for the design ``x`` (``1 x d``) from ``seed``."""
        perturbations = self.get_perturbations(n_w=n_noise, seed=seed, base=base)
        if callable(perturbations):
            return perturbations(x).squeeze(0)
        return perturbations.to(x)

    def exact_noisy_outcomes_factor(self, x: torch.Tensor, n_noise: int, seed_shared: int,
                                    seed_own: int, share: float) -> torch.Tensor:
        """Exact outcomes under the shared-factor model (v2.9.8): the Sobol draw
        of ``seed_shared`` (the same for every design of the collection, the
        draws of the common-shock yardstick) mixed with the design's own
        pseudo-random draw of ``seed_own`` (the draws of the independent
        yardstick), ``sqrt(share)`` and ``sqrt(1 - share)`` apart. Share ``0``
        is the independent yardstick and share ``1`` the common shock, draw
        for draw; the law must be zero-mean Gaussian in its base draw (the laws
        of the suite except the uniform one)."""
        if x.ndim == 1:
            x = x.unsqueeze(0)
        share = float(share)
        if share <= 0.0:
            return self.exact_noisy_outcomes(x, n_noise, seed_own, base="pseudo")
        if share >= 1.0:
            return self.exact_noisy_outcomes(x, n_noise, seed_shared, base="sobol")
        require_gaussian_law(self)
        noise = factor_mix(self.exact_perturbations(x, n_noise, seed_shared, base="sobol"),
                           self.exact_perturbations(x, n_noise, seed_own, base="pseudo"), share)
        return self.eval_problem(x.expand(n_noise, -1) + noise)


# ---------------------------------------------------------------------------
# The shared-factor model (v2.9.8): xi_i = sqrt(share) eta + sqrt(1 - share) eps_i
# ---------------------------------------------------------------------------

# Laws whose draws are zero-mean Gaussian transforms of a base draw. Mixing two
# independent draw sets of such a law with weights sqrt(share) and
# sqrt(1 - share) leaves the marginal law of every design unchanged and gives
# the designs of a scenario the covariance share * Sigma. The uniform law of
# DiscBrake is not of this kind (a mixture of uniforms is not uniform).
GAUSSIAN_LAWS = ("sobol-normal", "sobol-mvn", "sobol-normal-rank",
                 "heteroscedastic_linear_normal", "heteroscedastic_sigmoid_1d")


def require_gaussian_law(ctx: "ProblemContext") -> None:
    kwargs = dict(ctx.cfg.PERTURBATION_KWARGS)
    method = str(kwargs.get("method", ""))
    if method not in GAUSSIAN_LAWS:
        raise NotImplementedError(
            f"the shared-factor model needs a zero-mean Gaussian perturbation law {GAUSSIAN_LAWS}; "
            f"this problem uses {method!r}")
    if any(k in kwargs for k in ("mean", "scaled_mean")):
        raise NotImplementedError("the shared-factor model assumes a zero-mean perturbation law")


def factor_mix(shared: torch.Tensor, own: torch.Tensor, share: float) -> torch.Tensor:
    """``sqrt(share) * shared + sqrt(1 - share) * own``: the same marginal law when
    the two are independent zero-mean Gaussian draws of it."""
    share = float(share)
    return math.sqrt(share) * shared + math.sqrt(1.0 - share) * own


def rank_deficient_basis(dim: int, rank: int, basis: str = "random",
                         basis_seed: int = 0, axes=None) -> torch.Tensor:
    """``rank x dim`` orthonormal rows spanning the support of a low-rank noise law.

    ``basis="axes"`` takes coordinate directions (``axes``, or the first
    ``rank`` coordinates): a tolerance on a few inputs.  ``basis="random"``
    draws a fixed orthonormal frame from a generator seeded with
    ``basis_seed`` (QR of a Gaussian matrix): one shared drift that mixes
    every coordinate.  Either way the frame depends on the config only, never
    on the perturbation seed, so every draw of the law lives in one subspace.
    """
    dim, rank = int(dim), int(rank)
    if not 1 <= rank <= dim:
        raise ValueError(f"rank must lie in [1, {dim}]; got {rank}")
    if basis == "axes":
        idx = list(range(rank)) if axes is None else [int(a) for a in axes]
        if len(idx) != rank or len(set(idx)) != rank or any(not 0 <= a < dim for a in idx):
            raise ValueError(f"axes must be {rank} distinct coordinates in [0, {dim}); got {axes}")
        B = torch.zeros(rank, dim, dtype=torch.double)
        for j, a in enumerate(idx):
            B[j, a] = 1.0
        return B
    if basis == "random":
        gen = torch.Generator(device="cpu").manual_seed(int(basis_seed))
        A = torch.randn(dim, rank, generator=gen, dtype=torch.double)
        Q, R = torch.linalg.qr(A)                       # dim x rank, orthonormal columns
        Q = Q * torch.sign(torch.diagonal(R)).unsqueeze(0)   # a sign convention, for reproducibility
        return Q.T.contiguous()
    raise ValueError(f"basis must be 'axes' or 'random'; got {basis!r}")


def rank_deficient_perturbations(n_w: int, dim: int, bounds: torch.Tensor, seed: int,
                                 tkwargs: Dict[str, Any], std_dev, rank: int = 1,
                                 basis: str = "random", basis_seed: int = 0,
                                 axes=None, base: str = "sobol", **unused) -> torch.Tensor:
    """The ``sobol-normal-rank`` law: Gaussian implementation noise of rank ``rank``.

    ``xi = (z B) * std_dev`` with ``z`` an ``n_w x rank`` quasi-random standard
    normal sample (the same Sobol draw as ``sobol-normal``) and ``B`` the
    ``rank x dim`` orthonormal frame of :func:`rank_deficient_basis`.  With
    ``rank = dim`` and ``basis="axes"`` this is exactly the isotropic
    ``sobol-normal`` law; with a smaller rank the noise support has dimension
    ``rank`` (the ``r`` of the realizability theorems) while the standard
    deviation along each spanning direction is unchanged, so the full-rank and
    the rank-deficient arm of a controlled experiment differ in the dimension
    of the support and, with it, in the total variance, which scales as
    ``rank / dim``.  ``std_dev`` is in
    the problem's own units (a scalar or one value per coordinate) and is
    rescaled to the unit cube like every other additive law.  Returned:
    ``n_w x dim`` in normalised coordinates.
    """
    if std_dev is None:
        raise ValueError("std_dev is required for sobol-normal-rank perturbations.")
    span = (bounds[1] - bounds[0]).to(**tkwargs)
    scaled_std = torch.tensor(std_dev, **tkwargs) / span            # (dim,) or scalar
    B = rank_deficient_basis(dim, rank, basis=basis, basis_seed=basis_seed, axes=axes).to(**tkwargs)
    if base == "pseudo":
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        z = torch.randn(int(n_w), int(rank), generator=gen, dtype=torch.double).to(**tkwargs)
    else:
        z = draw_sobol_normal_samples(d=int(rank), n=int(n_w), seed=int(seed), **tkwargs)   # n_w x rank
    return (z @ B) * scaled_std


def build_context(cfg: Config) -> ProblemContext:
    if cfg.DEVICE == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.DEVICE)
    tkwargs = {"dtype": cfg.DTYPE, "device": device}

    problem = get_problem_from_name(cfg.FUNCTION_NAME).to(**tkwargs)
    is_constrained = isinstance(problem, ConstrainedBaseTestProblem)
    M = int(getattr(problem, "num_objectives", 2))

    standard_bounds = torch.ones(2, problem.dim, **tkwargs)
    standard_bounds[0] = 0.0

    ctx = ProblemContext(
        cfg=cfg,
        problem=problem,
        device=device,
        dtype=cfg.DTYPE,
        M=M,
        alpha=cfg.ALPHA,
        ref_point=torch.zeros(M, **tkwargs),  # replaced below
        standard_bounds=standard_bounds,
        is_constrained=is_constrained,
        num_constraints=int(getattr(problem, "num_constraints", 0) or 0),
    )
    ctx.ref_point = resolve_reference_point(ctx, cfg, tkwargs)
    return ctx


def resolve_reference_point(ctx: "ProblemContext", cfg: Config,
                            tkwargs) -> torch.Tensor:
    """Reference point for ``cfg``, honouring ``REFERENCE_POINT_MODE``.

    ``"config"``    use ``REFERENCE_POINT`` (or the problem default) as given;
    ``"auto"``      derive it from a deterministic probe of the perturbed
                    outcome cloud (see :mod:`prmobo.reference_points`);
    ``"validate"``  use the configured value but fail fast if no probe
                    outcome can dominate it.

    Every mode ends with an attainability check, so a reference point that
    makes the metric identically zero can no longer pass silently.
    """
    from . import reference_points as rp

    M = ctx.M
    mode = str(getattr(cfg, "REFERENCE_POINT_MODE", "config")).lower()
    if mode not in {"config", "auto", "validate"}:
        raise ValueError(
            "REFERENCE_POINT_MODE must be 'config', 'auto' or 'validate', "
            f"got {mode!r}."
        )

    if mode == "auto":
        ref = rp.cached_reference_point(ctx, cfg)
        ref_point = torch.tensor(ref, **tkwargs)
        cfg.RESOLVED_REFERENCE_POINT = [float(v) for v in ref]
        cfg.RESOLVED_REFERENCE_POINT_SOURCE = "auto-probe"
        # Attainable by construction (every front point of the derivation
        # probe strictly dominates it), so the independent check here is
        # informational and never fatal.
        info = rp.attainability(ctx, cfg, ref)
        print(f"[ref-point] {cfg.FUNCTION_NAME}: using derived {ref}; "
              f"{info['fraction']:.1%} of an independent probe dominates it",
              flush=True)
        return ref_point

    source = "config"
    if cfg.REFERENCE_POINT is not None:
        if len(cfg.REFERENCE_POINT) != M:
            raise ValueError(
                f"REFERENCE_POINT has length {len(cfg.REFERENCE_POINT)} but "
                f"the problem has M={M} objectives."
            )
        ref = [float(v) for v in cfg.REFERENCE_POINT]
    else:
        default = _DEFAULT_REFERENCE_POINTS.get(cfg.FUNCTION_NAME.lower())
        if default is not None and len(default) == M:
            ref = [float(v) for v in default]
            source = "package-default"
        elif getattr(ctx.problem, "ref_point", None) is not None:
            # BoTorch problems carry a canonical (negated) reference point.
            # Several are documented placeholders upstream, which is why the
            # attainability check below is unconditional.
            ref = [float(v) for v in ctx.problem.ref_point]
            source = "botorch-default"
        else:
            raise ValueError(
                "Set REFERENCE_POINT in the config; the problem "
                f"{cfg.FUNCTION_NAME!r} has M={M} objectives."
            )

    cfg.RESOLVED_REFERENCE_POINT = ref
    cfg.RESOLVED_REFERENCE_POINT_SOURCE = source
    if bool(getattr(cfg, "REFERENCE_POINT_CHECK", True)):
        strict = mode == "validate" or bool(
            getattr(cfg, "REFERENCE_POINT_STRICT", True))
        prev, cfg.REFERENCE_POINT_STRICT = (
            getattr(cfg, "REFERENCE_POINT_STRICT", True), strict)
        try:
            rp.check_or_raise(ctx, cfg, ref)
        finally:
            cfg.REFERENCE_POINT_STRICT = prev
    return torch.tensor(ref, **tkwargs)
