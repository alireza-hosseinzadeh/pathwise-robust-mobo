"""Path-wise robust hypervolume improvement on Gaussian-process sample paths.

The target
----------
For evaluated designs ``X = {x_1, ..., x_t}`` and independent input
perturbations ``xi_i ~ P_xi``, the *realised front* is the nondominated set
of ``{f(x_i + xi_i)}`` and its hypervolume ``H(X; xi)`` is a scalar random
variable.  The path-averaged robust hypervolume of the paper's eq.
(ehvr-direct) is ``E[H]``; its risk-averse counterpart is ``CVaR_alpha[H]``,
the mean of the worst ``(1 - alpha)`` fraction of realisations.  Every point
that ever enters ``H`` is an attained outcome, so the measure is realisable
by construction (the support-dimension theorem is what rules the MVaR
thresholds *out*; nothing here can leave the support), and it scores only
outcomes that co-occur under one noise draw (the union rule cannot).

The acquisition
---------------
The one-step expected gain of that target under the posterior, estimated on
``S`` joint samples: draw ``S`` posterior sample paths ``f~_s`` once per
iteration by pathwise conditioning (Matheron's rule with kernel feature
maps; Wilson et al., 2020), draw one perturbation per (sample, design), and
score a candidate ``x`` by

    mean:  (1/S) sum_s  HVI( f~_s(x + xi_c^s) | F_s )
    cvar:  CVaR_alpha_s[ H_s + HVI_s(x) ]  -  CVaR_alpha_s[ H_s ]

where ``F_s`` is the realised front of the evaluated (and pending) designs
under sample ``s`` and ``H_s`` its hypervolume.  With ``S = 1`` the mean
form is a Thompson-style rule.

Why this replaces the representative acquisition
------------------------------------------------
No inner contour program, no implicit-function gradients, no representative
measures inside the optimiser, and -- because sample paths are evaluated
pointwise -- no joint posterior over ``n_baseline x N_W_MODEL`` points.  The
Sobol dimension cap and the memory growth of the v2.2.1 campaign cannot
occur.  Target consistency is exact: conditional on the sample paths the
acquisition *is* the marginal gain of the evaluation target, with no
"conditional on the representative measures" caveat.  The mean form keeps
the submodularity lemma (each ``H_s`` is a coverage function; the average is
a nonnegative mixture); the CVaR form does not in general, and is treated as
the risk-averse extension.

Improvements are smoothed exactly as in qLogNEHVI (softplus edges with a
per-objective temperature, log of the mean), which removes the zero plateau
that kept the representative acquisition flat for the first iterations of
``dtlz4``; ``PATH_ACQ_SMOOTH=False`` restores the hard indicator.

Common random numbers
---------------------
Sample paths and perturbations are drawn once per surrogate and reused for
every candidate and every greedy batch step of that iteration, so the
acquisition is a deterministic, smooth function of ``x`` and the differences
between candidates -- what the optimiser actually needs -- carry no Monte
Carlo noise of their own.

Noise coupling (v2.9.7)
-----------------------
By default every (sample, design) pair has its own draw: the independent
model. ``PATH_NOISE_COUPLING="common"`` (method ``path_ehvi_cs``) shares one
draw per sample among the evaluated designs and the candidate: the common
shock under which the conditional Pareto front of Trappler et al. (2025)
compares designs, so that the mean form is their integrated EHVI on sample
paths, with the realised front of the evaluated designs in place of their
plug-in conditional front.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple

import torch
from botorch.acquisition.acquisition import AcquisitionFunction

from ..config import Config
from ..hv.hypervolume import (
    hypercell_bounds_for_fixed_front,
    hypervolume_general,
)
from ..problems import ProblemContext, factor_mix, require_gaussian_law
from .feasibility import (
    is_soft_constrained,
    make_soft_masker,
)

try:  # BoTorch >= 0.12
    from botorch.sampling.pathwise import get_matheron_path_model
except ImportError as _err:  # pragma: no cover - environment dependent
    get_matheron_path_model = None
    _IMPORT_ERROR = _err


# ---------------------------------------------------------------------------
# Sample-path cache: one draw per surrogate, shared across greedy steps
# ---------------------------------------------------------------------------

_PATH_CACHE: Dict[str, object] = {"model": None, "S": None, "seed": None,
                                  "path_model": None}


def _draw_path_model(model, S: int, seed: int):
    """Deterministic ensemble of ``S`` posterior sample paths for ``model``.

    Reused while the surrogate object is the same, so every greedy step of
    one iteration scores its candidate against the same realisations.
    """
    if get_matheron_path_model is None:  # pragma: no cover
        raise ImportError(
            "path_ehvi needs botorch.sampling.pathwise.get_matheron_path_model "
            f"(BoTorch >= 0.12): {_IMPORT_ERROR!r}")
    if (_PATH_CACHE["model"] is model and _PATH_CACHE["S"] == S
            and _PATH_CACHE["path_model"] is not None):
        return _PATH_CACHE["path_model"], int(_PATH_CACHE["seed"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        path_model = get_matheron_path_model(
            model, sample_shape=torch.Size([int(S)]), ensemble_as_batch=True)
    _PATH_CACHE.update(model=model, S=S, seed=int(seed),
                       path_model=path_model)
    return path_model, int(seed)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Design i's own stream is seed + DESIGN_SEED_STRIDE * i, as in the evaluator, so
# adding a design never changes the draws of the earlier ones and the candidate's
# stream (seed + 1) is not a design's.
DESIGN_SEED_STRIDE = 1000


def _joint_perturbations(ctx: ProblemContext, X: torch.Tensor, S: int,
                         seed: int, callable_draws: str = "shared") -> torch.Tensor:
    """One perturbation per (sample, design): ``S x n x d`` in the unit cube,
    design ``i`` from its own pseudo-random stream ``seed + 1000 i``.

    v2.9.8. Up to v2.9.7 the draws came from scrambled Sobol sequences: for an
    additive law design ``i`` took every ``n``-th row of one sequence of
    ``S n`` points, a strided subsequence that is not a sample of the law
    (per-design means of up to two standard deviations at ``S = 256``), and
    under a heteroscedastic law each design took a block of such a sequence
    (``callable_draws="independent"``) or the same base draws as every other
    design (``"shared"``, the campaigns up to v2.9.6, a common shock among the
    incumbents). Scrambled Sobol sequences with different seeds are also
    strongly correlated draw for draw, so no assignment of Sobol sequences
    gives independent designs. Pseudo-random streams do, at the Monte Carlo
    error of ``S`` draws. ``callable_draws="shared"`` keeps the v2.9.6
    behaviour of the heteroscedastic laws for the record.
    """
    n, d = int(X.shape[-2]), int(X.shape[-1])
    if str(callable_draws) == "shared" and callable(ctx.get_perturbations(n_w=int(S), seed=int(seed))):
        pert = ctx.get_perturbations(n_w=int(S), seed=int(seed))
        return pert(X.reshape(n, d)).transpose(0, 1).to(X)        # S x n x d, the same base draws for every design
    rows = []
    for i in range(n):
        pert = ctx.get_perturbations(n_w=int(S), seed=int(seed) + DESIGN_SEED_STRIDE * i, base="pseudo")
        rows.append(pert(X.reshape(n, d)[i:i + 1])[0] if callable(pert) else pert)   # S x d
    return torch.stack(rows, dim=1).to(X)                          # S x n x d


def _shared_perturbations(ctx: ProblemContext, X: torch.Tensor, S: int,
                          seed: int) -> torch.Tensor:
    """The common shock: one draw per sample, shared by every design, ``S x n x d``.

    Matches the common-shock yardstick (``evaluation.py``: one seed for every
    design), whose ``j``-th draw is the same base draw for all designs. Under
    an additive law that is one row per sample; under a heteroscedastic law
    the base draw is shared and each design applies its own scale (v2.9.7; up
    to v2.9.6 the PSHI common branch scaled every design's draw by the first
    design's). The candidate's draws come from ``_candidate_perturbations``
    with the same seed, which returns the same base draws.
    """
    n, d = int(X.shape[-2]), int(X.shape[-1])
    pert = ctx.get_perturbations(n_w=int(S), seed=int(seed))
    if callable(pert):
        return pert(X.reshape(n, d)).transpose(0, 1).to(X)    # S x n x d
    return pert.to(X).view(int(S), 1, d).expand(int(S), n, d)


def _candidate_perturbations(ctx: ProblemContext, X: torch.Tensor, S: int,
                             seed: int, base: str = "sobol") -> torch.Tensor:
    """Perturbations for a batch of candidates ``b x 1 x d`` -> ``b x S x 1 x d``.

    Fixed across forward passes (common random numbers): the additive draws
    are the same ``S`` rows for every candidate, the multiplicative callable
    is deterministic given its seed. ``base="sobol"`` returns the Sobol draws
    of ``seed`` (under the common shock the incumbents' shared draws);
    ``base="pseudo"`` (v2.9.8, the independent coupling) a pseudo-random
    stream of its own, independent of the incumbents' streams.
    """
    b, d = int(X.shape[0]), int(X.shape[-1])
    pert = ctx.get_perturbations(n_w=int(S), seed=int(seed), base=base)
    if callable(pert):
        noise = pert(X.reshape(b, d))                          # b x S x d
        return noise.unsqueeze(-2).to(X)                       # b x S x 1 x d
    return pert.to(X).view(1, int(S), 1, d).expand(b, -1, -1, -1)


# ---------------------------------------------------------------------------
# The shared-factor model (v2.9.8): xi_i = sqrt(share) eta + sqrt(1 - share) eps_i
# ---------------------------------------------------------------------------

def _factor_perturbations(ctx: ProblemContext, X: torch.Tensor, S: int, seed: int,
                          share: float) -> torch.Tensor:
    """``S x n x d`` under the shared-factor model: one draw per scenario shared
    by every design, mixed with one draw per (scenario, design).

    Share ``0`` returns the independent draws of ``_joint_perturbations`` (one
    pseudo-random stream per design) and share ``1`` the Sobol draws of
    ``_shared_perturbations``, both from ``seed`` and bit for bit. In between
    the two are mixed; the shared part is a Sobol sequence and the own parts
    are pseudo-random streams, so they are independent. Under a heteroscedastic
    law both parts are scaled by the design before they are mixed, which is the
    law applied to the mixed base draw because the law is linear in its base
    draw.
    """
    require_gaussian_law(ctx)
    share = float(share)
    if share <= 0.0:
        return _joint_perturbations(ctx, X, S, seed, callable_draws="independent")
    if share >= 1.0:
        return _shared_perturbations(ctx, X, S, seed)
    shared = _shared_perturbations(ctx, X, S, seed)
    own = _joint_perturbations(ctx, X, S, seed, callable_draws="independent")
    return factor_mix(shared, own, share)


def _factor_candidate_perturbations(ctx: ProblemContext, X: torch.Tensor, S: int,
                                    seed: int, share: float) -> torch.Tensor:
    """``b x S x 1 x d`` for candidates: the incumbents' shared Sobol draws
    (``seed``, the same base draws as ``_factor_perturbations``) mixed with the
    candidate's own pseudo-random stream ``seed + 1``, the stream the
    independent form uses. Share ``0`` and ``1`` reproduce the independent and
    the common-shock candidate draws bit for bit."""
    require_gaussian_law(ctx)
    share = float(share)
    if share <= 0.0:
        return _candidate_perturbations(ctx, X, S, seed + 1, base="pseudo")
    if share >= 1.0:
        return _candidate_perturbations(ctx, X, S, seed)
    shared = _candidate_perturbations(ctx, X, S, seed)
    own = _candidate_perturbations(ctx, X, S, seed + 1, base="pseudo")
    return factor_mix(shared, own, share)


def _pad_cells(cells: List[Tuple[torch.Tensor, torch.Tensor]],
               ref: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor,
                                           torch.Tensor]:
    """Stack per-sample hypercells to ``S x C x M`` with a validity mask."""
    S = len(cells)
    M = int(ref.numel())
    C = max(int(lo.shape[0]) for lo, _ in cells)
    lower = ref.view(1, 1, M).expand(S, C, M).clone()
    upper = ref.view(1, 1, M).expand(S, C, M).clone()
    mask = torch.zeros(S, C, dtype=ref.dtype, device=ref.device)
    for s, (lo, up) in enumerate(cells):
        c = int(lo.shape[0])
        lower[s, :c] = lo
        upper[s, :c] = up
        mask[s, :c] = 1.0
    return lower, upper, mask


def _cvar_lower_tail(values: torch.Tensor, alpha: float) -> torch.Tensor:
    """Mean of the worst ``(1 - alpha)`` fraction along the last dim.

    Hypervolume is maximised, so the risk lies in the *lower* tail.
    Differentiable through the selected entries.
    """
    S = int(values.shape[-1])
    k = max(1, int(math.ceil((1.0 - float(alpha)) * S)))
    sorted_vals, _ = torch.sort(values, dim=-1)
    return sorted_vals[..., :k].mean(dim=-1)


# ---------------------------------------------------------------------------
# The acquisition
# ---------------------------------------------------------------------------

class PathwiseRobustHVI(AcquisitionFunction):
    """Expected (or CVaR) improvement of the realised-front hypervolume."""

    def __init__(
        self,
        model,
        X_baseline: torch.Tensor,
        ctx: ProblemContext,
        cfg: Config,
        seed: int,
        risk: str = "mean",
        n_samples: Optional[int] = None,
    ):
        super().__init__(model=model)
        self.ctx = ctx
        self.cfg = cfg
        self.risk = str(risk).lower()
        if self.risk not in ("mean", "cvar"):
            raise ValueError(f"risk must be 'mean' or 'cvar', got {risk!r}")
        self.alpha = float(ctx.alpha)
        self.S = int(n_samples or cfg.PATH_ACQ_SAMPLES)
        self.smooth = bool(cfg.PATH_ACQ_SMOOTH)
        self.use_log = bool(cfg.PATH_ACQ_LOG) and self.risk == "mean"
        self.M = int(ctx.M)
        self.ref = ctx.ref_point.to(X_baseline)
        self.soft = is_soft_constrained(ctx, cfg)
        self.soft_masker: Callable[[torch.Tensor], torch.Tensor] = \
            make_soft_masker(ctx, cfg)

        # v2.9.7: PATH_NOISE_COUPLING="common" shares one draw per sample path
        # among all designs and the candidate (the common shock; method
        # path_ehvi_cs); PATH_CALLABLE_DRAWS sets the independent form's draws
        # under a heteroscedastic law (see _joint_perturbations).
        self.common_noise = str(getattr(cfg, "PATH_NOISE_COUPLING", "independent")) == "common"
        self.callable_draws = str(getattr(cfg, "PATH_CALLABLE_DRAWS", "shared"))

        self.path_model, path_seed = _draw_path_model(model, self.S, seed)
        # Perturbation seed is tied to the path seed so that greedy steps
        # within one iteration share every source of randomness.
        self.pert_seed = 40_000 + path_seed
        self.X_baseline = X_baseline.detach()
        self._build_baseline()

    # ------------------------------------------------------------------
    def _objectives(self, outputs: torch.Tensor, hard: bool) -> torch.Tensor:
        """Model outputs ``... x (M[+C])`` -> objectives ``... x M``.

        Under the feasibility-weighted protocol the surrogate carries the
        constraint slacks; the baseline uses a hard mask (detached), the
        candidate the smooth one (differentiable).  Under the masking
        protocol the surrogate already sees masked objectives.
        """
        if outputs.shape[-1] == self.M:
            return outputs
        if not hard:
            return self.soft_masker(outputs)
        Y = outputs[..., : self.M]
        slack = outputs[..., self.M:]
        feasible = (slack >= 0).all(dim=-1, keepdim=True)
        return torch.where(feasible, Y, self.ref.to(Y).expand_as(Y))

    def _build_baseline(self) -> None:
        X = self.X_baseline
        t = int(X.shape[0])
        with torch.no_grad():
            if t == 0:
                self.lower = self.ref.view(1, 1, -1).expand(self.S, 1, -1)
                self.upper = torch.full_like(self.lower, float("inf"))
                self.mask = torch.ones(self.S, 1, dtype=X.dtype,
                                       device=X.device)
                self.H0 = torch.zeros(self.S, dtype=X.dtype, device=X.device)
                self.scale = torch.ones(self.M, dtype=X.dtype, device=X.device)
                return
            if self.common_noise:
                xi = _shared_perturbations(self.ctx, X, self.S, self.pert_seed)
            else:
                xi = _joint_perturbations(self.ctx, X, self.S, self.pert_seed,
                                          callable_draws=self.callable_draws)
            Xp = (X.unsqueeze(0) + xi).clamp(0.0, 1.0)     # S x t x d
            Yb = self.path_model(Xp)                          # S x t x (M+C)
            Yb = self._objectives(Yb, hard=True)              # S x t x M
            cells, H0 = [], []
            for s in range(self.S):
                lo, up, _ = hypercell_bounds_for_fixed_front(Yb[s], self.ref)
                cells.append((lo, up))
                H0.append(hypervolume_general(Yb[s], self.ref))
            self.lower, self.upper, self.mask = _pad_cells(cells, self.ref)
            self.H0 = torch.tensor(H0, dtype=X.dtype, device=X.device)
            # Per-objective temperature for the smoothed improvement: a
            # fraction of the realised outcome range, never zero.
            finite = Yb[torch.isfinite(Yb).all(dim=-1)]
            span = (finite.max(dim=0).values - finite.min(dim=0).values
                    if finite.numel() else torch.ones(self.M).to(X))
            self.scale = torch.where(span > 0, span, torch.ones_like(span))
        self.n_baseline = t

    # ------------------------------------------------------------------
    def _hvi(self, z: torch.Tensor) -> torch.Tensor:
        """Paired HVI of ``z`` (``b x S x M``) against front ``s``: ``b x S``."""
        zz = z.unsqueeze(-2)                                   # b x S x 1 x M
        edges = torch.minimum(zz, self.upper) - self.lower     # b x S x C x M
        if self.smooth:
            tau = float(self.cfg.PATH_ACQ_TAU) * self.scale    # M
            edges = torch.nn.functional.softplus(edges / tau) * tau
        else:
            edges = edges.clamp_min(0.0)
        vol = edges.prod(dim=-1) * self.mask                   # b x S x C
        return vol.sum(dim=-1)                                 # b x S

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """``X``: ``b x q x d`` (q = 1; batches are built greedily)."""
        if X.shape[-2] != 1:
            raise ValueError(
                "PathwiseRobustHVI scores one candidate per batch element; "
                "q > 1 is handled by the sequential greedy loop.")
        # Under the common shock the candidate takes the incumbents' draws
        # (same seed); otherwise its own.
        xi_c = _candidate_perturbations(
            self.ctx, X, self.S,
            self.pert_seed if self.common_noise else self.pert_seed + 1)   # b x S x 1 x d
        # Perturbed implementations are clamped to the domain exactly as the
        # true outcome law is (ProblemContext.eval_problem_raw clamps).
        Xp = (X.unsqueeze(-3) + xi_c).clamp(0.0, 1.0)          # b x S x 1 x d
        out = self.path_model(Xp)                               # b x S x 1 x (M+C)
        z = self._objectives(out[..., 0, :], hard=False)        # b x S x M
        hvi = self._hvi(z)                                      # b x S

        if self.risk == "mean":
            gain = hvi.mean(dim=-1)                             # b
            if self.use_log:
                return torch.log(gain + 1e-12)
            return gain
        H_with = self.H0.unsqueeze(0) + hvi                     # b x S
        cvar_with = _cvar_lower_tail(H_with, self.alpha)        # b
        cvar_without = _cvar_lower_tail(self.H0.unsqueeze(0), self.alpha)
        return cvar_with - cvar_without


# ---------------------------------------------------------------------------
# Registry factories
# ---------------------------------------------------------------------------

def get_path_ehvi(model, X_baseline, ctx, cfg, seed) -> PathwiseRobustHVI:
    return PathwiseRobustHVI(model=model, X_baseline=X_baseline, ctx=ctx,
                             cfg=cfg, seed=seed, risk="mean")


def get_path_cvar_hvi(model, X_baseline, ctx, cfg, seed) -> PathwiseRobustHVI:
    return PathwiseRobustHVI(model=model, X_baseline=X_baseline, ctx=ctx,
                             cfg=cfg, seed=seed, risk="cvar")


def get_path_ts(model, X_baseline, ctx, cfg, seed) -> PathwiseRobustHVI:
    """Single-sample-path variant: a Thompson-style greedy rule."""
    return PathwiseRobustHVI(model=model, X_baseline=X_baseline, ctx=ctx,
                             cfg=cfg, seed=seed, risk="mean", n_samples=1)
