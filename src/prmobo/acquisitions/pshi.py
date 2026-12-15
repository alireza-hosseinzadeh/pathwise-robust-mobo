"""PSHI: path-wise scalarised hypervolume improvement (BoTorch/torch version).

The hypervolume of a finite set F above the reference point r is an average
over directions w on the positive part of the unit sphere (Zhang & Golovin,
2020):

    HV(F; r) = c_M * E_w[ max_{y in F} s_w(y)^M ],
    s_w(y)   = min_m ((y_m - r_m) / w_m)_+ ,
    c_M      = pi^{M/2} / (2^M Gamma(M/2 + 1)).

Applied to the *realised* front of the evaluated designs -- every design
implemented under one draw of the input noise -- the path-averaged robust
hypervolume is c_M E_w E_xi[S_w(X; xi)] with S_w(X; xi) = max_i s_w(y_i(xi_i))^M,
and the greedy marginal gain of a candidate x is a one-dimensional expected
improvement against a random incumbent:

    PSHI-E(x)    = c_M * mean_{s,l} ( s_{w_l}(y_x^{(s)})^M - T_{s l} )_+ ,
    PSHI-CVaR(x) = c_M * mean_l [ CVaR^-_a{ max(T_{s l}, g_{s l}) }_s - CVaR^-_a{ T_{s l} }_s ] ,

with T_{s l} = max_i s_{w_l}(y_i^{(s)})^M the incumbent's scalarised realised
value on sample path s.  Sample paths, perturbations and directions are drawn
once per surrogate and reused for every candidate and every greedy step
(common random numbers), so the acquisition is a deterministic function of x.

No box decompositions, no hypervolume routine, no contour program, no joint
posterior over perturbed points: sample paths are evaluated at one perturbed
input per path and design (the same contract as ``path_ehvi``, which this
module reuses for the path model and the perturbation draws).

The positive part is kept exact: a zero means the candidate improves on the
incumbent under no sampled scenario, which is information.
"""

from __future__ import annotations

from typing import Callable

import torch
from botorch.acquisition.acquisition import AcquisitionFunction

from ..config import Config
from ..problems import ProblemContext
from .feasibility import is_soft_constrained, make_soft_masker
from .path_ehvi import (
    _candidate_perturbations,
    _draw_path_model,
    _factor_candidate_perturbations,
    _factor_perturbations,
    _joint_perturbations,
    _shared_perturbations,
)


# The scalarization kernels live in ``prmobo.hv.scalarization`` so that the
# evaluation code uses the same direction law, constant and quantile
# convention as the acquisition. They are re-exported here for the tests.
from ..hv.scalarization import (  # noqa: E402,F401
    RISK_FORMS,
    c_M,
    capped_mean,
    cvar_lower,
    direction_weights,
    hv_scalarize,
    sample_directions,
    scalarised_gain,
    var_lower,
)


# ---------------------------------------------------------------------------
# The acquisition
# ---------------------------------------------------------------------------

class PSHIAcquisition(AcquisitionFunction):
    """Path-wise scalarised hypervolume improvement.

    ``risk`` selects the form (paper names in brackets):
      ``"jcvar"``, ``"jvar"``  risk taken last, over builds, of the realised-front
                               hypervolume (PSHI-J; the realisable measure J);
      ``"cvar"``, ``"var"``    risk taken per direction, then averaged
                               (PSHI-CVaR targets Q_CVaR; PSHI-MVaR targets Q_VaR);
      ``"mean"``               the risk-neutral expectation (PSHI-E);
      ``"capped"``             the capped expectation E[min(H, tau)] of the
                               realised-front hypervolume (PSHI-tau, v2.9.2):
                               submodular for every fixed cap, so the greedy
                               step carries a (1 - 1/e) guarantee; the cap is
                               PSHI_CAP_MULT times the lower PSHI_CAP_QUANTILE-
                               quantile of the incumbent's per-build volumes
                               (the level ALPHA unless the quantile is set).
    """

    def __init__(self, model, X_baseline: torch.Tensor, ctx: ProblemContext,
                 cfg: Config, seed: int, risk: str = "mean"):
        super().__init__(model=model)
        self.ctx = ctx
        self.cfg = cfg
        self.risk = str(risk).lower()
        if self.risk not in RISK_FORMS:
            raise ValueError(f"risk must be one of {RISK_FORMS}; got {risk!r}")
        self.alpha = float(ctx.alpha)
        self.S = int(cfg.PSHI_SAMPLES)
        self.L = int(cfg.PSHI_DIRECTIONS)
        self.M = int(ctx.M)
        self.scalarization = str(getattr(cfg, "PSHI_SCALARIZATION", "hypervolume"))
        self.direction_law = str(getattr(cfg, "PSHI_DIRECTION_LAW", "sphere"))
        # The noise coupling inside the acquisition: "independent" (one draw per
        # design), "common" (one draw shared by every design of a scenario) or
        # "factor" (v2.9.8: the shared-factor model at PSHI_FACTOR_SHARE, whose
        # ends are the two forms). "robust" is the wrapper RobustCouplingPSHI.
        self.coupling = str(getattr(cfg, "PSHI_NOISE_COUPLING", "independent"))
        if self.coupling == "robust":
            raise ValueError("PSHI_NOISE_COUPLING='robust' is built by RobustCouplingPSHI (get_pshi_jcvar_robust)")
        self.share = float(getattr(cfg, "PSHI_FACTOR_SHARE", 0.5)) if self.coupling == "factor" else None
        self.common_noise = self.coupling == "common"
        # Independent form under a heteroscedastic law: "shared" base draws (up to
        # v2.9.6) or one base draw per design (v2.9.7; see path_ehvi._joint_perturbations).
        self.callable_draws = str(getattr(cfg, "PATH_CALLABLE_DRAWS", "shared"))
        # PSHI-tau: the cap is a multiple of a lower quantile of the incumbent's
        # per-build volumes; a quantile that is unset or outside (0, 1] means
        # the level alpha. Held fixed within an iteration, so the greedy batch
        # step optimises one submodular function (supplement, Theorem S4.1).
        q = getattr(cfg, "PSHI_CAP_QUANTILE", None)
        self.cap_quantile = float(q) if q is not None and 0.0 < float(q) <= 1.0 else self.alpha
        self.cap_mult = float(getattr(cfg, "PSHI_CAP_MULT", 1.0))
        self.tau = float("inf")
        # c_M converts the direction average of s_w^M into a volume; under the
        # Chebyshev ablation there is no such constant and the value is a
        # weighted directional improvement, so the constant is set to one.
        self.cM = c_M(self.M) if self.scalarization == "hypervolume" else 1.0
        self.ref = ctx.ref_point.to(X_baseline)
        self.soft = is_soft_constrained(ctx, cfg)
        self.soft_masker: Callable[[torch.Tensor], torch.Tensor] = make_soft_masker(ctx, cfg)

        # Shared randomness for the whole iteration: paths, perturbations, directions.
        self.path_model, path_seed = _draw_path_model(model, self.S, seed)
        self.pert_seed = 40_000 + path_seed
        self.W = sample_directions(self.L, self.M, seed=self.pert_seed + 2,
                                   dtype=X_baseline.dtype, device=X_baseline.device,
                                   law=self.direction_law)
        # Importance weights (None unless the law asks for them). A positive
        # per-direction factor commutes with every operation downstream: the
        # maximum over designs, the lower-tail risk over builds (positively
        # homogeneous), the positive part and the direction average, so it is
        # applied once, to the scalarised values themselves.
        self.dir_weight = direction_weights(self.W, self.direction_law)
        self.X_baseline = X_baseline.detach()
        self.normalize = bool(getattr(cfg, "PSHI_NORMALIZE", False))
        self.scale = None                     # set by _build_incumbent under PSHI_NORMALIZE
        self._build_incumbent()

    # ------------------------------------------------------------------
    def _objectives(self, outputs: torch.Tensor, hard: bool) -> torch.Tensor:
        """Model outputs ``... x (M[+C])`` -> objectives ``... x M`` (masking or soft)."""
        if outputs.shape[-1] == self.M:
            return outputs
        if not hard:
            return self.soft_masker(outputs)
        Y = outputs[..., : self.M]
        slack = outputs[..., self.M:]
        feasible = (slack >= 0).all(dim=-1, keepdim=True)
        return torch.where(feasible, Y, self.ref.to(Y).expand_as(Y))

    def _scalarize(self, Y: torch.Tensor) -> torch.Tensor:
        """``(..., M)`` outcomes -> ``(..., L)`` scalarised values, importance-weighted
        per direction when the direction law requires it. Under PSHI_NORMALIZE
        (v2.11.0) the outcomes are first rescaled to ``(y - r) / scale``."""
        if self.scale is None:
            s = hv_scalarize(Y, self.ref, self.W, kind=self.scalarization)
        else:
            s = hv_scalarize((Y - self.ref.to(Y)) / self.scale.to(Y), torch.zeros_like(self.ref).to(Y),
                             self.W, kind=self.scalarization)
        return s if self.dir_weight is None else s * self.dir_weight

    def _build_incumbent(self) -> None:
        X = self.X_baseline
        t = int(X.shape[0])
        with torch.no_grad():
            if t == 0:
                self.T = torch.zeros(self.S, self.L, dtype=X.dtype, device=X.device)
                self.Sd = torch.zeros(self.S, 0, self.L, dtype=X.dtype, device=X.device)
            else:
                xi = self._baseline_perturbations(X)                              # S x t x d
                Xp = (X.unsqueeze(0) + xi).clamp(0.0, 1.0)                        # S x t x d
                Yb = self._objectives(self.path_model(Xp), hard=True)             # S x t x M
                if self.normalize:
                    # the largest sampled value above r per objective, fixed for the iteration
                    s = Yb.reshape(-1, self.M).max(dim=0).values - self.ref.to(Yb)
                    self.scale = torch.where(s > 0, s, torch.ones_like(s)).detach()
                self.Sd = self._scalarize(Yb)                                     # S x t x L
                self.T = self.Sd.max(dim=1).values                                # S x L
            if self.risk == "cvar":
                self.T_cvar = cvar_lower(self.T, self.alpha, dim=0)              # L
            elif self.risk == "var":
                self.T_var = var_lower(self.T, self.alpha, dim=0)                # L
            elif self.risk == "union":
                # PSHI-U (ablation of the union rule): the risk is taken per
                # design and per direction, then the maximum over designs, as
                # in the union-MVaR yardstick. Nothing is joint.
                self.U0 = (var_lower(self.Sd, self.alpha, dim=0).max(dim=0).values
                           if t else torch.zeros(self.L, dtype=X.dtype, device=X.device))   # L
            elif self.risk == "capped":
                # PSHI-tau: H_s = c_M mean_l T_sl is build s's realised-front
                # hypervolume; the cap is set from the incumbent's own builds
                # and the target is E[min(H, tau)]. An empty or all-masked
                # incumbent gives tau = 0, which is replaced by no cap at all
                # (the risk-neutral form) rather than a dead acquisition.
                self.H0 = self.cM * self.T.mean(dim=1)                          # S
                tau = self.cap_mult * float(var_lower(self.H0.unsqueeze(0), self.cap_quantile, dim=1)) if t else 0.0
                self.tau = tau if tau > 0.0 else float("inf")
                self.H0_capped = capped_mean(self.H0.unsqueeze(0), self.tau, dim=1)  # 1
            elif self.risk in ("jcvar", "jvar"):
                # PSHI-J: the risk is taken LAST. H_s = c_M mean_l T_sl is the
                # hypervolume of build s's realised front (the identity applied
                # to that front); the target is CVaR / VaR over builds of H,
                # i.e. the realisable measure J, not the direction-wise Q.
                self.H0 = self.cM * self.T.mean(dim=1)                          # S
                f = cvar_lower if self.risk == "jcvar" else var_lower
                self.H0_risk = f(self.H0.unsqueeze(0), self.alpha, dim=1)        # 1
        self.n_baseline = t

    def incumbent_value(self) -> float:
        """The incumbent collection's value of this form's target (the measure
        the gain is added to): ``J_rho(X_t)`` for PSHI-J, ``V_E(X_t)`` for
        PSHI-E; used by the robust form to express gains relative to it."""
        if self.risk in ("jcvar", "jvar"):
            return float(self.H0_risk)
        if self.risk == "mean":
            return float(self.cM * self.T.mean())
        raise ValueError(f"incumbent_value is defined for the mean and the PSHI-J forms, not {self.risk!r}")

    # ------------------------------------------------------------------
    def _baseline_perturbations(self, X: torch.Tensor) -> torch.Tensor:
        """``S x t x d``: independent draws per (path, design), or under the
        common-shock model one draw per path shared by every design.

        v2.9.7: the shared draw comes from ``_shared_perturbations``, which under
        a heteroscedastic law shares the base draw and scales it by each design;
        up to v2.9.6 every design took the first design's scaled draw. Under an
        additive law the draws are unchanged, bit for bit."""
        if self.coupling == "factor":
            return _factor_perturbations(self.ctx, X, self.S, self.pert_seed, self.share)
        if not self.common_noise:
            return _joint_perturbations(self.ctx, X, self.S, self.pert_seed,
                                        callable_draws=self.callable_draws)
        return _shared_perturbations(self.ctx, X, self.S, self.pert_seed)

    def _candidate_perturbations(self, X: torch.Tensor) -> torch.Tensor:
        """``b x S x 1 x d``: the candidate's own draws, or the shared draws
        (the same seed as the incumbents' under the common shock)."""
        if self.coupling == "factor":
            return _factor_candidate_perturbations(self.ctx, X, self.S, self.pert_seed, self.share)
        seed = self.pert_seed if self.common_noise else self.pert_seed + 1
        return _candidate_perturbations(self.ctx, X, self.S, seed)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """``X``: ``b x 1 x d`` (batches are built greedily by the loop)."""
        if X.shape[-2] != 1:
            raise ValueError("PSHIAcquisition scores one candidate per batch element; "
                             "q > 1 is handled by the sequential greedy loop.")
        xi_c = self._candidate_perturbations(X)                                  # b x S x 1 x d
        Xp = (X.unsqueeze(-3) + xi_c).clamp(0.0, 1.0)                            # b x S x 1 x d
        out = self.path_model(Xp)                                                # b x S x 1 x (M+C)
        z = self._objectives(out[..., 0, :], hard=False)                          # b x S x M
        g = self._scalarize(z)                                                   # b x S x L
        if self.risk == "union":
            Uc = var_lower(g, self.alpha, dim=1)                                  # b x L
            return self.cM * (Uc - self.U0.unsqueeze(0)).clamp_min(0.0).mean(dim=1)
        if self.risk == "mean":
            return self.cM * (g - self.T.unsqueeze(0)).clamp_min(0.0).mean(dim=(1, 2))
        with_x = torch.maximum(self.T.unsqueeze(0), g)                            # b x S x L
        if self.risk == "capped":
            H1 = self.cM * with_x.mean(dim=2)                                     # b x S
            return capped_mean(H1, self.tau, dim=1) - self.H0_capped
        if self.risk in ("jcvar", "jvar"):
            H1 = self.cM * with_x.mean(dim=2)                                     # b x S
            f = cvar_lower if self.risk == "jcvar" else var_lower
            return f(H1, self.alpha, dim=1) - self.H0_risk
        if self.risk == "var":
            # PSHI-MVaR: per direction, the alpha-quantile of the best realised
            # scalarised value is the radial function of the MVaR set of the
            # realised front (Theorem radial); its boundary point in every
            # direction is attained by a realisation. The gain is exactly the
            # increase of that set's hypervolume, direction by direction.
            v = var_lower(with_x, self.alpha, dim=1)                              # b x L
            return self.cM * (v - self.T_var.unsqueeze(0)).mean(dim=1)
        cv = cvar_lower(with_x, self.alpha, dim=1)                                # b x L
        return self.cM * (cv - self.T_cvar.unsqueeze(0)).mean(dim=1)


class RobustCouplingPSHI(AcquisitionFunction):
    """PSHI robust to the noise coupling (v2.9.8): the smallest relative gain over
    the shares of the shared-factor model in ``PSHI_ROBUST_SHARES``.

    One ``PSHIAcquisition`` per share, all on the same sample paths (the path
    model is cached per surrogate), the same directions and the same base
    draws, so the members differ only in how the draws are mixed. The value is
    ``min_share gain_share(x) / scale_share``, with ``scale_share`` the
    incumbent's value of the target under that share when it is positive and
    one otherwise (an empty or fully masked incumbent): a relative gain, since
    the common-shock values run below the independent ones. For the risk-
    neutral form every member is monotone and submodular, so the minimum is a
    robust-submodular objective (Krause et al., 2008); for PSHI-J it is not,
    as for every member (Theorem noratio of the paper).
    """

    def __init__(self, model, X_baseline: torch.Tensor, ctx: ProblemContext,
                 cfg: Config, seed: int, risk: str = "jcvar"):
        super().__init__(model=model)
        shares = tuple(float(s) for s in getattr(cfg, "PSHI_ROBUST_SHARES", (0.0, 0.5, 1.0)))
        self.shares = shares
        self.members = torch.nn.ModuleList()
        self.scales = []
        for share in shares:
            member_cfg = cfg.with_overrides({"PSHI_NOISE_COUPLING": "factor", "PSHI_FACTOR_SHARE": share})
            member = PSHIAcquisition(model=model, X_baseline=X_baseline, ctx=ctx, cfg=member_cfg,
                                     seed=seed, risk=risk)
            value = member.incumbent_value()
            self.members.append(member)
            self.scales.append(value if value > 0.0 else 1.0)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        gains = torch.stack([member(X) / scale for member, scale in zip(self.members, self.scales)], dim=0)
        return gains.min(dim=0).values


# ---------------------------------------------------------------------------
# Registry factories
# ---------------------------------------------------------------------------

def get_pshi_e(model, X_baseline, ctx, cfg, seed) -> PSHIAcquisition:
    return PSHIAcquisition(model=model, X_baseline=X_baseline, ctx=ctx, cfg=cfg,
                           seed=seed, risk="mean")


def get_pshi_cvar(model, X_baseline, ctx, cfg, seed) -> PSHIAcquisition:
    return PSHIAcquisition(model=model, X_baseline=X_baseline, ctx=ctx, cfg=cfg,
                           seed=seed, risk="cvar")


def get_pshi_mvar(model, X_baseline, ctx, cfg, seed) -> PSHIAcquisition:
    """PSHI-MVaR: the realisable, joint MVaR form (alpha-quantile per direction)."""
    return PSHIAcquisition(model=model, X_baseline=X_baseline, ctx=ctx, cfg=cfg,
                           seed=seed, risk="var")


def get_pshi_jcvar(model, X_baseline, ctx, cfg, seed) -> PSHIAcquisition:
    """PSHI-J (CVaR): risk taken last, over builds, of the realised-front hypervolume."""
    return PSHIAcquisition(model=model, X_baseline=X_baseline, ctx=ctx, cfg=cfg,
                           seed=seed, risk="jcvar")


def get_pshi_jvar(model, X_baseline, ctx, cfg, seed) -> PSHIAcquisition:
    """PSHI-J (VaR): the alpha-quantile over builds of the realised-front hypervolume."""
    return PSHIAcquisition(model=model, X_baseline=X_baseline, ctx=ctx, cfg=cfg,
                           seed=seed, risk="jvar")


def get_pshi_capped(model, X_baseline, ctx, cfg, seed) -> PSHIAcquisition:
    """PSHI-tau: the capped expectation E[min(H, tau)] of the realised-front
    hypervolume, the submodular surrogate of the CVaR form (supplement, S4)."""
    return PSHIAcquisition(model=model, X_baseline=X_baseline, ctx=ctx, cfg=cfg,
                           seed=seed, risk="capped")


def get_pshi_union(model, X_baseline, ctx, cfg, seed) -> PSHIAcquisition:
    """PSHI-U: the union rule of the MVaR yardstick as an acquisition (ablation)."""
    return PSHIAcquisition(model=model, X_baseline=X_baseline, ctx=ctx, cfg=cfg,
                           seed=seed, risk="union")


def get_pshi_jcvar_factor(model, X_baseline, ctx, cfg, seed) -> PSHIAcquisition:
    """PSHI-J under the shared-factor model at PSHI_FACTOR_SHARE (v2.9.8); the
    registry sets the coupling, so the share is the only setting to choose."""
    return PSHIAcquisition(model=model, X_baseline=X_baseline, ctx=ctx, cfg=cfg,
                           seed=seed, risk="jcvar")


def get_pshi_jcvar_robust(model, X_baseline, ctx, cfg, seed) -> RobustCouplingPSHI:
    """PSHI-J robust to the coupling: the smallest relative gain over PSHI_ROBUST_SHARES (v2.9.8)."""
    return RobustCouplingPSHI(model=model, X_baseline=X_baseline, ctx=ctx, cfg=cfg,
                              seed=seed, risk="jcvar")
