"""Single-sample-path hypervolume improvement: the RFF family of Daulton et al. (2022).

Daulton et al. (2022) approximate three noisy expected-hypervolume-improvement
acquisitions by one random-Fourier-feature draw of the posterior, so that the
front of the observed designs and the candidate's value are both read off
one deterministic sample: NEHVI-RFF (the nominal objectives), Exp-NEHVI-RFF
(the input-noise expectation) and MVaR-NEHVI-RFF (the union of the per-design
MVaR sets). This module is that family with two substitutions, both named in
the paper:

* the single draw is a posterior sample path by pathwise conditioning
  (Wilson et al., 2020), the alternative Daulton et al. themselves point to,
  rather than a random-Fourier-feature approximation;
* the hypervolume improvement is computed by the ray identity over ``L``
  directions rather than by box decomposition (nominal and expectation
  modes) or by inclusion–exclusion (MVaR mode). For the MVaR mode this is
  exact in the limit of many directions: by the radial theorem, the value
  at risk of the scalarised outcome in direction ``w`` is the radial function
  of the design's MVaR set, and the union of the MVaR sets has radial
  function ``max_i`` of those, so the improvement is the union-MVaR
  hypervolume gain of Daulton et al.'s Definition 4.3 without ever building
  the sets.

The class reuses the PSHI machinery with one path (``PSHI_SAMPLES`` is
overridden to 1 in the registry) and ``N_W_MODEL`` perturbations per design.

Perturbations (``SINGLE_PATH_DRAWS``, v2.9.7). The released code applies one
fixed set of ``n_w`` perturbations to every design, the evaluated ones and the
candidate (BoTorch's ``InputPerturbation``), so the acquisition is a
deterministic function of the candidate. The campaigns (``"position"``, the
default) drew ``n_w * n`` rows for a batch of ``n`` designs and gave each design
its own subset of them: under an additive law a candidate's value then depends on its
position in the batch the optimizer scores, and the raw-sample screening and
the restarts compare candidates under different draws (in two states of 30
designs on each of GMM2, ZDT1, DTLZ2 and VehicleSafety, the rank correlation
between the values of 128 candidates scored in one batch and scored one by one
is 0.49 to 0.92 over 15 cases, and the best candidate differs in seven;
``scripts/implementation_diagnostics.py --position``). ``"crn"`` uses the fixed
set, with which the two agree up to rounding; methods
``expectation_nehvi_1path_crn`` and ``mvar_nehvi_1path_crn``. The nominal mode
draws no perturbation and is unaffected. Under a heteroscedastic law the
designs already share their base draws.
"""

from __future__ import annotations

import torch

from ..config import Config
from ..hv.scalarization import hv_scalarize, var_lower
from ..problems import ProblemContext
from .path_ehvi import _joint_perturbations, _shared_perturbations
from .pshi import PSHIAcquisition

MODES = ("nominal", "expectation", "mvar")


class SinglePathHVI(PSHIAcquisition):
    """Hypervolume improvement of one summary per design on one sample path.

    ``mode="nominal"``: the summary is the path's value at the design.
    ``mode="expectation"``: the mean over ``n_w`` perturbations.
    ``mode="mvar"``: the per-direction value at risk over ``n_w``
    perturbations, i.e. the design's MVaR set through its radial function.
    """

    def __init__(self, model, X_baseline: torch.Tensor, ctx: ProblemContext, cfg: Config,
                 seed: int, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}; got {mode!r}")
        self.mode = mode
        self.n_w = int(cfg.N_W_MODEL)
        self.crn = str(getattr(cfg, "SINGLE_PATH_DRAWS", "position")) == "crn"
        super().__init__(model, X_baseline, ctx, cfg, seed, risk="mean")

    # ------------------------------------------------------------------
    def _summaries(self, X: torch.Tensor, seed: int, hard: bool) -> torch.Tensor:
        """Per-design, per-direction summary of ``X`` (``n x d``) on the path: ``n x L``."""
        if self.mode == "nominal":
            out = self.path_model(X.unsqueeze(0))                                  # 1 x n x (M+C)
            Y = self._objectives(out, hard=hard)[0]                                # n x M
            return hv_scalarize(Y, self.ref, self.W, kind=self.scalarization)      # n x L
        if self.crn:                                                               # one fixed set for every design
            xi = _shared_perturbations(self.ctx, X, self.n_w, self.pert_seed)      # K x n x d
        else:                                                                      # a block of rows per position
            xi = _joint_perturbations(self.ctx, X, self.n_w, seed)                 # K x n x d
        Xp = (X.unsqueeze(0) + xi).clamp(0.0, 1.0).unsqueeze(1)                   # K x 1 x n x d
        Y = self._objectives(self.path_model(Xp), hard=hard)[:, 0]                 # K x n x M
        if self.mode == "expectation":
            return hv_scalarize(Y.mean(dim=0), self.ref, self.W, kind=self.scalarization)   # n x L
        s = hv_scalarize(Y, self.ref, self.W, kind=self.scalarization)             # K x n x L
        return var_lower(s, self.alpha, dim=0)                                     # n x L

    def _build_incumbent(self) -> None:
        X = self.X_baseline
        with torch.no_grad():
            if int(X.shape[0]) == 0:
                self.T = torch.zeros(self.L, dtype=X.dtype, device=X.device)
            else:
                self.T = self._summaries(X, self.pert_seed, hard=True).max(dim=0).values   # L
        self.n_baseline = int(X.shape[0])

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if X.shape[-2] != 1:
            raise ValueError("SinglePathHVI scores one candidate per batch element; "
                             "q > 1 is handled by the sequential greedy loop.")
        g = self._summaries(X[:, 0, :], self.pert_seed + 1, hard=False)           # b x L
        return self.cM * (g - self.T.unsqueeze(0)).clamp_min(0.0).mean(dim=1)     # b


def get_nehvi_1path(model, X_baseline, ctx, cfg, seed) -> SinglePathHVI:
    """NEHVI-RFF of Daulton et al. (2022): nominal HVI on one sample path."""
    return SinglePathHVI(model, X_baseline, ctx, cfg, seed, mode="nominal")


def get_expectation_nehvi_1path(model, X_baseline, ctx, cfg, seed) -> SinglePathHVI:
    """Exp-NEHVI-RFF of Daulton et al. (2022): HVI of the perturbation mean on one path."""
    return SinglePathHVI(model, X_baseline, ctx, cfg, seed, mode="expectation")


def get_mvar_nehvi_1path(model, X_baseline, ctx, cfg, seed) -> SinglePathHVI:
    """MVaR-NEHVI-RFF of Daulton et al. (2022): union-MVaR HVI on one path, by the radial theorem."""
    return SinglePathHVI(model, X_baseline, ctx, cfg, seed, mode="mvar")
