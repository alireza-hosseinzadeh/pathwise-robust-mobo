"""Zeroth-order (derivative-free) robust optimisers: shared machinery.

These methods use *only* point evaluations -- no gradients, no GP surrogate.
Their selection signal is the SMC robustness measure of the paper: every
evaluated design ``x`` is summarised by the high-fidelity SMC survival-
contour representative measure ``Pi_x`` (:mod:`prmobo.contours.smc`, run
with a reduced budget controlled by the ``ZO_SMC_*`` config keys), and

* the **scalar fitness** of ``x`` is its expected path-wise hypervolume
  contribution against the archive,

      fit(x) = E_paths[ sum_l pi_{x,l} HVI(z_{x,l} | F_path) ],

  i.e. exactly the marginal EHVR gain that the benchmark's evaluation layer
  measures -- estimated with ``ZO_FITNESS_PATHS`` sampled archive paths; and

* the **vector fitness** (used by NSGA-II) is the measure's expectation
  ``E_{Pi_x}[z] = sum_l pi_{x,l} z_{x,l}``, a realisable robust summary
  vector.

SMC measures and fitness values are memoised per design.  All randomness is
drawn from explicit generators seeded from the method seed, so every
optimiser is reproducible.  Note that, like the external EHVR metric, the
SMC fitness queries the perturbation oracle ``f(x + xi)``; the benchmark
reports these methods as oracle-assisted derivative-free baselines and does
not charge oracle calls to the nominal evaluation budget (the same
convention as the shared evaluation layer).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

import torch

from ...config import Config
from ...contours.smc import smc_contour_representatives
from ...hv.hypervolume import (
    batched_hvi_against_cells,
)
from ...hv.paths import build_cached_path_decompositions
from ...problems import ProblemContext
from ...utils.sampling import make_generator


class ZerothOrderOptimizer(ABC):
    """Ask/tell interface matching the q = 1 benchmark protocol."""

    def __init__(self, ctx: ProblemContext, cfg: Config, seed: int):
        self.ctx = ctx
        self.cfg = cfg
        self.seed = int(seed)
        self.gen = make_generator(seed)
        self.dim = ctx.dim
        self.X: torch.Tensor = torch.empty(0, self.dim, **ctx.tkwargs)
        self.Y: torch.Tensor = torch.empty(0, ctx.M, **ctx.tkwargs)
        self._measures: Dict[bytes, Dict[str, object]] = {}
        self._scalar_fitness: Dict[bytes, float] = {}

    # ------------------------------------------------------------------
    # SMC robustness measures and fitness
    # ------------------------------------------------------------------
    def _smc_cfg(self) -> Config:
        return self.cfg.with_overrides({
            "SMC_PARTICLES": self.cfg.ZO_SMC_PARTICLES,
            "SMC_REFERENCE_SAMPLES": self.cfg.ZO_SMC_REFERENCE_SAMPLES,
            "SMC_STAGES": self.cfg.ZO_SMC_STAGES,
        })

    def _key(self, x: torch.Tensor) -> bytes:
        return x.detach().cpu().numpy().tobytes()

    def measure(self, x: torch.Tensor) -> Dict[str, object]:
        """Memoised SMC representative measure of one design."""
        key = self._key(x)
        if key not in self._measures:
            design_seed = self.seed + 7919 * (len(self._measures) + 1)
            self._measures[key] = smc_contour_representatives(
                x=x, ctx=self.ctx, cfg=self._smc_cfg(), seed=design_seed
            )
        return self._measures[key]

    def _archive_paths(self) -> Dict[str, torch.Tensor]:
        reps = [self.measure(self.X[i])["reps"]
                for i in range(self.X.shape[0])]
        weights = [self.measure(self.X[i])["weights"]
                   for i in range(self.X.shape[0])]
        gen = make_generator(self.seed + 31 * self.X.shape[0])
        return build_cached_path_decompositions(
            reps_by_design=reps, weights_by_design=weights,
            ref_point=self.ctx.ref_point,
            path_samples=self.cfg.ZO_FITNESS_PATHS,
            cfg=self.cfg, generator=gen,
        )

    def scalar_fitness(self, x: torch.Tensor,
                       archive_cache: Dict[str, torch.Tensor] | None = None
                       ) -> float:
        """Expected path-wise HVI of ``x``'s SMC measure vs. the archive."""
        key = self._key(x)
        if key in self._scalar_fitness:
            return self._scalar_fitness[key]
        m = self.measure(x)
        cache = archive_cache if archive_cache is not None \
            else self._archive_paths()
        hvi = batched_hvi_against_cells(
            candidate_points=m["reps"].unsqueeze(0),
            lower_cells=cache["lower"], upper_cells=cache["upper"],
            cell_mask=cache["mask"],
        ).squeeze(0)                                    # R x L
        per_path = (hvi * m["weights"].unsqueeze(0)).sum(dim=-1)
        fit = float((per_path @ cache["path_weights"].to(per_path)).item())
        self._scalar_fitness[key] = fit
        return fit

    def vector_fitness(self, x: torch.Tensor) -> torch.Tensor:
        """Robust summary vector ``E_{Pi_x}[z]`` (maximisation)."""
        m = self.measure(x)
        return (m["reps"] * m["weights"].unsqueeze(-1)).sum(dim=0)

    # ------------------------------------------------------------------
    # Protocol
    # ------------------------------------------------------------------
    def initialize(self, X0: torch.Tensor, Y0: torch.Tensor) -> None:
        self.X = X0.detach().clone()
        self.Y = Y0.detach().clone()
        self._post_initialize()

    def _post_initialize(self) -> None:  # optional hook
        pass

    def tell(self, x: torch.Tensor, y: torch.Tensor) -> None:
        self.X = torch.cat([self.X, x.reshape(1, -1)], dim=0)
        self.Y = torch.cat([self.Y, y.reshape(1, -1)], dim=0)
        self._post_tell(x.reshape(-1), y.reshape(-1))

    def _post_tell(self, x: torch.Tensor, y: torch.Tensor) -> None:
        pass

    @abstractmethod
    def ask(self, iteration: int) -> torch.Tensor:
        """Return the next candidate, shape ``1 x d`` in ``[0, 1]^d``."""

    # ------------------------------------------------------------------
    def _clip01(self, x: torch.Tensor) -> torch.Tensor:
        return x.clamp(0.0, 1.0)

    def _uniform(self, n: int) -> torch.Tensor:
        u = torch.rand(n, self.dim, generator=self.gen,
                       dtype=self.ctx.dtype)
        return u.to(self.ctx.device)

    def archive_ranked_by_fitness(self) -> Tuple[torch.Tensor, List[float]]:
        cache = self._archive_paths()
        fits = [self.scalar_fitness(self.X[i], cache)
                for i in range(self.X.shape[0])]
        order = sorted(range(len(fits)), key=lambda i: -fits[i])
        return self.X[order], [fits[i] for i in order]
