"""CMA-ES on the SMC path-wise robust fitness (``cma_es``).

A compact (mu/mu_w, lambda)-CMA-ES (Hansen & Ostermeier, 2001; Hansen, 2016)
adapted to the q = 1 ask/tell protocol: each benchmark iteration evaluates
one member of the current population; once ``lambda`` members are told, the
strategy performs its rank-one and rank-mu covariance updates and samples the
next generation.  The maximised fitness of a design is its SMC path-wise
hypervolume contribution (see ``zeroth_order/base.py``); CMA-ES minimises,
so the negative fitness is used internally.

Population size defaults to ``ZO_POPULATION``; the initial mean is the best
archive member under the SMC fitness and the initial step size is
``ZO_CMA_SIGMA0`` in the unit cube.
"""

from __future__ import annotations

import math
from typing import List

import torch

from .base import ZerothOrderOptimizer


class CMAESOptimizer(ZerothOrderOptimizer):

    def _post_initialize(self) -> None:
        d = self.dim
        self.lam = max(4, int(self.cfg.ZO_POPULATION))
        self.mu = self.lam // 2
        w = torch.log(torch.tensor(self.mu + 0.5)) \
            - torch.log(torch.arange(1, self.mu + 1, dtype=torch.double))
        self.weights = (w / w.sum()).to(**self.ctx.tkwargs)
        self.mueff = float(1.0 / (self.weights ** 2).sum())

        self.cc = (4 + self.mueff / d) / (d + 4 + 2 * self.mueff / d)
        self.cs = (self.mueff + 2) / (d + self.mueff + 5)
        self.c1 = 2 / ((d + 1.3) ** 2 + self.mueff)
        self.cmu = min(
            1 - self.c1,
            2 * (self.mueff - 2 + 1 / self.mueff)
            / ((d + 2) ** 2 + self.mueff),
        )
        self.damps = 1 + 2 * max(
            0.0, math.sqrt((self.mueff - 1) / (d + 1)) - 1
        ) + self.cs
        self.chiN = math.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d ** 2))

        X_ranked, _ = self.archive_ranked_by_fitness()
        self.mean = X_ranked[0].clone()
        self.sigma = float(self.cfg.ZO_CMA_SIGMA0)
        self.C = torch.eye(d, **self.ctx.tkwargs)
        self.ps = torch.zeros(d, **self.ctx.tkwargs)
        self.pc = torch.zeros(d, **self.ctx.tkwargs)
        self.gen_count = 0

        self._pop: List[torch.Tensor] = []
        self._zs: List[torch.Tensor] = []
        self._fits: List[float] = []
        self._sample_population()

    # ------------------------------------------------------------------
    def _sample_population(self) -> None:
        d = self.dim
        evals, vecs = torch.linalg.eigh(self.C)
        evals = evals.clamp_min(1e-14)
        A = vecs @ torch.diag(evals.sqrt())
        self._pop, self._zs = [], []
        for _ in range(self.lam):
            z = torch.randn(d, generator=self.gen,
                            dtype=self.ctx.dtype).to(self.ctx.device)
            x = self._clip01(self.mean + self.sigma * (A @ z))
            self._pop.append(x)
            self._zs.append(z)
        self._fits = []
        self._A = A

    def ask(self, iteration: int) -> torch.Tensor:
        return self._pop[len(self._fits)].reshape(1, -1)

    def _post_tell(self, x: torch.Tensor, y: torch.Tensor) -> None:
        cache = self._archive_paths()
        self._fits.append(-self.scalar_fitness(x, cache))  # minimise
        if len(self._fits) < self.lam:
            return

        # Generation update ------------------------------------------------
        order = sorted(range(self.lam), key=lambda i: self._fits[i])
        sel_x = torch.stack([self._pop[i] for i in order[: self.mu]])
        sel_z = torch.stack([self._zs[i] for i in order[: self.mu]])

        old_mean = self.mean.clone()
        self.mean = (self.weights.unsqueeze(-1) * sel_x).sum(dim=0)
        z_mean = (self.weights.unsqueeze(-1) * sel_z).sum(dim=0)

        self.ps = (1 - self.cs) * self.ps + math.sqrt(
            self.cs * (2 - self.cs) * self.mueff
        ) * z_mean
        hsig = float(self.ps.norm()) / math.sqrt(
            1 - (1 - self.cs) ** (2 * (self.gen_count + 1))
        ) / self.chiN < 1.4 + 2 / (self.dim + 1)
        self.pc = (1 - self.cc) * self.pc + (
            math.sqrt(self.cc * (2 - self.cc) * self.mueff)
            * (self.mean - old_mean) / max(self.sigma, 1e-12)
            if hsig else 0.0
        )

        y_sel = (sel_x - old_mean) / max(self.sigma, 1e-12)
        rank_mu = torch.einsum("k,ki,kj->ij", self.weights, y_sel, y_sel)
        self.C = (
            (1 - self.c1 - self.cmu) * self.C
            + self.c1 * (torch.outer(self.pc, self.pc)
                         + (0.0 if hsig else self.cc * (2 - self.cc))
                         * self.C)
            + self.cmu * rank_mu
        )
        self.C = 0.5 * (self.C + self.C.T)

        self.sigma *= math.exp(
            (self.cs / self.damps)
            * (float(self.ps.norm()) / self.chiN - 1)
        )
        self.sigma = float(min(max(self.sigma, 1e-4), 0.6))
        self.gen_count += 1
        self._sample_population()


def make_cma_es(ctx, cfg, seed) -> CMAESOptimizer:
    return CMAESOptimizer(ctx=ctx, cfg=cfg, seed=seed)
