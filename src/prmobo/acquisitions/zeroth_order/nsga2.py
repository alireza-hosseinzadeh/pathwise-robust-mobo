"""Steady-state NSGA-II on SMC robust summary vectors (``nsga2``).

NSGA-II (Deb et al., 2002) adapted to the q = 1 protocol in its steady-state
form: each ``ask`` produces one offspring by binary-tournament selection
(non-domination rank, then crowding distance), simulated binary crossover,
and polynomial mutation; each ``tell`` inserts the offspring and truncates
the population back to ``ZO_POPULATION`` by fast non-dominated sorting with
crowding-distance tie-breaks.

The multi-objective fitness vector of a design is the *robust summary
vector* of its SMC survival-contour measure, ``E_{Pi_x}[z] = sum_l pi_l
z_l`` (maximisation): non-dominated sorting therefore ranks designs by the
realisable robust trade-offs that the paper's SMC measure certifies, not by
their noiseless nominal outcomes.
"""

from __future__ import annotations

from typing import List

import torch

from .base import ZerothOrderOptimizer


def _fast_nondominated_sort(F: torch.Tensor) -> List[List[int]]:
    """Fronts of maximisation objective matrix ``F (n x M)``."""
    n = F.shape[0]
    dominates = [[] for _ in range(n)]
    dominated_count = [0] * n
    fronts: List[List[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            ge = bool((F[p] >= F[q]).all())
            gt = bool((F[p] > F[q]).any())
            if ge and gt:
                dominates[p].append(q)
            else:
                le = bool((F[q] >= F[p]).all())
                lt = bool((F[q] > F[p]).any())
                if le and lt:
                    dominated_count[p] += 1
        if dominated_count[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in dominates[p]:
                dominated_count[q] -= 1
                if dominated_count[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return [f for f in fronts if f]


def _crowding_distance(F: torch.Tensor, front: List[int]) -> torch.Tensor:
    k = len(front)
    dist = torch.zeros(k, dtype=F.dtype)
    if k <= 2:
        return torch.full((k,), float("inf"), dtype=F.dtype)
    sub = F[front]
    for m in range(F.shape[1]):
        order = torch.argsort(sub[:, m])
        span = float(sub[order[-1], m] - sub[order[0], m])
        dist[order[0]] = dist[order[-1]] = float("inf")
        if span <= 0:
            continue
        for j in range(1, k - 1):
            dist[order[j]] += float(
                (sub[order[j + 1], m] - sub[order[j - 1], m]) / span
            )
    return dist


class NSGA2Optimizer(ZerothOrderOptimizer):

    def _post_initialize(self) -> None:
        self.n_pop = max(4, int(self.cfg.ZO_POPULATION))
        idx = list(range(self.X.shape[0]))[-self.n_pop:]
        self.pop = [self.X[i].clone() for i in idx]
        while len(self.pop) < self.n_pop:
            self.pop.append(self._uniform(1).squeeze(0))
        self._refresh_ranks()

    # ------------------------------------------------------------------
    def _objectives(self) -> torch.Tensor:
        return torch.stack([self.vector_fitness(x) for x in self.pop])

    def _refresh_ranks(self) -> None:
        Fmat = self._objectives()
        self._Fmat = Fmat
        fronts = _fast_nondominated_sort(Fmat)
        self.rank = torch.zeros(len(self.pop), dtype=torch.long)
        self.crowd = torch.zeros(len(self.pop), dtype=Fmat.dtype)
        for r, front in enumerate(fronts):
            self.rank[front] = r
            self.crowd[front] = _crowding_distance(Fmat, front)

    def _tournament(self) -> torch.Tensor:
        n = len(self.pop)
        i = int(torch.randint(n, (1,), generator=self.gen).item())
        j = int(torch.randint(n, (1,), generator=self.gen).item())
        if (self.rank[i], -float(self.crowd[i])) <= \
                (self.rank[j], -float(self.crowd[j])):
            return self.pop[i]
        return self.pop[j]

    def _sbx(self, p1: torch.Tensor, p2: torch.Tensor) -> torch.Tensor:
        eta = self.cfg.ZO_NSGA_ETA_CROSSOVER
        u = torch.rand(self.dim, generator=self.gen,
                       dtype=self.ctx.dtype).to(self.ctx.device)
        beta = torch.where(
            u <= 0.5,
            (2 * u) ** (1.0 / (eta + 1)),
            (1.0 / (2 * (1 - u))) ** (1.0 / (eta + 1)),
        )
        child = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
        return child

    def _poly_mutation(self, x: torch.Tensor) -> torch.Tensor:
        eta = self.cfg.ZO_NSGA_ETA_MUTATION
        prob = self.cfg.ZO_NSGA_MUTATION_PROB or (1.0 / self.dim)
        u = torch.rand(self.dim, generator=self.gen,
                       dtype=self.ctx.dtype).to(self.ctx.device)
        do = torch.rand(self.dim, generator=self.gen,
                        dtype=self.ctx.dtype).to(self.ctx.device) < prob
        delta = torch.where(
            u < 0.5,
            (2 * u) ** (1.0 / (eta + 1)) - 1,
            1 - (2 * (1 - u)) ** (1.0 / (eta + 1)),
        )
        return torch.where(do, x + delta, x)

    # ------------------------------------------------------------------
    def ask(self, iteration: int) -> torch.Tensor:
        child = self._sbx(self._tournament(), self._tournament())
        child = self._poly_mutation(child)
        return self._clip01(child).reshape(1, -1)

    def _post_tell(self, x: torch.Tensor, y: torch.Tensor) -> None:
        self.pop.append(x.clone())
        Fmat = self._objectives()
        fronts = _fast_nondominated_sort(Fmat)
        keep: List[int] = []
        for front in fronts:
            if len(keep) + len(front) <= self.n_pop:
                keep.extend(front)
            else:
                crowd = _crowding_distance(Fmat, front)
                order = torch.argsort(crowd, descending=True)
                need = self.n_pop - len(keep)
                keep.extend([front[int(o)] for o in order[:need]])
                break
        self.pop = [self.pop[i] for i in keep]
        self._refresh_ranks()


def make_nsga2(ctx, cfg, seed) -> NSGA2Optimizer:
    return NSGA2Optimizer(ctx=ctx, cfg=cfg, seed=seed)
