"""Differential evolution on the SMC path-wise robust fitness
(``diff_evolution``).

Classic DE/rand/1/bin (Storn & Price, 1997) in its natural steady-state,
one-evaluation-per-iteration form, matching the q = 1 benchmark protocol:
each ``ask`` builds a trial vector for the current target individual by
mutation (``x_a + F (x_b - x_c)``) and binomial crossover; ``tell``
replaces the target if the trial's SMC path-wise fitness is at least as
good.  The population is initialised from the best ``ZO_POPULATION`` archive
members under the SMC fitness (padded with quasi-uniform draws if the
archive is smaller).
"""

from __future__ import annotations

import torch

from .base import ZerothOrderOptimizer


class DifferentialEvolutionOptimizer(ZerothOrderOptimizer):

    def _post_initialize(self) -> None:
        n_pop = max(4, int(self.cfg.ZO_POPULATION))
        X_ranked, fits = self.archive_ranked_by_fitness()
        take = min(n_pop, X_ranked.shape[0])
        pop = [X_ranked[i].clone() for i in range(take)]
        pop_fit = list(fits[:take])
        while len(pop) < n_pop:
            x = self._uniform(1).squeeze(0)
            pop.append(x)
            pop_fit.append(None)  # lazily evaluated on first use as target
        self.pop = pop
        self.pop_fit = pop_fit
        self.target_idx = 0
        self._pending_trial: torch.Tensor | None = None

    # ------------------------------------------------------------------
    def _randint(self, high: int, exclude: set[int]) -> int:
        while True:
            i = int(torch.randint(high, (1,), generator=self.gen).item())
            if i not in exclude:
                return i

    def ask(self, iteration: int) -> torch.Tensor:
        i = self.target_idx
        n = len(self.pop)
        a = self._randint(n, {i})
        b = self._randint(n, {i, a})
        c = self._randint(n, {i, a, b})
        F, CR = self.cfg.ZO_DE_F, self.cfg.ZO_DE_CR

        mutant = self.pop[a] + F * (self.pop[b] - self.pop[c])
        mask = torch.rand(self.dim, generator=self.gen,
                          dtype=self.ctx.dtype).to(self.ctx.device) < CR
        jrand = int(torch.randint(self.dim, (1,),
                                  generator=self.gen).item())
        mask[jrand] = True
        trial = torch.where(mask, mutant, self.pop[i])
        trial = self._clip01(trial)
        self._pending_trial = trial
        return trial.reshape(1, -1)

    def _post_tell(self, x: torch.Tensor, y: torch.Tensor) -> None:
        i = self.target_idx
        cache = self._archive_paths()
        trial_fit = self.scalar_fitness(x, cache)
        if self.pop_fit[i] is None:
            self.pop_fit[i] = self.scalar_fitness(self.pop[i], cache)
        if trial_fit >= self.pop_fit[i]:
            self.pop[i] = x.clone()
            self.pop_fit[i] = trial_fit
        self.target_idx = (i + 1) % len(self.pop)
        self._pending_trial = None


def make_diff_evolution(ctx, cfg, seed) -> DifferentialEvolutionOptimizer:
    return DifferentialEvolutionOptimizer(ctx=ctx, cfg=cfg, seed=seed)
