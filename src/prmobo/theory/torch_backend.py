"""ProblemContext-backed backend for the bound-validation experiments.

Adapts any canonical benchmark config (torch/botorch required) to the
numpy-facing backend protocol of :mod:`prmobo.theory.validate`:

* the ground set is the 1-D grid (``USE_GRID_FOR_1D``) or a Sobol design of
  ``CANDIDATE_SET_N`` points -- the same finite candidate sets the package
  optimises over, which is exactly the setting of the theorem;
* true perturbed outcomes come from :meth:`ProblemContext.exact_noisy_outcomes`
  with independent per-design seed streams (the product coupling of the
  path-averaged target), constraint masking included;
* fresh evaluations perturb with the problem's own perturbation law.

Everything is converted to numpy at the boundary, so BV-1/2/3 and the
figures are byte-identical in structure to the torch-free path.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

__all__ = ["PrmoboBackend", "make_prmobo_backend"]


class PrmoboBackend:
    def __init__(self, ctx, cfg, n_ground: int | None = None) -> None:
        import torch  # noqa: F401  (documents the hard requirement)
        from botorch.utils.sampling import draw_sobol_samples

        self.ctx = ctx
        self.cfg = cfg
        self.M = int(ctx.M)
        self.name = str(cfg.FUNCTION_NAME)
        self.ref_point = ctx.ref_point.detach().cpu().numpy().astype(float)

        if ctx.dim == 1 and cfg.USE_GRID_FOR_1D:
            import torch as _t
            n = int(n_ground or cfg.GRID_N)
            V = _t.linspace(0.0, 1.0, n, **ctx.tkwargs).unsqueeze(-1)
        else:
            n = int(n_ground or cfg.CANDIDATE_SET_N)
            V = draw_sobol_samples(bounds=ctx.standard_bounds, n=n, q=1,
                                   seed=12_345).squeeze(-2).to(**ctx.tkwargs)
        self._V_t = V
        self._V = V.detach().cpu().numpy().astype(float)

        # Normalised per-dimension perturbation scale for the GP round atoms;
        # heteroscedastic laws fall back to the empirical std of draws at the
        # ground-set centroid.
        pert = ctx.get_perturbations(n_w=256, seed=1)
        import torch as _t
        if callable(pert):
            centre = self._V_t.mean(dim=0, keepdim=True)
            draws = pert(centre).reshape(-1, ctx.dim)
        else:
            draws = pert
        self.std_norm = draws.std(dim=0).detach().cpu().numpy().astype(float)
        self._torch = _t

    # -- protocol -----------------------------------------------------------
    def ground_set(self) -> np.ndarray:
        return self._V

    def outcome_samples(self, K: int, seed: int) -> np.ndarray:
        N = self._V.shape[0]
        out = np.empty((N, K, self.M))
        for i in range(N):
            Y = self.ctx.exact_noisy_outcomes(
                x=self._V_t[i], n_noise=K, seed=seed + 1_013 * i)
            out[i] = Y.detach().cpu().numpy().astype(float)
        return out

    def evaluate(self, i: int, V: np.ndarray,
                 seed: int) -> Tuple[np.ndarray, np.ndarray]:
        _t = self._torch
        pert = self.ctx.get_perturbations(n_w=1, seed=seed)
        x = self._V_t[int(i)].unsqueeze(0)
        if callable(pert):
            noise = pert(x).reshape(1, -1)
        else:
            noise = pert.to(x)
        u = x + noise
        y = self.ctx.eval_problem(u)
        return (u.detach().cpu().numpy().astype(float)[0],
                y.detach().cpu().numpy().astype(float)[0])


def make_prmobo_backend(config_path: str,
                        n_ground: int | None = None) -> PrmoboBackend:
    from ..config import load_config
    from ..problems import build_context

    cfg = load_config(config_path)
    ctx = build_context(cfg)
    return PrmoboBackend(ctx, cfg, n_ground=n_ground)
