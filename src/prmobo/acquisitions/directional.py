"""Directional robust expected improvement (``dir_rep_ei``).

Method file for the direction-averaged improvement acquisition.  Instead of
scoring the candidate's representative measure by hypervolume improvement,
each active (Sparse)RADR direction ``w_l`` scores improvement through its
Chebyshev scalarisation

    s_w(y) = min_m w_m (y_m - r_m),

and the acquisition averages the per-direction improvements over historical
representative paths and GP posterior samples:

    DirRepEI(x) = E_f E_paths [ sum_l pi_{x,l} *
                    [ s_{w_l}(z_{x,l}) - max_{y in path} s_{w_l}(y) ]_+ ].

This trades the set-utility view of hypervolume for a bundle of
direction-wise robust improvements aligned with the geometry that
(Sparse)RADR identifies.  It requires *no box decompositions at all*: the
historical structure per path is just the padded set of path points, so both
construction and scoring are elementary tensor operations.  The Chebyshev
scalarisation is the same object through which the MVaR boundary is
recovered, so improvement in direction ``w_l`` is improvement of the
``alpha``-robust threshold along that trade-off ray.

Cached-path scopes mirror ``rep_ehvi``: with ``PATH_CACHE_SCOPE="instance"``
historical path point sets are sampled and padded once per acquisition
instance; the ``"forward"`` scope re-samples them jointly per call.
"""

from __future__ import annotations

from typing import Dict, List

import torch

from botorch.acquisition.acquisition import AcquisitionFunction

from ..config import Config
from ..contours.representatives import build_representative_measure
from ..problems import ProblemContext
from ..utils.sampling import (
    make_generator,
    sample_path_indices,
    sobol_dirichlet_stick_breaking,
)
from ..utils.samplers import make_normal_sampler


def chebyshev_scalarization(points: torch.Tensor, directions: torch.Tensor,
                            ref_point: torch.Tensor) -> torch.Tensor:
    """``s_w(y) = min_m w_m (y_m - r_m)`` for batched points x directions.

    points:     ... x K x M
    directions: ... x L x M
    returns:    ... x L x K
    """
    shifted = points - ref_point.to(points)
    prod = directions.unsqueeze(-2) * shifted.unsqueeze(-3)  # ... x L x K x M
    return prod.min(dim=-1).values


def build_cached_path_points(
    reps_by_design: List[torch.Tensor],
    weights_by_design: List[torch.Tensor],
    path_samples: int,
    generator: torch.Generator,
) -> Dict[str, torch.Tensor]:
    """Sample paths and pad their point sets: ``points (R x n x M)``.

    For directional improvement no non-dominated reduction is required (the
    max of a monotone scalarisation over a set equals the max over its
    non-dominated subset), so the cache stores the raw path points.
    """
    n = len(reps_by_design)
    if n == 0:
        return {"points": None, "path_weights": None}
    idx = sample_path_indices(list(weights_by_design), path_samples,
                              generator)
    rows = []
    for p in range(path_samples):
        rows.append(torch.stack(
            [reps_by_design[i][int(idx[p, i])].detach() for i in range(n)],
            dim=0,
        ))
    points = torch.stack(rows, dim=0)  # R x n x M
    pw = torch.full((path_samples,), 1.0 / path_samples,
                    dtype=points.dtype, device=points.device)
    return {"points": points, "path_weights": pw}



def _acq_alpha(ctx, cfg) -> float:
    """Contour level for the acquisition: ACQ_ALPHA if set, else ctx.alpha."""
    value = getattr(cfg, "ACQ_ALPHA", None)
    return float(ctx.alpha if value is None else value)

class DirectionalRepEI(AcquisitionFunction):
    """Path-averaged, direction-averaged robust improvement (q = 1)."""

    measure_builder = staticmethod(build_representative_measure)

    def __init__(self, model, X_baseline: torch.Tensor, ctx: ProblemContext,
                 cfg: Config, seed: int):
        super().__init__(model=model)
        self.cfg = cfg
        self.ctx = ctx
        self.seed = int(seed)
        self.n_baseline = int(X_baseline.shape[-2])
        self.register_buffer("X_baseline", X_baseline.detach().clone())
        self.register_buffer("ref_point", ctx.ref_point.detach().clone())

        if cfg.REPRESENTATIVE_DIRECTION_MODE == "fixed":
            directions = sobol_dirichlet_stick_breaking(
                n=cfg.N_REPRESENTATIVES, m=ctx.M,
                simplex_eps=cfg.SIMPLEX_EPS, seed=seed,
                dtype=X_baseline.dtype, device=X_baseline.device,
            )
            self.register_buffer("directions", directions)
        else:
            self.directions = None

        from .feasibility import make_soft_masker, model_output_dim
        self.out_dim = model_output_dim(ctx, cfg)
        self._soften = make_soft_masker(ctx, cfg)

        self.candidate_sampler = make_normal_sampler(
            sample_shape=torch.Size([cfg.MC_SAMPLES_ACQ]), seed=seed,
            label="dir_rep_ei/candidate",
        )

        self._instance_cache = None
        if cfg.PATH_CACHE_SCOPE == "instance":
            self._build_instance_cache()

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _build_instance_cache(self) -> None:
        cfg = self.cfg
        sampler = make_normal_sampler(
            sample_shape=torch.Size([cfg.MC_SAMPLES_ACQ]),
            seed=self.seed + 101, label="dir_rep_ei/baseline",
        )
        posterior = self.model.posterior(self.X_baseline)
        samples = sampler(posterior)
        clouds = self._soften(samples.reshape(
            cfg.MC_SAMPLES_ACQ, self.n_baseline, cfg.N_W_MODEL,
            self.out_dim,
        ))
        rep_info = self.measure_builder(
            Y=clouds, cfg=cfg, alpha=_acq_alpha(self.ctx, cfg), differentiable=False,
            directions=self.directions,
        )
        reps, weights = rep_info["reps"], rep_info["weights"]
        caches = []
        for s in range(cfg.MC_SAMPLES_ACQ):
            gen = make_generator(self.seed + 1000 + s)
            caches.append(build_cached_path_points(
                [reps[s, i] for i in range(self.n_baseline)],
                [weights[s, i] for i in range(self.n_baseline)],
                path_samples=cfg.PATH_SAMPLES_ACQ, generator=gen,
            ))
        self._instance_cache = caches

    # ------------------------------------------------------------------
    def _improvement(self, cand_reps: torch.Tensor, cand_w: torch.Tensor,
                     directions: torch.Tensor,
                     cache: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Direction-averaged improvement for one posterior sample.

        cand_reps:  b x L x M, cand_w: b x L, directions: b x L x M.
        Returns b.
        """
        cfg = self.cfg
        ref = self.ref_point.to(cand_reps)
        # Candidate value along its own direction l:
        #   s_l = min_m w_{l,m} (z_{l,m} - r_m)          -> b x L
        cand_val = (directions * (cand_reps - ref)).min(dim=-1).values

        pts = cache["points"]
        if pts is None:
            # No history: improvement is the positive part of the value.
            imp = cand_val.clamp_min(0.0).unsqueeze(1)    # b x 1 x L
            pw = None
        else:
            # Historical best along each direction on each path:
            #   B_{r,l} = max_n min_m w_{l,m} (y_{r,n,m} - r_m)
            shifted = (pts.to(cand_reps) - ref)           # R x n x M
            prod = directions.unsqueeze(2).unsqueeze(2) \
                * shifted.unsqueeze(0).unsqueeze(0)       # b x L x R x n x M
            base = prod.min(dim=-1).values.max(dim=-1).values  # b x L x R
            base = base.transpose(1, 2)                   # b x R x L

            gap = cand_val.unsqueeze(1) - base            # b x R x L
            if cfg.DIR_EI_USE_SOFTPLUS:
                imp = torch.nn.functional.softplus(
                    gap, beta=cfg.DIR_EI_SOFTPLUS_BETA
                )
            else:
                imp = gap.clamp_min(0.0)
            pw = cache["path_weights"]

        if cfg.DIR_EI_WEIGHT_BY_PI:
            per_path = (imp * cand_w.unsqueeze(1)).sum(dim=-1)  # b x R
        else:
            per_path = imp.mean(dim=-1)
        if pw is None:
            return per_path.squeeze(1)
        return per_path @ pw.to(per_path)

    # ------------------------------------------------------------------
    @torch.enable_grad()
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if X.shape[-2] != 1:
            raise NotImplementedError(
                "DirectionalRepEI scores one candidate per forward; q > 1 "
                "batches are selected by sequential greedy in the loop.")
        cfg = self.cfg
        batch_shape = X.shape[:-2]
        b = int(torch.tensor(batch_shape).prod().item()) \
            if len(batch_shape) else 1

        if cfg.PATH_CACHE_SCOPE == "instance":
            posterior = self.model.posterior(X)
            samples = self.candidate_sampler(posterior)
            flat = self._soften(samples.reshape(
                cfg.MC_SAMPLES_ACQ, b, cfg.N_W_MODEL, self.out_dim))
            rep_info = self.measure_builder(
                Y=flat, cfg=cfg, alpha=_acq_alpha(self.ctx, cfg), differentiable=True,
                directions=None if self.directions is None
                else self.directions.to(flat),
            )
            reps, weights = rep_info["reps"], rep_info["weights"]
            dirs = rep_info["directions"]
            if dirs.dim() == 2:
                dirs = dirs.view(1, 1, *dirs.shape).expand(
                    cfg.MC_SAMPLES_ACQ, b, -1, -1)
            util = torch.zeros(cfg.MC_SAMPLES_ACQ, b, dtype=reps.dtype,
                               device=reps.device)
            for s in range(cfg.MC_SAMPLES_ACQ):
                util[s] = self._improvement(
                    reps[s], weights[s], dirs[s], self._instance_cache[s]
                )
            acq = util.mean(dim=0)
        else:
            acq = self._forward_joint(X, b)

        return acq.reshape(*batch_shape) if len(batch_shape) \
            else acq.reshape(())

    def _forward_joint(self, X: torch.Tensor, b: int) -> torch.Tensor:
        cfg = self.cfg
        Xb = self.X_baseline.to(X)
        while Xb.dim() < X.dim():
            Xb = Xb.unsqueeze(0)
        Xb = Xb.expand(*X.shape[:-2], Xb.shape[-2], Xb.shape[-1])
        X_full = torch.cat([Xb, X], dim=-2)
        n_total = self.n_baseline + 1

        posterior = self.model.posterior(X_full)
        samples = self.candidate_sampler(posterior)
        flat = self._soften(samples.reshape(
            cfg.MC_SAMPLES_ACQ, b, n_total, cfg.N_W_MODEL, self.out_dim))
        rep_info = self.measure_builder(
            Y=flat, cfg=cfg, alpha=_acq_alpha(self.ctx, cfg), differentiable=True,
            directions=None if self.directions is None
            else self.directions.to(flat),
        )
        reps, weights = rep_info["reps"], rep_info["weights"]
        dirs = rep_info["directions"]
        if dirs.dim() == 2:
            dirs = dirs.view(1, 1, 1, *dirs.shape).expand(
                cfg.MC_SAMPLES_ACQ, b, n_total, -1, -1)

        gen = make_generator(self.seed + 5000)
        util = torch.zeros(cfg.MC_SAMPLES_ACQ, b, dtype=reps.dtype,
                           device=reps.device)
        for s in range(cfg.MC_SAMPLES_ACQ):
            for bb in range(b):
                cache = build_cached_path_points(
                    [reps[s, bb, i].detach()
                     for i in range(self.n_baseline)],
                    [weights[s, bb, i].detach()
                     for i in range(self.n_baseline)],
                    path_samples=cfg.PATH_SAMPLES_ACQ, generator=gen,
                )
                util[s, bb] = self._improvement(
                    reps[s, bb, self.n_baseline].unsqueeze(0),
                    weights[s, bb, self.n_baseline].unsqueeze(0),
                    dirs[s, bb, self.n_baseline].unsqueeze(0),
                    cache,
                ).squeeze(0)
        return util.mean(dim=0)


def get_dir_rep_ei(model, X_baseline, ctx, cfg, seed):
    return DirectionalRepEI(
        model=model, X_baseline=X_baseline, ctx=ctx, cfg=cfg, seed=seed
    )
