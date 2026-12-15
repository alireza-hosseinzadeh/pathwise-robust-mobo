"""The survival-contour representative EHVI acquisition (Rep-EHVI).

For a candidate ``x`` the acquisition is the posterior expectation of the
representative path-wise improvement

    RepEHVI(x) = E_f~post E_paths[ sum_l pi_{x,l} HVI(z_{x,l} | F_path) ],

where the candidate representative sum is Rao--Blackwellised exactly and only
the historical paths are Monte Carlo sampled.

Two path-cache scopes are supported:

``instance`` (default)
    qNEHVI-style caching.  At construction, the GP posterior is sampled once
    at the baseline designs; the historical representative measures, the
    sampled path index sets, and the padded box decompositions are built once
    and cached.  Each ``forward`` then samples only the candidate's marginal
    posterior (fixed quasi-MC base samples), constructs the differentiable
    candidate representative measure, and scores it against the cached cells
    in one batched tensor operation.  The acquisition is a deterministic,
    smooth function of ``x``; per-forward cost contains no box decomposition.

``forward``
    The legacy behaviour: the joint posterior over baseline + candidate is
    re-sampled inside every forward call and path decompositions are rebuilt
    per posterior sample and batch element.  This preserves the exact joint
    coupling between candidate and baseline draws at high cost; it is kept as
    an ablation.  Path indices are drawn from a generator that is re-seeded
    at the top of every forward call, so this mode is also deterministic.
"""

from __future__ import annotations

from typing import Dict, List

import torch

from botorch.acquisition.acquisition import AcquisitionFunction

from ..config import Config
from ..contours.representatives import build_representative_measure
from ..hv.hypervolume import batched_hvi_against_cells
from ..hv.paths import build_cached_path_decompositions
from ..problems import ProblemContext
from ..utils.sampling import make_generator, sobol_dirichlet_stick_breaking
from ..utils.samplers import make_normal_sampler



def _acq_alpha(ctx, cfg) -> float:
    """Contour level for the acquisition: ACQ_ALPHA if set, else ctx.alpha."""
    value = getattr(cfg, "ACQ_ALPHA", None)
    return float(ctx.alpha if value is None else value)

class RepEHVIAcquisition(AcquisitionFunction):
    """Representative EHVI with survival-contour measures (q = 1).

    ``measure_builder`` is the representative-measure constructor; the
    default is the penalised contour program with IFT gradients.  Variants
    (e.g. the support-intersection acquisition) inject a different builder
    and inherit the caching, path-averaging, and scoring machinery unchanged.
    """

    measure_builder = staticmethod(build_representative_measure)

    def __init__(
        self,
        model,
        X_baseline: torch.Tensor,
        ctx: ProblemContext,
        cfg: Config,
        seed: int,
    ):
        super().__init__(model=model)
        self.cfg = cfg
        self.ctx = ctx
        self.seed = int(seed)
        self.n_baseline = int(X_baseline.shape[-2])
        self.register_buffer("X_baseline", X_baseline.detach().clone())
        self.register_buffer("ref_point", ctx.ref_point.detach().clone())

        if cfg.REPRESENTATIVE_DIRECTION_MODE == "fixed":
            directions = sobol_dirichlet_stick_breaking(
                n=cfg.N_REPRESENTATIVES,
                m=ctx.M,
                simplex_eps=cfg.SIMPLEX_EPS,
                seed=seed,
                dtype=X_baseline.dtype,
                device=X_baseline.device,
            )
            self.register_buffer("directions", directions)
        else:
            self.directions = None

        self.candidate_sampler = make_normal_sampler(
            sample_shape=torch.Size([cfg.MC_SAMPLES_ACQ]), seed=seed,
            label="rep_ehvi/candidate",
        )

        # Constrained (feasibility-weighted) support: the surrogate then has
        # M + C outputs; every posterior realisation is soft-masked toward
        # the reference point by its smooth feasibility before any
        # representative construction, preserving differentiability.
        from .feasibility import make_soft_masker, model_output_dim
        self.out_dim = model_output_dim(ctx, cfg)
        self._soften = make_soft_masker(ctx, cfg)

        self._instance_cache: List[Dict[str, torch.Tensor]] | None = None
        if cfg.PATH_CACHE_SCOPE == "instance":
            self._build_instance_cache()
        elif cfg.PATH_CACHE_SCOPE != "forward":
            raise ValueError(
                "PATH_CACHE_SCOPE must be 'instance' or 'forward', got "
                f"{cfg.PATH_CACHE_SCOPE!r}."
            )

    # ------------------------------------------------------------------
    def _reshape_to_clouds(self, samples: torch.Tensor, n_designs: int
                           ) -> torch.Tensor:
        """(..., n_designs * n_w, M) -> (..., n_designs, n_w, M)."""
        return samples.reshape(
            *samples.shape[:-2], n_designs, self.cfg.N_W_MODEL,
            samples.shape[-1],
        )

    @torch.no_grad()
    def _build_instance_cache(self) -> None:
        cfg = self.cfg
        baseline_sampler = make_normal_sampler(
            sample_shape=torch.Size([cfg.MC_SAMPLES_ACQ]),
            seed=self.seed + 101, label="rep_ehvi/baseline",
        )
        posterior = self.model.posterior(self.X_baseline)
        samples = baseline_sampler(posterior)  # S x (n_base * n_w) x out_dim
        clouds = self._soften(
            self._reshape_to_clouds(samples, self.n_baseline))

        rep_info = self.measure_builder(
            Y=clouds, cfg=cfg, alpha=_acq_alpha(self.ctx, cfg),
            differentiable=False,
            directions=self.directions,
        )
        reps = rep_info["reps"]        # S x n_base x L x M
        weights = rep_info["weights"]  # S x n_base x L

        caches: List[Dict[str, torch.Tensor]] = []
        for s in range(reps.shape[0]):
            gen = make_generator(self.seed + 1000 + s)
            cache = build_cached_path_decompositions(
                reps_by_design=[reps[s, i] for i in range(self.n_baseline)],
                weights_by_design=[weights[s, i]
                                   for i in range(self.n_baseline)],
                ref_point=self.ref_point,
                path_samples=cfg.PATH_SAMPLES_ACQ,
                cfg=cfg,
                generator=gen,
            )
            caches.append(cache)
        self._instance_cache = caches

    # ------------------------------------------------------------------
    def _expand_baseline(self, X: torch.Tensor) -> torch.Tensor:
        Xb = self.X_baseline.to(X)
        while Xb.dim() < X.dim():
            Xb = Xb.unsqueeze(0)
        return Xb.expand(*X.shape[:-2], Xb.shape[-2], Xb.shape[-1])

    # ------------------------------------------------------------------
    @torch.enable_grad()
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if X.shape[-2] != 1:
            raise NotImplementedError(
                "RepEHVIAcquisition scores one candidate per forward; q > 1 "
                "batches are selected by exact sequential greedy in "
                "benchmark/loop.py (pending points appended to X_baseline).")
        cfg = self.cfg
        batch_shape = X.shape[:-2]
        batch_size = int(torch.tensor(batch_shape).prod().item()) \
            if len(batch_shape) > 0 else 1

        if cfg.PATH_CACHE_SCOPE == "instance":
            acq_flat = self._forward_instance(X, batch_size)
        else:
            acq_flat = self._forward_joint(X, batch_size)

        return acq_flat.reshape(*batch_shape) if len(batch_shape) > 0 \
            else acq_flat.reshape(())

    # ------------------------------------------------------------------
    def _candidate_measure(self, samples_flat: torch.Tensor
                           ) -> Dict[str, torch.Tensor]:
        return self.measure_builder(
            Y=samples_flat,
            cfg=self.cfg,
            alpha=_acq_alpha(self.ctx, self.cfg),
            differentiable=True,
            directions=None if self.directions is None
            else self.directions.to(samples_flat),
        )

    def _forward_instance(self, X: torch.Tensor, batch_size: int
                          ) -> torch.Tensor:
        cfg = self.cfg
        posterior = self.model.posterior(X)
        samples = self.candidate_sampler(posterior)
        # S x batch x n_w x out_dim (q = 1 collapses into the perturbation
        # block); soft feasibility masking reduces out_dim -> M.
        samples_flat = self._soften(samples.reshape(
            cfg.MC_SAMPLES_ACQ, batch_size, cfg.N_W_MODEL, self.out_dim
        ))

        rep_info = self._candidate_measure(samples_flat)
        reps = rep_info["reps"]        # S x b x L x M
        weights = rep_info["weights"]  # S x b x L
        soft_n = rep_info.get("soft_effective_n_reps", None)

        utilities = torch.zeros(
            cfg.MC_SAMPLES_ACQ, batch_size, dtype=reps.dtype,
            device=reps.device,
        )
        for s in range(cfg.MC_SAMPLES_ACQ):
            cache = self._instance_cache[s]
            hvi = batched_hvi_against_cells(
                candidate_points=reps[s],           # b x L x M
                lower_cells=cache["lower"],
                upper_cells=cache["upper"],
                cell_mask=cache["mask"],
                max_elements=getattr(self.cfg, "HVI_MAX_ELEMENTS", None),
            )                                        # b x R x L
            per_path = (hvi * weights[s].unsqueeze(-2)).sum(dim=-1)  # b x R
            utilities[s] = per_path @ cache["path_weights"].to(per_path)

        if (cfg.SPARSE_RADR_ENABLED and cfg.SPARSE_COMPLEXITY_PENALTY > 0.0
                and soft_n is not None):
            utilities = utilities - cfg.SPARSE_COMPLEXITY_PENALTY * soft_n

        return utilities.mean(dim=0)

    def _forward_joint(self, X: torch.Tensor, batch_size: int
                       ) -> torch.Tensor:
        cfg = self.cfg
        Xb = self._expand_baseline(X)
        X_full = torch.cat([Xb, X], dim=-2)
        n_total = self.n_baseline + 1

        posterior = self.model.posterior(X_full)
        samples = self.candidate_sampler(posterior)
        clouds = self._soften(self._reshape_to_clouds(samples, n_total))
        samples_flat = clouds.reshape(
            cfg.MC_SAMPLES_ACQ, batch_size, n_total, cfg.N_W_MODEL, self.ctx.M
        )

        rep_info = self._candidate_measure(samples_flat)
        reps = rep_info["reps"]        # S x b x n_total x L x M
        weights = rep_info["weights"]
        soft_n = rep_info.get("soft_effective_n_reps", None)

        gen = make_generator(self.seed + 5000)  # re-seeded every forward
        utilities = torch.zeros(
            cfg.MC_SAMPLES_ACQ, batch_size, dtype=reps.dtype,
            device=reps.device,
        )
        for s in range(cfg.MC_SAMPLES_ACQ):
            for b in range(batch_size):
                hist_reps = [reps[s, b, i].detach()
                             for i in range(self.n_baseline)]
                hist_w = [weights[s, b, i].detach()
                          for i in range(self.n_baseline)]
                cache = build_cached_path_decompositions(
                    reps_by_design=hist_reps,
                    weights_by_design=hist_w,
                    ref_point=self.ref_point,
                    path_samples=cfg.PATH_SAMPLES_ACQ,
                    cfg=cfg,
                    generator=gen,
                )
                hvi = batched_hvi_against_cells(
                    candidate_points=reps[s, b, self.n_baseline],  # L x M
                    lower_cells=cache["lower"],
                    upper_cells=cache["upper"],
                    cell_mask=cache["mask"],
                    max_elements=getattr(self.cfg, "HVI_MAX_ELEMENTS", None),
                )                                                   # R x L
                per_path = (
                    hvi * weights[s, b, self.n_baseline].unsqueeze(0)
                ).sum(dim=-1)
                utilities[s, b] = per_path @ cache["path_weights"].to(per_path)

        if (cfg.SPARSE_RADR_ENABLED and cfg.SPARSE_COMPLEXITY_PENALTY > 0.0
                and soft_n is not None):
            utilities = utilities - cfg.SPARSE_COMPLEXITY_PENALTY \
                * soft_n[..., self.n_baseline]

        return utilities.mean(dim=0)
