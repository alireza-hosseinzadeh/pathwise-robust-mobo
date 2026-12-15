"""A Sobol posterior sampler that survives the Sobol dimension cap.

``SobolQMCNormalSampler`` draws base samples from a scrambled Sobol engine
whose dimension is ``q * o``: the number of jointly sampled posterior points
times the number of model outputs.  ``torch.quasirandom.SobolEngine`` caps
that dimension at 21201 and BoTorch raises ``UnsupportedError`` above it.

The cap is reached in this pipeline whenever a *baseline* posterior is
sampled.  The surrogate carries an ``InputPerturbation`` transform, so
``n_baseline`` designs expand to ``n_baseline * N_W_MODEL`` posterior points;
with ``M + C`` outputs under the feasibility-weighted protocol the product
crosses 21201 partway through a long run with a large batch size.  In the
v2.2.1 campaign every seed of ``canonical_welded_beam_soft_q4`` died at
iteration 26 with ``q * o = 21312``.

Design
------
This is a *subclass* of ``SobolQMCNormalSampler`` that overrides exactly one
method, ``_construct_base_samples``.  Below the cap it defers to the parent
and is bit-for-bit a Sobol sampler.  Above the cap it draws seeded IID normal
base samples of the same shape instead -- what ``IIDNormalSampler`` does --
and records the choice in ``kind``.

Subclassing, rather than wrapping, matters.  BoTorch's cached-Cholesky
acquisitions (``qNEHVI`` and relatives, used by the nominal baselines here)
``deepcopy`` the sampler, call ``_update_base_samples`` on it, read
``base_samples`` and ``sample_shape`` directly, and check
``isinstance(base_sampler, self.__class__)``.  A wrapper object satisfies
none of that; a subclass satisfies all of it without further code.

The Sobol-or-IID decision is a pure function of the collapsed base-sample
shape, which is itself a deterministic function of the iteration, the batch
size and the configuration.  A rerun of the same seed therefore makes the
same decision at the same point and reproduces the same draws.  Only the
low-discrepancy structure of the base samples is lost above the cap; their
distribution, and the seeding, are unchanged.
"""

from __future__ import annotations

from typing import Optional

import torch

from botorch.exceptions.errors import UnsupportedError
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.sampling import manual_seed

# torch.quasirandom.SobolEngine.MAXDIM; hard-coded so the guard keeps working
# if the attribute moves between torch versions.
SOBOL_MAX_DIM = 21201

_WARNED: set = set()


def _warn_once(key: str, message: str) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        print(message, flush=True)


class DimensionSafeNormalSampler(SobolQMCNormalSampler):
    """``SobolQMCNormalSampler`` that degrades to seeded IID above the cap."""

    def __init__(self, sample_shape: torch.Size, seed: Optional[int] = None,
                 label: str = "sampler", **kwargs):
        super().__init__(sample_shape=torch.Size(sample_shape), seed=seed,
                         **kwargs)
        self.label = str(label)
        self.kind: Optional[str] = None   # "sobol" | "iid" once constructed

    # ------------------------------------------------------------------
    def _construct_iid(self, target_shape: torch.Size, posterior) -> None:
        with manual_seed(seed=self.seed):
            base_samples = torch.randn(
                target_shape, device=posterior.device, dtype=posterior.dtype,
            )
        self.register_buffer("base_samples", base_samples)
        self.to(device=posterior.device, dtype=posterior.dtype)
        self.kind = "iid"

    def _construct_base_samples(self, posterior) -> None:
        target_shape = self._get_collapsed_shape(posterior=posterior)
        need_new = (self.base_samples is None
                    or self.base_samples.shape != target_shape)
        if need_new:
            output_dim = int(target_shape[len(self.sample_shape):].numel())
            if output_dim > SOBOL_MAX_DIM:
                _warn_once(
                    f"{self.label}:{output_dim}",
                    f"[sampler] {self.label}: q*o = {output_dim} exceeds the "
                    f"Sobol dimension cap ({SOBOL_MAX_DIM}); drawing seeded "
                    "IID normal base samples instead. Draws stay "
                    "reproducible; only the low-discrepancy structure is "
                    "lost.",
                )
                self._construct_iid(target_shape, posterior)
                return
        try:
            super()._construct_base_samples(posterior=posterior)
            if need_new:
                self.kind = "sobol"
        except UnsupportedError as err:
            # Defensive: the shape probe above should make this unreachable,
            # but if BoTorch's accounting ever differs from ours we still
            # want a working sampler rather than a dead task.
            _warn_once(
                f"{self.label}:exc",
                f"[sampler] {self.label}: Sobol sampler rejected the "
                f"posterior ({err}); drawing seeded IID normal base samples.",
            )
            self._construct_iid(target_shape, posterior)


def make_normal_sampler(sample_shape: torch.Size, seed: int,
                        label: str = "sampler") -> DimensionSafeNormalSampler:
    """Construct a :class:`DimensionSafeNormalSampler`."""
    return DimensionSafeNormalSampler(sample_shape=torch.Size(sample_shape),
                                      seed=seed, label=label)
