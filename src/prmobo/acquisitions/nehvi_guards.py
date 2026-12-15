"""Two guards for BoTorch's NEHVI with many objectives (v2.11.0).

1. The fused log-EHVI kernel. BoTorch 0.18 accelerates the inner loop of
   ``qLogExpectedHypervolumeImprovement`` (and so of ``qLogNoisyExpectedHypervolumeImprovement``)
   with a C++ kernel that handles at most eight objectives (``MAX_M = 8`` in
   ``botorch/csrc/logei_fused.cpp``). With more it raises ``subset_size or m too large`` instead
   of falling back to the pure-Python path that computes the same quantity. ``install_fused_guard``
   wraps ``_compute_log_qehvi`` so that a call with more than ``FUSED_MAX_OUTCOMES`` objectives
   runs with the kernel switched off.

2. The approximate box decomposition. With ``alpha > 0`` BoTorch's ``NondominatedPartitioning``
   splits a cell that overlaps the front only while the cell holds more than the fraction
   ``alpha`` of the total volume, and drops the overlapping cells it no longer splits. At nine and
   ten objectives a cell rarely becomes free of the front before it falls below
   ``alpha = 1e-2`` (BoTorch's default from six objectives on), so a posterior sample of a
   front of a few dozen points can be left with no cell at all. Its improvement then counts as
   zero, and when every sample is left without a cell qLogNEHVI fails (``amax(): Expected
   reduction dim -1 to have non-zero size``). ``install_partition_fallback`` replaces the class
   the NEHVI mixin uses by a subclass that, when a non-empty front leaves no cell, repeats the
   decomposition with ``alpha`` divided by ten, down to ``MIN_ALPHA``. Any decomposition with at
   least one cell is BoTorch's, unchanged.

Both act only where BoTorch would otherwise fail, so nothing changes for any run of the paper
(at most four objectives, eight outcomes for ERGO-II) or for any decomposition that has cells.
``install()`` runs both when ``prmobo.acquisitions`` is imported.
"""
from __future__ import annotations

FUSED_MAX_OUTCOMES = 8
MIN_ALPHA = 1e-6


def install_fused_guard() -> bool:
    """Wrap BoTorch's ``_compute_log_qehvi`` once; True if the wrapper is in place."""
    try:
        from botorch.acquisition.multi_objective import logei as _logei
    except Exception:  # pragma: no cover - BoTorch without the log forms
        return False
    cls = getattr(_logei, "qLogExpectedHypervolumeImprovement", None)
    if cls is None or not hasattr(cls, "_compute_log_qehvi"):  # pragma: no cover
        return False
    if getattr(cls, "_prmobo_fused_guard", False):
        return True
    original = cls._compute_log_qehvi

    def _compute_log_qehvi(self, samples, X=None):
        if getattr(_logei, "_C", None) is None or int(self.cell_lower_bounds.shape[-1]) <= FUSED_MAX_OUTCOMES:
            return original(self, samples=samples, X=X)
        saved = _logei._C
        _logei._C = None
        try:
            return original(self, samples=samples, X=X)
        finally:
            _logei._C = saved

    _compute_log_qehvi.__doc__ = original.__doc__
    cls._prmobo_unguarded = original          # kept for tests/test_many.py
    cls._compute_log_qehvi = _compute_log_qehvi
    cls._prmobo_fused_guard = True
    return True


def _adaptive_partitioning_class():
    from botorch.utils.multi_objective.box_decompositions.non_dominated import NondominatedPartitioning

    class AdaptiveNondominatedPartitioning(NondominatedPartitioning):
        """``NondominatedPartitioning`` that refines ``alpha`` tenfold while a non-empty front
        leaves no cell (module docstring, item 2). ``alpha_used`` records the level reached."""

        def _partition_space(self) -> None:
            super()._partition_space()
            while (self.hypercells.shape[-2] == 0 and self._neg_pareto_Y.shape[-2] > 0
                   and self.alpha / 10.0 >= MIN_ALPHA):
                self.alpha = self.alpha / 10.0
                super()._partition_space()
            self.alpha_used = self.alpha

    return AdaptiveNondominatedPartitioning


def install_partition_fallback() -> bool:
    """Make the NEHVI mixin build its approximate decompositions with the adaptive class."""
    try:
        from botorch.utils.multi_objective import hypervolume as _hv
    except Exception:  # pragma: no cover
        return False
    if getattr(_hv, "_prmobo_partition_fallback", False):
        return True
    if not hasattr(_hv, "NondominatedPartitioning"):  # pragma: no cover - a BoTorch that moved it
        return False
    _hv.NondominatedPartitioning = _adaptive_partitioning_class()
    _hv._prmobo_partition_fallback = True
    return True


def install() -> bool:
    return install_fused_guard() and install_partition_fallback()


install()
