"""Convenience re-exports of the statistical helpers used in reporting."""

from ..benchmark.reporting import (  # noqa: F401
    cohens_dz,
    common_language_effect_size,
    first_hitting_iteration,
    holm_bonferroni,
    mean_sd_se_ci,
    safe_paired_ttest,
    safe_wilcoxon,
    trapezoidal_auc,
)
