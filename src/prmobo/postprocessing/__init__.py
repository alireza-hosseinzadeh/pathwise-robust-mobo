"""Final recommendation and reporting utilities for path-wise robust MOBO."""

from prmobo.postprocessing.survival import (
    SurvivalContourResult,
    simplex_directions,
    survival_contour_from_samples,
    survival_contours_for_designs,
    robust_front_membership,
    contour_hypervolume_by_design,
    nondominated_share_by_design,
)
from prmobo.postprocessing.reporting import (
    FinalRecommendationReport,
    make_final_recommendation_report,
    write_final_recommendation_report,
)

__all__ = [
    "SurvivalContourResult",
    "simplex_directions",
    "survival_contour_from_samples",
    "survival_contours_for_designs",
    "robust_front_membership",
    "contour_hypervolume_by_design",
    "nondominated_share_by_design",
    "FinalRecommendationReport",
    "make_final_recommendation_report",
    "write_final_recommendation_report",
]
