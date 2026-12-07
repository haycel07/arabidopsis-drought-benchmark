"""drought_audit: Reusable two-tier polarity auditing, Modified-KH + 95% PI diagnostics,
single-sample relative-order decoding (CDRI, cCDRI, k-TSP, portable REO-5 & contrastive
Soil-REO-5 rulers, TAIR10 in silico primers), overlap-merged promoter cis-architecture,
direction-locked within-module TF wiring, severity-normalized cross-design ratios, and
cross-study calibration tools (v2.5.0).
"""

from .core import (
    CANONICAL_DROUGHT_MARKERS,
    PORTABLE_REO5_PAIRS,
    REO_INSILICO_PRIMERS,
    SOIL_REO5_PAIRS,
    bh_adjust,
    cmpas_polarity_audit,
    continuous_cdri,
    contrastive_cdri,
    contrastive_reo_select,
    evaluate_cross_design_severity_ratio,
    get_reo_insilico_primers,
    inductive_log2cpm,
    label_free_median_calibrate,
    modified_kh_and_pi95,
    non_canonical_polarity_audit,
    predict_ktsp,
    scan_nonoverlapping_promoter_motifs,
    score_portable_reo5,
    score_soil_reo5,
    select_study_balanced_ktsp,
    within_module_tf_wiring_test,
)

__version__ = "2.5.0"
__all__ = [
    "CANONICAL_DROUGHT_MARKERS",
    "PORTABLE_REO5_PAIRS",
    "REO_INSILICO_PRIMERS",
    "SOIL_REO5_PAIRS",
    "bh_adjust",
    "cmpas_polarity_audit",
    "continuous_cdri",
    "contrastive_cdri",
    "contrastive_reo_select",
    "evaluate_cross_design_severity_ratio",
    "get_reo_insilico_primers",
    "inductive_log2cpm",
    "label_free_median_calibrate",
    "modified_kh_and_pi95",
    "non_canonical_polarity_audit",
    "predict_ktsp",
    "scan_nonoverlapping_promoter_motifs",
    "score_portable_reo5",
    "score_soil_reo5",
    "select_study_balanced_ktsp",
    "within_module_tf_wiring_test",
]
