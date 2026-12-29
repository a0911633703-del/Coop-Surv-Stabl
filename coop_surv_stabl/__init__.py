# -*- coding: utf-8 -*-
"""
Coop-Surv-Stabl: Cooperative Survival Stability Selection
=========================================================
Open-source multimodal right-censored survival biomarker discovery and fusion
framework extending artificial-noise stability selection (Stabl) with:
  1. Event-stratified tied-time Efron/Breslow Cox subsampling and support-scaled refitting;
  2. Row-space Oracle-Approximating Shrinkage (OAS) second-order Model-X knockoffs (p >> n);
  3. Domain-asymmetric preservation of compact clinical and spatial habitat anchors;
  4. Leak-free inner-fold out-of-fold (OOF) non-negative cooperative multiview Cox coupling
     supporting dual-mode clinical inference (Mode 1 tri-modal & Mode 2 missing-view fallback).
"""
from __future__ import annotations

from .cox_efron import (
    ExactTiedCox,
    breslow_surv_probs,
    fit_coxnet_path,
    fit_coxnet_tuned,
    fit_ridge_cox,
    harrell_c_index,
)
from .knockoffs_oas import generate_model_x_knockoff
from .surv_stabl import SurvStablSelector, fit_surv_stabl
from .cooperative_fusion import (
    CoopSurvStabl,
    FoldPreprocessor,
    compute_heldout_linear_shap,
    fit_cooperative_cox_dense,
    fit_cooperative_weights,
    fit_dpcca_linear_backproj,
)
from .mri_habitat_pipeline import (
    compute_voxel_habitat_ith_2d,
    fast_local_5d_features_2d,
    generate_5_contour_perturbations,
    icc_3_1_fast,
    n4_bias_correct_and_zscore,
    prune_collinear,
)
from .nested_cv_benchmarks import (
    run_nested_cv_multimodal_benchmark,
    run_synthetic_benchmark_grid,
    simulate_3view_survival,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ExactTiedCox",
    "fit_ridge_cox",
    "fit_coxnet_path",
    "fit_coxnet_tuned",
    "breslow_surv_probs",
    "harrell_c_index",
    "generate_model_x_knockoff",
    "fit_surv_stabl",
    "SurvStablSelector",
    "fit_cooperative_weights",
    "fit_cooperative_cox_dense",
    "fit_dpcca_linear_backproj",
    "compute_heldout_linear_shap",
    "FoldPreprocessor",
    "CoopSurvStabl",
    "icc_3_1_fast",
    "prune_collinear",
    "generate_5_contour_perturbations",
    "fast_local_5d_features_2d",
    "compute_voxel_habitat_ith_2d",
    "n4_bias_correct_and_zscore",
    "simulate_3view_survival",
    "run_synthetic_benchmark_grid",
    "run_nested_cv_multimodal_benchmark",
]
