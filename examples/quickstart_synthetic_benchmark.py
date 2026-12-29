# -*- coding: utf-8 -*-
"""
quickstart_synthetic_benchmark.py
---------------------------------
Self-contained demonstration of Coop-Surv-Stabl on a simulated three-view
right-censored clinical + MRI + metabolomics survival cohort:
  1. Fits Coop-Surv-Stabl (domain-asymmetric clinical anchor + OAS knockoff
     Surv-Stabl on MRI & LC-MS views + inner-OOF cooperative Cox coupling);
  2. Evaluates Mode 1 (tri-modal) and Mode 2 (missing-LC-MS noninvasive fallback)
     on an independent external test cohort (N = 1,000);
  3. Verifies exact held-out linear SHAP additivity and voxel-wise spatial habitat ITH.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

# Ensure local repo root is importable even before `pip install -e .`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coop_surv_stabl import (
    CoopSurvStabl,
    compute_voxel_habitat_ith_2d,
    fit_coxnet_tuned,
    harrell_c_index,
    simulate_3view_survival,
)


def main() -> None:
    print("=" * 74)
    print("Coop-Surv-Stabl | Multimodal Right-Censored Survival Quickstart Demo")
    print("=" * 74)

    # 1. Simulate a 3-view high-dimensional p >> n right-censored survival benchmark
    #    matching Fig. 2D-G (n = 95 train vs p = 450 correlated features, 16 true signals)
    dims = (150, 150, 150)
    n_true = (6, 6, 4)
    X_tr, e_tr, t_tr, betas, s_true = simulate_3view_survival(
        n_samples=95, dims=dims, n_true=n_true, block_rho=0.45, seed=81000 + 131 + 95 * 17
    )
    X_te, e_te, t_te, _, _ = simulate_3view_survival(
        n_samples=1500, dims=dims, n_true=n_true, block_rho=0.45, betas=betas, seed=9026
    )

    train_views = {"clinical_mri_1": X_tr[0], "mri_radiomics": X_tr[1], "lcms": X_tr[2]}
    test_views_mode1 = {"clinical_mri_1": X_te[0], "mri_radiomics": X_te[1], "lcms": X_te[2]}
    test_views_mode2 = {"clinical_mri_1": X_te[0], "mri_radiomics": X_te[1]}  # LC-MS unavailable

    print(
        f"[Cohort] Train n = 95 (events = {int(e_tr.sum())}, {100.0 * e_tr.mean():.1f}%), "
        f"External Test N = 1,500 | Candidate features p = {sum(dims)} (True causal = {len(s_true)})"
    )

    # 2. Fit Coop-Surv-Stabl (Lasso sparse discovery variant, l1_ratio = 1.0)
    model = CoopSurvStabl(
        anchor_views=(),
        noninvasive_views=("clinical_mri_1", "mri_radiomics"),
        l1_ratio=1.0,
        B_outer=120,
        B_inner=60,
        rho_agree=0.25,
        random_state=2026,
    ).fit(train_views, event=e_tr, time=t_tr)

    # Compare against standard early-concatenation Elastic-Net Cox baseline
    X_cat_tr = np.hstack(X_tr)
    X_cat_te = np.hstack(X_te)
    mu_c, sd_c = X_cat_tr.mean(axis=0), np.maximum(X_cat_tr.std(axis=0), 1e-8)
    b_en = fit_coxnet_tuned((X_cat_tr - mu_c) / sd_c, e_tr, t_tr, l1_ratio=0.5, seed=2026)
    s_en = set(np.flatnonzero(np.abs(b_en) > 1e-7).tolist())
    c_en = harrell_c_index(e_te, t_te, ((X_cat_te - mu_c) / sd_c) @ b_en)

    # 3. Evaluate Mode 1, Mode 2, sparsity, FDR, and SHAP additivity
    risk_m1 = model.predict_risk(test_views_mode1, mode="auto")
    risk_m2 = model.predict_risk(test_views_mode2, mode="auto")
    c_m1 = harrell_c_index(e_te, t_te, risk_m1)
    c_m2 = harrell_c_index(e_te, t_te, risk_m2)

    b_eff = model.effective_feature_weights(mode=1, standardized=True)
    s_coop = set(np.flatnonzero(np.abs(b_eff) > 1e-7).tolist())
    fdr_coop = len(s_coop - s_true) / max(len(s_coop), 1)
    fdr_en = len(s_en - s_true) / max(len(s_en), 1)

    shap_vals = model.explain_heldout_shap(test_views_mode1, mode=1)
    train_risk_m1 = model.predict_risk(train_views, mode=1)
    max_shap_err = float(np.max(np.abs(shap_vals.sum(axis=1) - (risk_m1 - train_risk_m1.mean()))))

    print("\n[Results on External Test Set N = 1,500]")
    print(
        f"  - Coop-Surv-Stabl Mode 1 (Full 3-View) : Test C-index = {c_m1:.3f} | "
        f"Active features = {len(s_coop):2d} | Empirical FDR = {fdr_coop:.2f}"
    )
    print(f"  - Coop-Surv-Stabl Mode 2 (No LC-MS)    : Test C-index = {c_m2:.3f}")
    print(
        f"  - Standard Early-Fusion Elastic-Net    : Test C-index = {c_en:.3f} | "
        f"Active features = {len(s_en):2d} | Empirical FDR = {fdr_en:.2f}"
    )
    print(
        f"  - View θ* thresholds                   : "
        f"View1 θ* = {model.view_diagnostics_['clinical_mri_1']['theta_star']:.2f}, "
        f"MRI θ* = {model.view_diagnostics_['mri_radiomics']['theta_star']:.2f}, "
        f"LC-MS θ* = {model.view_diagnostics_['lcms']['theta_star']:.2f}"
    )
    print(f"  - Max held-out linear SHAP additivity error: {max_shap_err:.2e}")

    # 4. Demonstrate 2D Voxel-Wise Spatial Habitat ITH on compact vs fragmented lesions
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[:48, :48]
    roi = ((yy - 24) ** 2 + (xx - 24) ** 2) <= 12 ** 2
    img_compact = np.where(xx < 24, -0.8, 0.9) + rng.normal(0, 0.08, size=(48, 48))
    img_fragmented = ((yy // 2 + xx // 2) % 3 - 1.0) * 0.9 + rng.normal(0, 0.25, size=(48, 48))
    _, ith_low = compute_voxel_habitat_ith_2d(img_compact, roi)
    _, ith_high = compute_voxel_habitat_ith_2d(img_fragmented, roi)
    print(
        f"\n[Voxel Spatial Habitat ITH Demo (identical ROI volume = {int(roi.sum())} px)]"
        f"\n  - Compact two-zone lesion ITH     = {ith_low:.3f}"
        f"\n  - Fragmented mosaic lesion ITH    = {ith_high:.3f}"
    )
    print("=" * 74)


if __name__ == "__main__":
    main()
