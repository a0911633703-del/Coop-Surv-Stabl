# Coop-Surv-Stabl: Cooperative Survival Stability Selection

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](pyproject.toml)

**Coop-Surv-Stabl** (*Cooperative Survival Stability Selection*) is an open-source framework for **knockoff-guided multimodal right-censored survival biomarker discovery and dual-mode clinical inference**.

It is the official reference implementation accompanying our study:
> *Cooperative survival stability selection integrates magnetic resonance imaging spatial habitat heterogeneity and biopsy tissue metabolomics to stratify progression risk in nasopharyngeal extranodal natural killer/T-cell lymphoma.*

---

## Methodological Advances over Original `Stabl`

While artificial-noise stability selection ([Hédou et al., *Nat. Biotechnol.* 2024](https://doi.org/10.1038/s41587-023-02033-x)) uses surrogate false discovery proportion (`FDP+`) thresholding for uncensored classification and continuous regression, clinical-omics survival cohorts face right-censored rare events, rank-deficient $p \gg n$ feature blocks, severe dimensionality asymmetry between clinical indices and omics matrices, and missing modalities in frontline hospitals. **Coop-Surv-Stabl** addresses these four requirements:

1. **Event-Stratified Tied-Time Cox Subsampling & Support-Scaled Refitting (`surv_stabl.py`, `cox_efron.py`)**
   Replaces uncensored generalized linear losses with an exact unique-time aggregated Efron/Breslow Cox partial negative log-likelihood (`ExactTiedCox`, evaluated in $\mathcal{O}(n)$ operations after time sorting), paired with $B = 200$ event-stratified subsamples ($55\%$ of event cases and $55\%$ of censored cases drawn without replacement) and support-size-adaptive Efron ridge-Cox debiasing ($\lambda_{\text{refit}} = \max(0.45,\; 0.16\,|\hat{S}|)$).
2. **Row-Space Oracle-Approximating Shrinkage (OAS) Model-X Knockoffs for $p \gg n$ (`knockoffs_oas.py`)**
   Synthesizes equicorrelated second-order Gaussian Model-X knockoffs directly in the $n$-dimensional sample row space via $\frac{1}{n}\mathbf{X}\mathbf{X}^\top$ spectral decomposition and closed-form OAS eigenvalue shrinkage in $\mathcal{O}(n^2 p)$ time—preserving intra-modality texture and metabolite correlation blocks without $p \times p$ Cholesky rank-deficiency failures.
3. **Domain-Asymmetric Anchor Protection (`cooperative_fusion.py`)**
   Exempts compact, domain-validated clinical and macroscopic imaging anchors (e.g., PINK-E, tumor volume, and voxel-wise spatial habitat intratumoral heterogeneity [ITH]) from discrete knockoff counting-bound underpowering and thousand-dimensional omics dilution, while applying noise-injected `Surv-Stabl` independently to high-dimensional radiomics and metabolomics views.
4. **Inner-Fold OOF Cooperative Cox Coupling & Dual-Mode Inference (`cooperative_fusion.py`)**
   Estimates stream sub-scores strictly out-of-fold via inner 3-fold stratified cross-validation and solves a non-negative agreement-penalized multiview Efron Cox objective ($\rho_{\text{agree}} = 0.25$). Because the composite risk predictor decomposes additively across views, it supports:
   - **Mode 1 (Full Multimodal)**: Integrates clinical, cascaded multi-scale MRI, and biopsy tissue LC-MS metabolomics;
   - **Mode 2 (Biopsy-Free Fallback)**: Evaluates clinical and cascaded MRI streams using dedicated non-negative cooperative weights when specialized biopsy mass spectrometry is unavailable, while preserving exact held-out linear SHAP attributions.

---

## Repository Structure

```text
Coop-Surv-Stabl/
├── coop_surv_stabl/
│   ├── __init__.py               # Public package API
│   ├── cox_efron.py              # Vectorized tied-time Efron/Breslow Cox, FISTA path & C-index
│   ├── knockoffs_oas.py          # Row-space O(n^2 p) OAS second-order Model-X knockoffs
│   ├── surv_stabl.py             # Event-stratified Surv-Stabl FDP+(theta) selector & Efron refit
│   ├── cooperative_fusion.py     # Inner-OOF cooperative Cox coupler, FoldPreprocessor & CoopSurvStabl
│   ├── mri_habitat_pipeline.py   # N4 bias-field correction, 5-mask ICC(3,1) & voxel spatial habitat ITH
│   └── nested_cv_benchmarks.py   # 3-view synthetic survival simulator & 20x5 nested CV benchmarks
├── examples/
│   ├── quickstart_synthetic_benchmark.py   # End-to-end runnable demo (<15s, no external data needed)
│   └── custom_cohort_template.py           # Template for custom clinical + MRI + omics cohorts
├── tests/
│   └── test_coop_surv_stabl.py   # Automated unit & mathematical invariant tests
├── CITATION.cff
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

---

## Installation

**Zero-compilation core install** (works across Windows, Linux, and macOS on Python 3.9+ using pure NumPy/SciPy/scikit-learn):

```bash
git clone https://github.com/a0911633703-del/Coop-Surv-Stabl.git
cd Coop-Surv-Stabl
pip install -e .
```

Optional accelerators for Cython `scikit-survival` Coxnet and NIfTI medical image preprocessing (`SimpleITK` + `pyradiomics`):

```bash
pip install -e ".[sksurv,imaging,dev]"
```

---

## 30-Second Quickstart

Run the self-contained multimodal right-censored survival demo and unit test suite immediately after cloning:

```bash
# 1. Run all mathematical & leak-isolation unit tests
python -m unittest discover -s tests -v

# 2. Run the end-to-end 3-view synthetic survival demo (Mode 1, Mode 2 & SHAP)
python examples/quickstart_synthetic_benchmark.py
```

### Minimal Python API Usage

```python
from coop_surv_stabl import CoopSurvStabl, harrell_c_index, simulate_3view_survival

# Simulate a 3-view right-censored cohort: clinical anchor (12d) + MRI (150d) + LC-MS (150d)
X_tr, e_tr, t_tr, betas, _ = simulate_3view_survival(n_samples=140, dims=(12, 150, 150), n_true=(3, 6, 5), seed=42)
X_te, e_te, t_te, _, _ = simulate_3view_survival(n_samples=500, dims=(12, 150, 150), n_true=(3, 6, 5), betas=betas, seed=99)

train_views = {"clinical": X_tr[0], "mri": X_tr[1], "lcms": X_tr[2]}
test_views_full = {"clinical": X_te[0], "mri": X_te[1], "lcms": X_te[2]}
test_views_noninvasive = {"clinical": X_te[0], "mri": X_te[1]}  # Biopsy LC-MS omitted

model = CoopSurvStabl(
    anchor_views=("clinical",),
    noninvasive_views=("clinical", "mri"),
    l1_ratio=0.5,
    B_outer=200,
    B_inner=120,
    rho_agree=0.25,
    random_state=2026,
).fit(train_views, event=e_tr, time=t_tr)

# Mode 1 (Full tri-modal) & automatic Mode 2 fallback when LC-MS is absent
risk_mode1 = model.predict_risk(test_views_full, mode="auto")
risk_mode2 = model.predict_risk(test_views_noninvasive, mode="auto")
surv_24m_36m = model.predict_survival_proba(test_views_full, horizons=[24.0, 36.0])
shap_matrix = model.explain_heldout_shap(test_views_full, mode=1)

print("Mode 1 Test C-index:", round(harrell_c_index(e_te, t_te, risk_mode1), 3))
print("Mode 2 Test C-index:", round(harrell_c_index(e_te, t_te, risk_mode2), 3))
```

---

## License

Released under the [MIT License](LICENSE).
