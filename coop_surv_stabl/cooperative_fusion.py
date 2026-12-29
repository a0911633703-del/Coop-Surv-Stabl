# -*- coding: utf-8 -*-
"""
cooperative_fusion.py
---------------------
Domain-asymmetric multiview partitioning, leak-free inner-fold out-of-fold (OOF)
non-negative cooperative Efron Cox coupling (`fit_cooperative_weights`), exact
zero-leakage held-out linear SHAP attribution (`compute_heldout_linear_shap`),
training-fold isolated multimodal preprocessing (`FoldPreprocessor`), baseline
competitors (`fit_cooperative_cox_dense`, `fit_dpcca_linear_backproj`), and the
main `CoopSurvStabl` estimator supporting dual-mode clinical inference:
  - Mode 1: Full multimodal prediction (e.g., Clinical + Cascaded MRI + Biopsy LC-MS)
  - Mode 2: Missing-view / noninvasive prediction when specialized omics (e.g., LC-MS)
            are absent at clinical deployment.
"""
from __future__ import annotations

from typing import Sequence
import numpy as np
from scipy import linalg
from sklearn.base import BaseEstimator
from sklearn.decomposition import PCA
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .cox_efron import ExactTiedCox, breslow_surv_probs, fit_coxnet_tuned, fit_ridge_cox
from .mri_habitat_pipeline import icc_3_1_fast, prune_collinear
from .surv_stabl import fit_surv_stabl


def std_params(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    return X.mean(axis=0), np.maximum(X.std(axis=0), 1e-8)


def fit_cooperative_weights(
    E_oof: np.ndarray,
    e: np.ndarray,
    t: np.ndarray,
    lam_ridge: float = 0.12,
    rho_agree: float = 0.25,
) -> np.ndarray:
    """
    Estimate non-negative cooperative multiview fusion weights strictly from
    inner-CV out-of-fold view sub-scores `E_oof` (Eq. S6 in Supplementary Methods).
    """
    E_oof = np.asarray(E_oof, dtype=np.float64)
    stds = np.std(E_oof, axis=0)
    active = stds > 1e-7
    w = np.zeros(E_oof.shape[1], dtype=np.float64)
    if np.any(active):
        Z = (E_oof[:, active] - E_oof[:, active].mean(axis=0)) / stds[active]
        w[active] = (
            fit_ridge_cox(Z, e, t, lam=lam_ridge, ties="efron", positive=True, agree=rho_agree)
            / stds[active]
        )
    return w


def compute_heldout_linear_shap(
    X_train_std: np.ndarray,
    X_test_std: np.ndarray,
    effective_beta: np.ndarray,
) -> np.ndarray:
    """
    Exact zero-leakage linear SHAP feature attributions on held-out test samples
    relative to the outer training-fold reference expectation (Eq. S7):
        phi_{i,j} = beta_eff_j * (x_{test,i,j} - mean(x_{train,.,j}))
    Satisfies exact additivity: sum_j phi_{i,j} == eta(x_test_i) - mean(eta(x_train)).
    """
    X_tr = np.asarray(X_train_std, dtype=np.float64)
    X_te = np.asarray(X_test_std, dtype=np.float64)
    b = np.asarray(effective_beta, dtype=np.float64)
    mu_tr = X_tr.mean(axis=0)
    return (X_te - mu_tr[None, :]) * b[None, :]


class CoopSurvStabl(BaseEstimator):
    """
    Cooperative Survival Stability Selection (`Coop-Surv-Stabl`) for multimodal
    right-censored survival prediction with domain-asymmetric anchor protection
    and dual-mode missing-view deployment.

    Parameters
    ----------
    anchor_views : tuple of str
        Names of low-dimensional clinical/macroscopic anchor views exempted from
        discrete knockoff counting bounds (fitted via low-dimensional L1/L2 Cox).
    ridge_views : tuple of str
        Names of dense low-rank embedding views (e.g., PCA-compressed deep features)
        fitted via Efron ridge-Cox rather than sparse feature selection.
    noninvasive_views : tuple of str or None
        Subset of view names available in frontline noninvasive Mode 2 deployment
        (e.g., `('clinical', 'mri')` or `('anchor', 'radiomics', 'deep_mri')`).
        If None, defaults to all views except the final view.
    l1_ratio : float
        Elastic-net mixing parameter for high-dimensional omics `Surv-Stabl` views
        (`0.5` for Coop-Surv-Stabl [EN]; `1.0` for Coop-Surv-Stabl [Lasso]).
    B_outer : int
        Number of event-stratified subsamples on the full training fold (`200`).
    B_inner : int
        Number of event-stratified subsamples inside inner 3-fold OOF estimation (`120`).
    inner_folds : int
        Number of event-stratified inner folds for leak-free OOF stream weighting (`3`).
    rho_agree : float
        Multiview cooperative agreement penalty `rho_agree` (`0.25`).
    min_fdr_threshold : float
        Minimum stability threshold `theta_min` for `FDP+(theta)` (`0.35`).
    random_state : int
        Base random seed for reproducibility (`2026`).
    backend : {'auto', 'sksurv', 'numpy'}
        Coxnet path optimization backend.
    """

    def __init__(
        self,
        anchor_views: Sequence[str] = ("clinical",),
        ridge_views: Sequence[str] = (),
        noninvasive_views: Sequence[str] | None = None,
        l1_ratio: float = 0.5,
        B_outer: int = 200,
        B_inner: int = 120,
        inner_folds: int = 3,
        rho_agree: float = 0.25,
        min_fdr_threshold: float = 0.35,
        random_state: int = 2026,
        backend: str = "auto",
    ):
        self.anchor_views = tuple(anchor_views)
        self.ridge_views = tuple(ridge_views)
        self.noninvasive_views = tuple(noninvasive_views) if noninvasive_views is not None else None
        self.l1_ratio = l1_ratio
        self.B_outer = B_outer
        self.B_inner = B_inner
        self.inner_folds = inner_folds
        self.rho_agree = rho_agree
        self.min_fdr_threshold = min_fdr_threshold
        self.random_state = random_state
        self.backend = backend

    def _fit_single_view(
        self,
        vname: str,
        X_v: np.ndarray,
        e: np.ndarray,
        t: np.ndarray,
        B_draws: int,
        seed: int,
        return_diag: bool = False,
    ):
        if vname in self.ridge_views:
            b = fit_ridge_cox(X_v, e, t, lam=0.35, ties="efron")
            diag = {"method": "ridge_cox", "selected_mask": np.abs(b) > 1e-7, "theta_star": None}
            return (b, diag) if return_diag else b

        if vname in self.anchor_views or X_v.shape[1] <= 20:
            if X_v.shape[1] <= 5:
                b = fit_ridge_cox(X_v, e, t, lam=0.15, ties="efron")
            else:
                b = fit_coxnet_tuned(X_v, e, t, l1_ratio=1.0, seed=seed)
                if np.sum(np.abs(b) > 1e-7) == 0:
                    k_keep = min(3, X_v.shape[1])
                    b[:k_keep] = fit_ridge_cox(X_v[:, :k_keep], e, t, lam=0.20, ties="efron")
            diag = {"method": "anchor_cox", "selected_mask": np.abs(b) > 1e-7, "theta_star": None}
            return (b, diag) if return_diag else b

        return fit_surv_stabl(
            X_v,
            e,
            t,
            seed=seed,
            l1_ratio=self.l1_ratio,
            B=B_draws,
            min_fdr_threshold=self.min_fdr_threshold,
            backend=self.backend,
            return_diagnostics=return_diag,
        )

    def fit(
        self,
        views: dict[str, np.ndarray],
        event: np.ndarray,
        time: np.ndarray,
    ) -> "CoopSurvStabl":
        """
        Fit Coop-Surv-Stabl on a dictionary of multimodal views `{view_name: X_view}`.
        Standardization, inner-fold OOF cooperative coupling, and Breslow baseline
        hazard locking are performed strictly on the provided training data.
        """
        e = np.asarray(event, dtype=np.float64)
        t = np.asarray(time, dtype=np.float64)
        self.view_names_ = list(views.keys())
        if len(self.view_names_) == 0:
            raise ValueError("`views` dictionary must contain at least one modality.")

        n = len(e)
        self.scalers_: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        V_std: dict[str, np.ndarray] = {}
        for vn in self.view_names_:
            Xv = np.asarray(views[vn], dtype=np.float64)
            if Xv.ndim == 1:
                Xv = Xv[:, None]
            if Xv.shape[0] != n:
                raise ValueError(f"View {vn!r} has {Xv.shape[0]} rows, expected {n}")
            mu, sd = std_params(Xv)
            self.scalers_[vn] = (mu, sd)
            V_std[vn] = (Xv - mu) / sd

        self.mode2_views_ = (
            [vn for vn in self.view_names_ if vn in self.noninvasive_views]
            if self.noninvasive_views is not None
            else self.view_names_[:-1] or self.view_names_
        )

        # Stage 1: Inner stratified K-fold OOF stream sub-scores (eliminates resubstitution bias)
        n_in = min(int(self.inner_folds), max(2, int(e.sum()) // 2))
        skf = StratifiedKFold(n_splits=n_in, shuffle=True, random_state=self.random_state + 7)
        M = len(self.view_names_)
        E_oof = np.zeros((n, M), dtype=np.float64)

        for v_idx, vn in enumerate(self.view_names_):
            Xv = V_std[vn]
            for fold_k, (tr_i, va_i) in enumerate(skf.split(Xv, e.astype(int))):
                b_in = self._fit_single_view(
                    vn,
                    Xv[tr_i],
                    e[tr_i],
                    t[tr_i],
                    B_draws=self.B_inner,
                    seed=self.random_state + 100 * (v_idx + 1) + fold_k,
                    return_diag=False,
                )
                E_oof[va_i, v_idx] = Xv[va_i] @ b_in

        # Stage 2: Full training-fold Surv-Stabl / anchor fits
        self.view_coefs_std_: dict[str, np.ndarray] = {}
        self.view_diagnostics_: dict[str, dict] = {}
        for v_idx, vn in enumerate(self.view_names_):
            b_full, diag = self._fit_single_view(
                vn,
                V_std[vn],
                e,
                t,
                B_draws=self.B_outer,
                seed=self.random_state + 500 + v_idx,
                return_diag=True,
            )
            self.view_coefs_std_[vn] = b_full
            self.view_diagnostics_[vn] = diag

        # Stage 3: Non-negative cooperative multiview Cox coupling for Mode 1 & Mode 2
        self.coop_weights_mode1_ = fit_cooperative_weights(
            E_oof, e, t, rho_agree=self.rho_agree
        )
        m2_indices = [self.view_names_.index(vn) for vn in self.mode2_views_]
        w_m2_sub = fit_cooperative_weights(
            E_oof[:, m2_indices], e, t, rho_agree=self.rho_agree
        )
        self.coop_weights_mode2_ = np.zeros(M, dtype=np.float64)
        for idx_sub, idx_full in enumerate(m2_indices):
            self.coop_weights_mode2_[idx_full] = w_m2_sub[idx_sub]

        # Lock training-fold standardization, risk cutoffs, and Breslow calibration
        self._train_V_std_ = V_std
        self._train_e_ = e
        self._train_t_ = t

        raw_m1 = self._raw_linear_predictor(views, mode=1)
        raw_m2 = self._raw_linear_predictor(views, mode=2)
        self.lp_stats_ = {
            1: (float(np.mean(raw_m1)), max(float(np.std(raw_m1)), 1e-8)),
            2: (float(np.mean(raw_m2)), max(float(np.std(raw_m2)), 1e-8)),
        }
        z_m1 = (raw_m1 - self.lp_stats_[1][0]) / self.lp_stats_[1][1]
        z_m2 = (raw_m2 - self.lp_stats_[2][0]) / self.lp_stats_[2][1]
        self.median_cutoffs_ = {1: float(np.median(z_m1)), 2: float(np.median(z_m2))}
        self._train_lp_z_ = {1: z_m1, 2: z_m2}
        return self

    def _raw_linear_predictor(self, views: dict[str, np.ndarray], mode: int = 1) -> np.ndarray:
        weights = self.coop_weights_mode1_ if mode == 1 else self.coop_weights_mode2_
        active_names = self.view_names_ if mode == 1 else self.mode2_views_
        first_arr = np.asarray(views[active_names[0]], dtype=np.float64)
        eta = np.zeros(first_arr.shape[0], dtype=np.float64)
        for v_idx, vn in enumerate(self.view_names_):
            w_u = float(weights[v_idx])
            if abs(w_u) <= 1e-12 or (mode == 2 and vn not in self.mode2_views_):
                continue
            Xv = np.asarray(views[vn], dtype=np.float64)
            if Xv.ndim == 1:
                Xv = Xv[:, None]
            mu, sd = self.scalers_[vn]
            eta += w_u * (((Xv - mu) / sd) @ self.view_coefs_std_[vn])
        return eta

    def effective_feature_weights(self, mode: int = 1, standardized: bool = True) -> np.ndarray:
        """Return concatenated effective linear weights `w_u * beta_u` across views."""
        weights = self.coop_weights_mode1_ if mode == 1 else self.coop_weights_mode2_
        pieces = []
        for v_idx, vn in enumerate(self.view_names_):
            b_u = self.view_coefs_std_[vn] * float(weights[v_idx])
            if not standardized:
                b_u = b_u / self.scalers_[vn][1]
            pieces.append(b_u)
        return np.concatenate(pieces)

    def predict_risk(self, views: dict[str, np.ndarray], mode: int | str = "auto") -> np.ndarray:
        """
        Predict training-fold-standardized out-of-fold log-hazard Z-scores.
        If `mode='auto'`, uses Mode 1 when all training views are supplied and
        automatically falls back to noninvasive Mode 2 when omitted views (e.g., LC-MS)
        are missing from `views`.
        """
        if mode == "auto":
            use_mode = 1 if all(vn in views for vn in self.view_names_) else 2
        else:
            use_mode = int(mode)
        raw = self._raw_linear_predictor(views, mode=use_mode)
        mu_l, sd_l = self.lp_stats_[use_mode]
        return (raw - mu_l) / sd_l

    def predict_survival_proba(
        self,
        views: dict[str, np.ndarray],
        horizons: Sequence[float],
        mode: int | str = "auto",
    ) -> np.ndarray:
        """Predict calibrated survival probabilities `S(t | x)` at `horizons`."""
        use_mode = (
            (1 if all(vn in views for vn in self.view_names_) else 2)
            if mode == "auto"
            else int(mode)
        )
        lp_te = self.predict_risk(views, mode=use_mode)
        return breslow_surv_probs(
            self._train_lp_z_[use_mode],
            self._train_t_,
            self._train_e_,
            lp_te,
            np.asarray(horizons, dtype=np.float64),
        )

    def explain_heldout_shap(self, views_test: dict[str, np.ndarray], mode: int = 1) -> np.ndarray:
        """Compute exact held-out linear SHAP matrix `(n_test, p_total)` on standardized scale."""
        X_tr_all = np.hstack([self._train_V_std_[vn] for vn in self.view_names_])
        X_te_list = []
        for vn in self.view_names_:
            if vn in views_test:
                Xv = np.asarray(views_test[vn], dtype=np.float64)
                if Xv.ndim == 1:
                    Xv = Xv[:, None]
                mu, sd = self.scalers_[vn]
                X_te_list.append((Xv - mu) / sd)
            else:
                X_te_list.append(np.zeros(( list(views_test.values())[0].shape[0], len(self.view_coefs_std_[vn]) )))
        X_te_all = np.hstack(X_te_list)
        b_eff = self.effective_feature_weights(mode=mode, standardized=True) / self.lp_stats_[mode][1]
        return compute_heldout_linear_shap(X_tr_all, X_te_all, b_eff)


class FoldPreprocessor:
    """
    100% Training-Fold Isolated Multimodal Preprocessor:
      - Chained ridge iterative imputation of sporadic missing clinical covariates;
      - Polarity-specific probabilistic quotient normalization (PQN), log2 transform,
        +-6 MAD winsorization, and Z-score scaling for dual-polarity untargeted LC-MS;
      - Five-mask contour-perturbation ICC(3,1) >= 0.85 filtering and Spearman |rho| <= 0.90
        collinearity pruning for multi-sequence MRI radiomics;
      - Training-fold PCA compression for deep 3-sequence ResNet50 embeddings.
    """

    def __init__(
        self,
        ion_modes: Sequence[str] | None = None,
        n_deep_pcs: int = 12,
        min_perturbation_icc: float = 0.85,
        max_collinear_rho: float = 0.90,
    ):
        self.ion_modes = np.asarray(ion_modes) if ion_modes is not None else None
        self.n_deep_pcs = int(n_deep_pcs)
        self.min_perturbation_icc = float(min_perturbation_icc)
        self.max_collinear_rho = float(max_collinear_rho)

    def _clean_lcms(self, m: np.ndarray) -> np.ndarray:
        return np.where(m > 1e11, self.hi_, np.where((m > 0) & np.isfinite(m), m, self.lo_))

    def _pqn_log2(self, m: np.ndarray) -> np.ndarray:
        z = self._clean_lcms(m).copy()
        if self.ion_modes is None:
            qf = np.median(z / self.ref_, axis=1, keepdims=True)
            z /= np.maximum(qf, 1e-8)
        else:
            for mode_name in np.unique(self.ion_modes):
                j = self.ion_modes == mode_name
                if np.any(j):
                    qf = np.median(z[:, j] / self.ref_[j], axis=1, keepdims=True)
                    z[:, j] /= np.maximum(qf, 1e-8)
        return np.log2(np.maximum(z, 1e-8))

    def fit(
        self,
        C_tr: np.ndarray,
        M_tr: np.ndarray,
        R5_tr: np.ndarray,
        D_tr: np.ndarray | None = None,
    ) -> "FoldPreprocessor":
        C_tr = np.asarray(C_tr, dtype=np.float64)
        M_tr = np.asarray(M_tr, dtype=np.float64)
        R5_tr = np.asarray(R5_tr, dtype=np.float64)

        self.clin_imputer_ = IterativeImputer(
            estimator=make_pipeline(StandardScaler(), Ridge(alpha=20.0)),
            max_iter=120,
            random_state=2026,
            tol=1e-4,
        ).fit(C_tr)
        C_imp = self.clin_imputer_.transform(C_tr)
        self.c_mu_, self.c_sd_ = std_params(C_imp)

        # Dual-polarity untargeted LC-MS PQN + log2 + +-6 MAD + Z-score + |rho| <= 0.90
        x_val = np.where((M_tr > 0) & (M_tr <= 1e11), M_tr, np.nan)
        self.hi_ = np.nanmax(x_val, axis=0)
        self.lo_ = np.nanmin(x_val, axis=0) * 0.5
        self.ref_ = np.median(self._clean_lcms(M_tr), axis=0)
        u_tr = self._pqn_log2(M_tr)
        mid = np.median(u_tr, axis=0)
        band = np.maximum(6.0 * 1.4826 * np.median(np.abs(u_tr - mid), axis=0), 1e-6)
        self.m_lo_, self.m_hi_ = mid - band, mid + band
        u_clip = np.clip(u_tr, self.m_lo_, self.m_hi_)
        self.m_mu_, self.m_sd_ = std_params(u_clip)
        m_z_full = (u_clip - self.m_mu_) / self.m_sd_
        self.met_sel_ = prune_collinear(m_z_full, max_rho=self.max_collinear_rho)

        # Five-mask perturbation ICC(3,1) >= 0.85 + |rho| <= 0.90 radiomics filtering
        if R5_tr.ndim == 2:
            R5_tr = R5_tr[:, None, :]
        finite_cols = np.flatnonzero(np.isfinite(R5_tr).all(axis=(0, 1)))
        if R5_tr.shape[1] >= 2:
            icc_vals = icc_3_1_fast(R5_tr[:, :, finite_cols])
            robust_cols = finite_cols[icc_vals >= self.min_perturbation_icc]
        else:
            robust_cols = finite_cols
        self.rad_sel_ = robust_cols[
            prune_collinear(R5_tr[:, 0, robust_cols], max_rho=self.max_collinear_rho)
        ]
        self.r_med_ = np.median(R5_tr[:, 0, self.rad_sel_], axis=0)
        self.r_mu_, self.r_sd_ = std_params(R5_tr[:, 0, self.rad_sel_])

        # Optional 3-sequence deep ResNet50 PCA compression
        self.has_deep_ = D_tr is not None
        if self.has_deep_:
            D_tr = np.asarray(D_tr, dtype=np.float64)
            self.d_mu_, self.d_sd_ = std_params(D_tr)
            D_z = (D_tr - self.d_mu_) / self.d_sd_
            k_pc = min(self.n_deep_pcs, D_tr.shape[0] - 2, D_tr.shape[1])
            self.pca_deep_ = PCA(n_components=max(1, k_pc), random_state=2026).fit(D_z)
            P_tr = self.pca_deep_.transform(D_z)
            self.p_mu_, self.p_sd_ = std_params(P_tr)
        return self

    def transform(
        self,
        C: np.ndarray,
        M: np.ndarray,
        R5: np.ndarray,
        D: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        c_z = (self.clin_imputer_.transform(np.asarray(C, dtype=np.float64)) - self.c_mu_) / self.c_sd_
        u_clip = np.clip(self._pqn_log2(np.asarray(M, dtype=np.float64)), self.m_lo_, self.m_hi_)
        m_z = ((u_clip - self.m_mu_) / self.m_sd_)[:, self.met_sel_]

        R5 = np.asarray(R5, dtype=np.float64)
        r_native = R5[:, 0, self.rad_sel_] if R5.ndim == 3 else R5[:, self.rad_sel_]
        r_native = np.where(np.isfinite(r_native), r_native, self.r_med_)
        r_z = (r_native - self.r_mu_) / self.r_sd_

        out = {"clinical": c_z, "radiomics": r_z, "metabolomics": m_z}
        if self.has_deep_ and D is not None:
            d_z = (np.asarray(D, dtype=np.float64) - self.d_mu_) / self.d_sd_
            out["deep_mri"] = (self.pca_deep_.transform(d_z) - self.p_mu_) / self.p_sd_
        return out


# ==============================================================================
# Competing Multimodal Survival Baselines Used in Benchmarks (Fig. 2 & Table S1)
# ==============================================================================
def fit_cooperative_cox_dense(
    views: Sequence[np.ndarray],
    e: np.ndarray,
    t: np.ndarray,
    rho: float = 0.25,
) -> np.ndarray:
    """Agreement-penalized multiview Elastic-Net Cox baseline without Stabl knockoff thresholding."""
    views = [np.asarray(v, dtype=np.float64) for v in views]
    X = np.hstack(views)
    p = X.shape[1]
    if p == 0:
        return np.zeros(0, dtype=np.float64)
    engine = ExactTiedCox(e, t, ties="efron")
    slices = np.split(np.arange(p), np.cumsum([v.shape[1] for v in views])[:-1])
    n_ev = max(float(np.sum(e)), 1.0)
    n_s = float(len(X))

    def smooth(b: np.ndarray) -> tuple[float, np.ndarray]:
        a = np.stack([v @ b[sl] for sl, v in zip(slices, views)])
        l_val, g_vec = engine.eval(a.sum(axis=0))
        dev = a - a.mean(axis=0)
        grad = np.concatenate([v.T @ (g_vec / n_ev + rho * len(a) * d / n_s) for v, d in zip(views, dev)])
        return l_val / n_ev + 0.5 * rho * len(a) * float(np.sum(dev * dev)) / n_s, grad

    b = np.zeros(p, dtype=np.float64)
    z = b.copy()
    lam = 0.34 * float(np.abs(smooth(b)[1]).max())
    step = 0.12
    for k in range(320):
        val, g = smooth(z)
        u = b
        while step > 1e-8:
            cand = z - step * g
            cand = np.sign(cand) * np.maximum(np.abs(cand) - step * lam, 0.0) / (1.0 + step * lam)
            if smooth(cand)[0] <= val + float((cand - z) @ g) + float(np.sum((cand - z) ** 2)) / (2.0 * step) + 1e-12:
                u = cand
                break
            step *= 0.5
        if float(np.linalg.norm(u - b)) < 1e-6:
            b = u
            break
        z = u + (u - b) * (k / float(k + 3))
        b = u
    return b


def fit_dpcca_linear_backproj(
    views: Sequence[np.ndarray],
    e: np.ndarray,
    t: np.ndarray,
    seed: int = 2026,
) -> np.ndarray:
    """Three-view regularized generalized CCA + shared-private residualization (DPCCA) baseline."""
    views = [np.asarray(v, dtype=np.float64) for v in views]
    n_tr = views[0].shape[0]
    k_max = min(15, max(5, n_tr // 4))
    scalers, pcas, P_views = [], [], []
    for m, X_m in enumerate(views):
        sc = StandardScaler().fit(X_m)
        scalers.append(sc)
        Z = sc.transform(X_m)
        if X_m.shape[1] > 20:
            ku = min(k_max, Z.shape[0] - 1, Z.shape[1])
            pc = PCA(n_components=ku, random_state=seed + m).fit(Z)
            pcas.append(pc)
            P_views.append(pc.transform(Z))
        else:
            pcas.append(None)
            P_views.append(Z)

    P_all = np.hstack(P_views)
    C_tot = 0.5 * ((P_all.T @ P_all) / n_tr + ((P_all.T @ P_all) / n_tr).T)
    D_tot = C_tot.shape[0]
    C_diag = np.zeros((D_tot, D_tot), dtype=np.float64)
    pos = 0
    for Pm in P_views:
        dm = Pm.shape[1]
        Cm = (Pm.T @ Pm) / n_tr
        C_diag[pos : pos + dm, pos : pos + dm] = 0.5 * (Cm + Cm.T)
        pos += dm
    _, evecs = linalg.eigh(C_tot, C_diag + 0.1 * np.eye(D_tot))
    ds = min(4, D_tot)
    V_sh = evecs[:, -ds:][:, ::-1]
    Z_sh_raw = P_all @ V_sh
    sh_sc = StandardScaler().fit(Z_sh_raw)
    Z_sh = sh_sc.transform(Z_sh_raw)

    B_mats, priv_pcas, priv_list = [], [], []
    reg_m = Z_sh.T @ Z_sh + 1e-4 * np.eye(ds)
    for m, Pm in enumerate(P_views):
        Bm = linalg.solve(reg_m, Z_sh.T @ Pm, assume_a="pos")
        B_mats.append(Bm)
        Rm = Pm - Z_sh @ Bm
        dp_u = min(3, max(1, min(Rm.shape[0] - 1, Rm.shape[1])))
        pp = PCA(n_components=dp_u, random_state=seed + 100 + m).fit(Rm)
        priv_pcas.append(pp)
        priv_list.append(pp.transform(Rm))

    F_lat = np.hstack([Z_sh] + priv_list)
    f_mu, f_sd = std_params(F_lat)
    b_lat = fit_ridge_cox((F_lat - f_mu) / f_sd, e, t, lam=0.25) / f_sd

    sh_b = b_lat[:ds].copy()
    pos = ds
    pieces = []
    for L_p, Bm in zip(priv_pcas, B_mats):
        k = L_p.n_components_
        v = L_p.components_.T @ b_lat[pos : pos + k]
        sh_b -= Bm @ v
        pieces.append(v)
        pos += k
    coef_p = V_sh @ (sh_b / np.maximum(sh_sc.scale_, 1e-8)) + np.concatenate(pieces)
    out = []
    pos = 0
    for Pm, pc, sc in zip(P_views, pcas, scalers):
        v = coef_p[pos : pos + Pm.shape[1]]
        pos += len(v)
        out.append((pc.components_.T @ v if pc is not None else v) / np.maximum(sc.scale_, 1e-8))
    return np.concatenate(out)
