# -*- coding: utf-8 -*-
"""
surv_stabl.py
-------------
Event-stratified half-sample elastic-net Cox subsampling (B = 200), Model-X knockoff
surrogate false discovery proportion upper bound FDP+(theta) minimization, and
support-size-scaled tied-time Efron ridge-Cox debiasing refit (`fit_surv_stabl`
and scikit-learn-compatible `SurvStablSelector`).
"""
from __future__ import annotations

from typing import Any
import numpy as np
from sklearn.base import BaseEstimator

from .cox_efron import ExactTiedCox, fit_coxnet_path, fit_ridge_cox
from .knockoffs_oas import generate_model_x_knockoff


def fit_surv_stabl(
    X: np.ndarray,
    e: np.ndarray,
    t: np.ndarray,
    seed: int = 2026,
    l1_ratio: float = 0.5,
    B: int = 200,
    subsample_frac: float = 0.55,
    n_alphas: int = 18,
    alpha_min_ratio: float = 0.10,
    min_fdr_threshold: float = 0.35,
    backend: str = "auto",
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """
    Fit single-view Surv-Stabl with event-stratified subsampling, row-space OAS
    Model-X knockoffs, FDP+(theta) threshold minimization, and support-size-scaled
    exact tied-time Efron ridge-Cox refitting.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Standardized training-fold feature matrix.
    e : np.ndarray of shape (n_samples,)
        Binary event indicator (1 = event, 0 = right-censored).
    t : np.ndarray of shape (n_samples,)
        Observed survival or censoring time (> 0).
    seed : int
        Random seed for reproducible knockoff synthesis and stratified subsampling.
    l1_ratio : float
        Elastic-net mixing parameter (`0.5` for Surv-Stabl [EN]; `1.0` for Surv-Stabl [Lasso]).
    B : int
        Number of event-stratified subsamples (default `200`).
    subsample_frac : float
        Subsampling fraction drawn without replacement within each event stratum (`0.55`).
    n_alphas : int
        Number of geometric regularization path points (`18`).
    alpha_min_ratio : float
        Ratio `lambda_min / lambda_max` (`0.10`).
    min_fdr_threshold : float
        Minimum stability threshold `theta_min` searched when minimizing `FDP+(theta)` (`0.35`).
    backend : {'auto', 'sksurv', 'numpy'}
        Pathwise Coxnet solver backend.
    return_diagnostics : bool
        If True, returns `(beta, diagnostics_dict)` containing `alphas`, `freq_real`,
        `freq_art`, `max_prob_real`, `max_prob_art`, `t_grid`, `fdp_plus`, `theta_star`,
        `min_fdp`, and `selected_mask`.
    """
    X = np.asarray(X, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    n, p = X.shape
    if p == 0 or e.sum() < 3:
        return (np.zeros(p, dtype=np.float64), {}) if return_diagnostics else np.zeros(p, dtype=np.float64)

    rng = np.random.default_rng(seed)
    X_ko = generate_model_x_knockoff(X, rng)
    Z = np.c_[X, X_ko]

    g0 = Z.T @ ExactTiedCox(e, t, ties="breslow").eval(np.zeros(n))[1]
    lam_max = max(float(np.max(np.abs(g0))) / float(n) / max(float(l1_ratio), 0.05), 1e-6)
    alphas = np.geomspace(lam_max * 1.10, lam_max * float(alpha_min_ratio), int(n_alphas))

    counts = np.zeros((2 * p, len(alphas)), dtype=np.float64)
    strata = [np.flatnonzero(e == val) for val in (0, 1)]

    for _ in range(int(B)):
        sub_idx = np.concatenate([
            rng.choice(
                st_arr,
                size=min(len(st_arr), max(2, int(round(len(st_arr) * float(subsample_frac))))),
                replace=False,
            )
            for st_arr in strata
            if len(st_arr) > 0
        ])
        cf, _ = fit_coxnet_path(
            Z[sub_idx],
            e[sub_idx],
            t[sub_idx],
            l1_ratio=l1_ratio,
            alphas=alphas,
            backend=backend,
        )
        counts[:, : cf.shape[1]] += (np.abs(cf) > 1e-7)

    freq_mat = counts / float(B)
    max_prob_real = freq_mat[:p].max(axis=1)
    max_prob_art = freq_mat[p:].max(axis=1)

    t_grid = np.linspace(0.05, 0.98, 94)
    nr = (max_prob_real[:, None] > t_grid[None, :]).sum(axis=0).astype(np.float64)
    na = (max_prob_art[:, None] > t_grid[None, :]).sum(axis=0).astype(np.float64)
    fdp_plus = np.where(nr > 0, (na + 1.0) / np.maximum(nr, 1.0), np.inf)

    valid_mask = t_grid >= float(min_fdr_threshold)
    fdp_valid = np.where(valid_mask, fdp_plus, np.inf)
    best_idx = int(np.argmin(fdp_valid))
    min_fdp = float(fdp_valid[best_idx])
    theta_star = float(t_grid[best_idx]) if min_fdp <= 1.25 else 1.0

    sel_mask = max_prob_real > theta_star
    if not np.any(sel_mask) and float(np.max(max_prob_real)) >= 0.50:
        theta_star = 0.50
        sel_mask = max_prob_real >= 0.50

    beta = np.zeros(p, dtype=np.float64)
    n_sel = int(sel_mask.sum())
    if n_sel > 0:
        lam_refit = max(0.45, 0.16 * float(n_sel))
        beta[sel_mask] = fit_ridge_cox(X[:, sel_mask], e, t, lam=lam_refit, ties="efron")

    if return_diagnostics:
        diag = {
            "alphas": alphas,
            "freq_real": freq_mat[:p],
            "freq_art": freq_mat[p:],
            "max_prob_real": max_prob_real,
            "max_prob_art": max_prob_art,
            "t_grid": t_grid,
            "fdp_plus": fdp_plus,
            "theta_star": theta_star,
            "min_fdp": min_fdp,
            "selected_mask": sel_mask,
        }
        return beta, diag
    return beta


class SurvStablSelector(BaseEstimator):
    """Scikit-learn-compatible single-view Surv-Stabl survival feature selector and predictor."""

    def __init__(
        self,
        l1_ratio: float = 0.5,
        B: int = 200,
        subsample_frac: float = 0.55,
        n_alphas: int = 18,
        alpha_min_ratio: float = 0.10,
        min_fdr_threshold: float = 0.35,
        random_state: int = 2026,
        backend: str = "auto",
    ):
        self.l1_ratio = l1_ratio
        self.B = B
        self.subsample_frac = subsample_frac
        self.n_alphas = n_alphas
        self.alpha_min_ratio = alpha_min_ratio
        self.min_fdr_threshold = min_fdr_threshold
        self.random_state = random_state
        self.backend = backend

    def fit(self, X: np.ndarray, event: np.ndarray, time: np.ndarray) -> "SurvStablSelector":
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        self.scale_ = np.maximum(X.std(axis=0), 1e-8)
        X_z = (X - self.mean_) / self.scale_
        self.coef_std_, self.diagnostics_ = fit_surv_stabl(
            X_z,
            event,
            time,
            seed=self.random_state,
            l1_ratio=self.l1_ratio,
            B=self.B,
            subsample_frac=self.subsample_frac,
            n_alphas=self.n_alphas,
            alpha_min_ratio=self.alpha_min_ratio,
            min_fdr_threshold=self.min_fdr_threshold,
            backend=self.backend,
            return_diagnostics=True,
        )
        self.theta_star_ = self.diagnostics_.get("theta_star", 1.0)
        self.support_mask_ = self.diagnostics_.get("selected_mask", np.zeros(X.shape[1], dtype=bool))
        self.coef_ = self.coef_std_ / self.scale_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return ((X - self.mean_) / self.scale_) @ self.coef_std_
