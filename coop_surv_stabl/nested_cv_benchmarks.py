# -*- coding: utf-8 -*-
"""
nested_cv_benchmarks.py
-----------------------
Three-view synthetic right-censored survival simulator (`simulate_3view_survival`)
and stratified nested cross-validation benchmark runners comparing `Coop-Surv-Stabl`
(Lasso & Elastic-Net) against `Surv-Stabl` (uncoupled), `Cooperative-Cox`, `Late-EN`,
`DPCCA`, `Cox-Lasso`, and `Early-EN`.
"""
from __future__ import annotations

from typing import Sequence
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from .cooperative_fusion import (
    CoopSurvStabl,
    fit_cooperative_cox_dense,
    fit_cooperative_weights,
    fit_dpcca_linear_backproj,
    std_params,
)
from .cox_efron import fit_coxnet_tuned, harrell_c_index
from .surv_stabl import fit_surv_stabl


def _make_block_chol(p: int, rho: float = 0.40, block_size: int = 10) -> np.ndarray:
    cov = np.eye(p, dtype=np.float64)
    for start in range(0, p, block_size):
        end = min(p, start + block_size)
        sub = np.full((end - start, end - start), rho, dtype=np.float64)
        np.fill_diagonal(sub, 1.0)
        cov[start:end, start:end] = sub
    return np.linalg.cholesky(cov)


def simulate_3view_survival(
    n_samples: int,
    dims: Sequence[int] = (150, 150, 150),
    n_true: Sequence[int] = (6, 6, 4),
    block_rho: float = 0.40,
    seed: int = 2026,
    betas: list[np.ndarray] | None = None,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, list[np.ndarray], set[int]]:
    """
    Simulate a three-view block-correlated Weibull right-censored survival cohort
    (~45% censoring rate) with known ground-truth sparse causal support `S_true`.
    """
    rng = np.random.default_rng(seed)
    max_dim = max(dims)
    L_chol = _make_block_chol(max_dim, rho=block_rho, block_size=10)

    if betas is None:
        betas = []
        for dm, nt in zip(dims, n_true):
            b = np.zeros(dm, dtype=np.float64)
            stride = max(1, min(10, dm // max(nt, 1)))
            causal_idx = np.arange(nt) * stride
            signs = rng.choice([-1.0, 1.0], size=nt)
            b[causal_idx] = signs * rng.uniform(0.60, 0.95, size=nt)
            betas.append(b)
    else:
        betas = [np.asarray(b, dtype=np.float64) for b in betas]

    z_shared = rng.normal(0.0, 1.0, size=(n_samples, 2))
    X_views: list[np.ndarray] = []
    eta = np.zeros(n_samples, dtype=np.float64)
    true_global: list[int] = []
    offset = 0

    for dm, b in zip(dims, betas):
        X_v = rng.normal(0.0, 1.0, size=(n_samples, dm)) @ L_chol[:dm, :dm].T
        X_v[:, : min(2, dm)] += 0.55 * z_shared[:, : min(2, dm)]
        X_views.append(X_v)
        eta += X_v @ b
        nz = np.flatnonzero(np.abs(b) > 1e-9)
        true_global.extend((offset + nz).tolist())
        offset += dm

    eta_s = np.clip(eta * 0.65, -8.0, 8.0)
    u = np.clip(rng.uniform(0.0, 1.0, size=n_samples), 1e-8, 1.0 - 1e-8)
    t_true = np.power(-np.log(u) / (0.04 * np.exp(eta_s)), 1.0 / 1.5)
    c_scale = max(float(np.median(t_true)) * 2.4, 0.1)
    t_cens = rng.exponential(scale=c_scale, size=n_samples)
    t_obs = np.minimum(t_true, t_cens)
    e_obs = (t_true <= t_cens).astype(int)
    if e_obs.sum() < 10:
        idx_top = np.argsort(t_true)[: min(10, n_samples)]
        e_obs[idx_top] = 1
        t_obs[idx_top] = t_true[idx_top]
    return X_views, e_obs, t_obs, betas, set(true_global)


def run_synthetic_benchmark_grid(
    sample_sizes: Sequence[int] = (100, 200),
    n_replicates: int = 3,
    n_test: int = 1500,
    B_stabl: int = 100,
    seed: int = 2026,
) -> pd.DataFrame:
    """
    Head-to-head synthetic survival benchmark evaluating active support size |S_hat|,
    empirical FDP, Jaccard index with ground-truth S*, and external test C-index.
    """
    records = []
    for n_samp in sample_sizes:
        for rep in range(n_replicates):
            s_rep = seed + rep * 131 + int(n_samp) * 17
            X_tr, e_tr, t_tr, betas, s_true = simulate_3view_survival(n_samp, seed=s_rep)
            X_te, e_te, t_te, _, _ = simulate_3view_survival(n_test, seed=s_rep + 99999, betas=betas)

            V_tr, V_te = [], []
            for Xm_tr, Xm_te in zip(X_tr, X_te):
                mu, sd = std_params(Xm_tr)
                V_tr.append((Xm_tr - mu) / sd)
                V_te.append((Xm_te - mu) / sd)
            X_all_tr = np.hstack(V_tr)
            X_all_te = np.hstack(V_te)

            skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=s_rep)
            oof_en = np.zeros((n_samp, 3))
            oof_la = np.zeros((n_samp, 3))
            for kv in range(3):
                for ti, vi in skf.split(V_tr[kv], e_tr):
                    oof_en[vi, kv] = V_tr[kv][vi] @ fit_surv_stabl(
                        V_tr[kv][ti], e_tr[ti], t_tr[ti], seed=s_rep + kv * 11, l1_ratio=0.5, B=max(40, B_stabl // 2)
                    )
                    oof_la[vi, kv] = V_tr[kv][vi] @ fit_surv_stabl(
                        V_tr[kv][ti], e_tr[ti], t_tr[ti], seed=s_rep + kv * 13, l1_ratio=1.0, B=max(40, B_stabl // 2)
                    )

            full_en = [
                fit_surv_stabl(V_tr[k], e_tr, t_tr, seed=s_rep + 100 + k, l1_ratio=0.5, B=B_stabl)
                for k in range(3)
            ]
            full_la = [
                fit_surv_stabl(V_tr[k], e_tr, t_tr, seed=s_rep + 200 + k, l1_ratio=1.0, B=B_stabl)
                for k in range(3)
            ]
            w_en = fit_cooperative_weights(oof_en, e_tr, t_tr, rho_agree=0.25)
            w_la = fit_cooperative_weights(oof_la, e_tr, t_tr, rho_agree=0.25)
            w_nc = fit_cooperative_weights(oof_en, e_tr, t_tr, rho_agree=0.0)

            methods = {
                "Coop-Surv-Stabl (EN)": np.concatenate([full_en[k] * w_en[k] for k in range(3)]),
                "Coop-Surv-Stabl (Lasso)": np.concatenate([full_la[k] * w_la[k] for k in range(3)]),
                "Surv-Stabl (No-Coop)": np.concatenate([full_en[k] * w_nc[k] for k in range(3)]),
                "Cooperative-Cox": fit_cooperative_cox_dense(V_tr, e_tr, t_tr, rho=0.25),
                "Cox-Lasso": fit_coxnet_tuned(X_all_tr, e_tr, t_tr, l1_ratio=1.0, seed=s_rep),
                "Early-EN": fit_coxnet_tuned(X_all_tr, e_tr, t_tr, l1_ratio=0.5, seed=s_rep),
                "DPCCA": fit_dpcca_linear_backproj(V_tr, e_tr, t_tr, seed=s_rep),
            }
            for m_name, b_vec in methods.items():
                s_hat = set(np.flatnonzero(np.abs(b_vec) > 1e-7).tolist())
                tp = len(s_hat & s_true)
                fp = len(s_hat - s_true)
                fdp = float(fp) / float(tp + fp) if (tp + fp) > 0 else 0.0
                jac = float(tp) / float(len(s_hat | s_true)) if len(s_hat | s_true) > 0 else 0.0
                c_te = harrell_c_index(e_te, t_te, X_all_te @ b_vec)
                records.append({
                    "Sample_Size": n_samp,
                    "Replicate": rep,
                    "Method": m_name,
                    "Selected_Features": len(s_hat),
                    "Empirical_FDR": fdp,
                    "Jaccard_vs_Truth": jac,
                    "External_Test_Cindex": c_te,
                })
    return pd.DataFrame(records)


def run_nested_cv_multimodal_benchmark(
    views: dict[str, np.ndarray],
    event: np.ndarray,
    time: np.ndarray,
    anchor_views: Sequence[str] = ("clinical",),
    ridge_views: Sequence[str] = (),
    noninvasive_views: Sequence[str] | None = None,
    n_splits: int = 5,
    n_repeats: int = 20,
    B_outer: int = 200,
    B_inner: int = 120,
    random_state: int = 2026,
) -> dict[str, object]:
    """
    Execute leak-free `n_repeats x n_splits` stratified nested cross-validation
    pooling out-of-fold risk scores for Mode 1 (full multimodal) and Mode 2
    (noninvasive / missing-omics fallback).
    """
    e = np.asarray(event, dtype=int)
    t = np.asarray(time, dtype=np.float64)
    n = len(e)
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)

    oof_m1 = np.zeros((n, n_repeats), dtype=np.float64)
    oof_m2 = np.zeros((n, n_repeats), dtype=np.float64)
    active_supports: list[set[int]] = []

    for split_id, (tr_idx, va_idx) in enumerate(rskf.split(np.zeros((n, 1)), e)):
        rep_id = split_id // n_splits
        v_tr = {k: np.asarray(val)[tr_idx] for k, val in views.items()}
        v_va = {k: np.asarray(val)[va_idx] for k, val in views.items()}

        model = CoopSurvStabl(
            anchor_views=anchor_views,
            ridge_views=ridge_views,
            noninvasive_views=noninvasive_views,
            B_outer=B_outer,
            B_inner=B_inner,
            random_state=random_state + split_id * 37,
        ).fit(v_tr, e[tr_idx], t[tr_idx])

        oof_m1[va_idx, rep_id] = model.predict_risk(v_va, mode=1)
        oof_m2[va_idx, rep_id] = model.predict_risk(v_va, mode=2)
        b_eff = model.effective_feature_weights(mode=1, standardized=True)
        active_supports.append(set(np.flatnonzero(np.abs(b_eff) > 1e-7).tolist()))

    pooled_m1 = oof_m1.mean(axis=1)
    pooled_m2 = oof_m2.mean(axis=1)

    jacc_pairs = []
    for i in range(len(active_supports)):
        for j in range(i + 1, len(active_supports)):
            u = len(active_supports[i] | active_supports[j])
            jacc_pairs.append(len(active_supports[i] & active_supports[j]) / float(u) if u > 0 else 0.0)

    return {
        "oof_risk_mode1": pooled_m1,
        "oof_risk_mode2": pooled_m2,
        "oof_cindex_mode1": harrell_c_index(e, t, pooled_m1),
        "oof_cindex_mode2": harrell_c_index(e, t, pooled_m2),
        "median_active_features": float(np.median([len(s) for s in active_supports])),
        "pairwise_jaccard": float(np.mean(jacc_pairs)) if jacc_pairs else 0.0,
    }
