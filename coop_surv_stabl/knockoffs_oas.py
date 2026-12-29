# -*- coding: utf-8 -*-
"""
knockoffs_oas.py
----------------
Row-space O(n^2 p) Gram spectral factorization and closed-form Oracle-Approximating
Shrinkage (OAS) equicorrelated second-order Gaussian Model-X knockoff synthesis
supporting rank-deficient p >> n radiomic and metabolomic feature blocks.
"""
from __future__ import annotations

import numpy as np


def generate_model_x_knockoff(
    X: np.ndarray,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """
    Synthesize equicorrelated second-order Gaussian Model-X knockoffs `X_tilde`
    directly in the n-dimensional sample row space using analytical OAS covariance
    shrinkage (Eq. S4-S5 in Supplementary Methods).

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Mean-centered / standardized training-fold omics design matrix (supports p >> n).
    rng : np.random.Generator, int, or None
        Random number generator or integer seed.

    Returns
    -------
    X_ko : np.ndarray of shape (n_samples, n_features)
        Second-order exchangeable knockoff matrix satisfying
        `X_ko.T @ X_ko / n ≈ Sigma_OAS` and `X.T @ X_ko / n ≈ Sigma_OAS - s * I_p`
        with `2 * Sigma_OAS - s * I_p > 0`.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array X of shape (n, p), got shape {X.shape}")
    n, p = X.shape
    if n == 0 or p == 0:
        return np.empty_like(X)

    if not isinstance(rng, np.random.Generator):
        rng = np.random.default_rng(rng)

    # Row-space Gram spectral decomposition in O(n^2 p)
    h, V = np.linalg.eigh((X @ X.T) / float(n))
    keep = h > 1e-10
    if not np.any(keep):
        return rng.normal(size=X.shape)

    h = h[keep]
    U = (V[:, keep].T @ X) / np.sqrt(float(n) * h[:, None])

    # Analytical Oracle-Approximating Shrinkage (OAS) toward isotropic target mu * I_p
    mu = float(h.sum()) / float(p)
    a = float(h @ h) / float(p * p)
    denom = max((n + 1.0) * (a - (mu * mu) / float(p)), 1e-12)
    shrink = float(np.clip((a + mu * mu) / denom, 0.01, 1.0))

    floor = shrink * mu
    eig = floor + (1.0 - shrink) * h
    s = min(mu, 1.9 * floor)

    Z = rng.normal(size=X.shape)
    sd = np.sqrt(max(2.0 * s - (s * s) / max(floor, 1e-12), 0.0))
    term_corr = np.sqrt(np.maximum(2.0 * s - (s * s) / eig, 0.0)) - sd
    return X - ((X @ U.T) * (s / eig)) @ U + sd * Z + ((Z @ U.T) * term_corr) @ U
