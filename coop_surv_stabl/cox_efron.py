# -*- coding: utf-8 -*-
"""
cox_efron.py
------------
Vectorized unique-time aggregated Efron & Breslow right-censored Cox partial
negative log-likelihood, analytical gradient, L-BFGS-B ridge/non-negative
agreement-penalized Cox solver, warm-started elastic-net Cox regularization path
(using scikit-survival when installed, with an exact pure-NumPy accelerated FISTA
fallback requiring zero C/C++ compilation), Breslow survival probability
calibration, and exact O(n log n) Harrell's C-index.
"""
from __future__ import annotations

import warnings
import numpy as np
from scipy import optimize
from sklearn.model_selection import StratifiedKFold

try:
    from sksurv.linear_model import CoxnetSurvivalAnalysis as _SksurvCoxnet
    from sksurv.metrics import concordance_index_censored as _sksurv_cindex
    from sksurv.util import Surv as _SksurvSurv

    HAS_SKSURV = True
except Exception:
    HAS_SKSURV = False


def canon_order(X: np.ndarray, e: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Deterministic tie-breaking sample order for reproducible L-BFGS-B optimization."""
    if X.ndim == 1:
        X = X[:, None]
    cols = [X[:, j] for j in range(min(X.shape[1], 8))]
    return np.lexsort((*cols, e, -t.astype(np.float64)))


class ExactTiedCox:
    """
    Exact unique-time aggregated Efron / Breslow Cox partial negative log-likelihood
    and analytical gradient evaluated in O(n) operations after a single time sort.
    """

    def __init__(self, e: np.ndarray, t: np.ndarray, ties: str = "efron"):
        if ties not in ("efron", "breslow"):
            raise ValueError(f"ties must be 'efron' or 'breslow', got {ties!r}")
        e_arr = np.asarray(e, dtype=np.float64)
        t_arr = np.asarray(t, dtype=np.float64)
        self.i = np.argsort(-t_arr, kind="stable")
        self.e = e_arr[self.i]
        t_sorted = t_arr[self.i]
        self.s = np.r_[0, np.flatnonzero(np.diff(t_sorted)) + 1]
        self.g = np.repeat(np.arange(len(self.s)), np.diff(np.r_[self.s, len(t_arr)]))
        d = np.add.reduceat(self.e, self.s).astype(int)
        self.j = np.repeat(np.arange(len(d)), d)
        self.f = (
            (np.arange(d.sum()) - np.repeat(np.cumsum(d) - d, d)) / np.maximum(d[self.j], 1)
            if ties == "efron"
            else np.zeros(len(self.j), dtype=np.float64)
        )

    def eval(self, eta: np.ndarray) -> tuple[float, np.ndarray]:
        """Return (negative_log_partial_likelihood, gradient_wrt_eta)."""
        if len(self.j) == 0:
            return 0.0, np.zeros_like(eta, dtype=np.float64)
        eta_c = np.clip(np.asarray(eta, dtype=np.float64), -30.0, 30.0)
        u = eta_c[self.i] - float(np.max(eta_c))
        r = np.exp(u)
        risk = np.add.reduceat(r, self.s).cumsum()
        a = np.maximum(risk[self.j] - self.f * np.add.reduceat(r * self.e, self.s)[self.j], 1e-15)
        w = np.bincount(self.j, 1.0 / a, minlength=len(risk))[::-1].cumsum()[::-1]
        v = np.bincount(self.j, self.f / a, minlength=len(risk))
        g = np.empty_like(u)
        g[self.i] = r * (w[self.g] - self.e * v[self.g]) - self.e
        return float(np.log(a).sum() - u @ self.e), g


def fit_ridge_cox(
    X: np.ndarray,
    e: np.ndarray,
    t: np.ndarray,
    lam: float = 0.15,
    ties: str = "efron",
    positive: bool = False,
    agree: float = 0.0,
) -> np.ndarray:
    """
    Fit L2-penalized (and optionally non-negative, pairwise agreement-penalized)
    exact tied-time Efron/Breslow Cox regression via L-BFGS-B with analytical gradient.
    """
    X = np.asarray(X, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if X.shape[1] == 0 or e.sum() < 2:
        return np.zeros(X.shape[1], dtype=np.float64)

    idx = canon_order(X, e, t)
    Xs = X[idx]
    engine = ExactTiedCox(e[idx], t[idx], ties=ties)
    p = Xs.shape[1]
    D = np.eye(p, dtype=np.float64) * float(lam)
    if agree > 0.0 and p > 1:
        v = (Xs.T @ Xs) / float(len(Xs))
        D = D + float(agree) * (np.diag(np.diag(v) * p) - v)
    n_ev = max(float(e.sum()), 1.0)

    def fun(b: np.ndarray) -> tuple[float, np.ndarray]:
        l_val, g_vec = engine.eval(Xs @ b)
        return l_val / n_ev + 0.5 * float(b @ D @ b), (Xs.T @ g_vec) / n_ev + D @ b

    bounds = [(0.0, 3.5)] * p if positive else None
    res = optimize.minimize(
        fun,
        np.zeros(p, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 600},
    )
    if not res.success:
        res = optimize.minimize(
            fun,
            res.x,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-13, "maxiter": 800},
        )
    return res.x.astype(np.float64)


def _fit_coxnet_path_fista(
    X: np.ndarray,
    e: np.ndarray,
    t: np.ndarray,
    alphas: np.ndarray,
    l1_ratio: float = 0.5,
    tol: float = 1e-5,
    max_iter: int = 250,
) -> np.ndarray:
    """
    Warm-started Nesterov FISTA proximal-gradient solver for elastic-net Breslow Cox
    across decreasing regularization grid `alphas`:
      min_b (1/n) * l_Breslow(X @ b) + alpha * [l1_ratio * ||b||_1 + 0.5 * (1 - l1_ratio) * ||b||_2^2]
    """
    n, p = X.shape
    n_f = float(n)
    engine = ExactTiedCox(e, t, ties="breslow")
    # Spectral norm upper-bound estimate via 6 power iterations for fast initial step size
    v = np.ones(min(n, p), dtype=np.float64)
    v /= max(np.linalg.norm(v), 1e-12)
    if n <= p:
        G = (X @ X.T) / n_f
        for _ in range(6):
            v = G @ v
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-12:
                v /= nrm
        spec_norm_sq = max(float(v @ (G @ v)), 1e-4)
    else:
        G = (X.T @ X) / n_f
        for _ in range(6):
            v = G @ v
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-12:
                v /= nrm
        spec_norm_sq = max(float(v @ (G @ v)), 1e-4)

    ev_frac = max(float(np.sum(e)) / n_f, 0.05)
    lip_base = max(0.5 * ev_frac * spec_norm_sq, 1e-4)

    coefs = np.zeros((p, len(alphas)), dtype=np.float64)
    b = np.zeros(p, dtype=np.float64)
    step0 = 1.0 / lip_base

    for a_idx, alpha in enumerate(alphas):
        l1_pen = float(alpha) * float(l1_ratio)
        l2_pen = float(alpha) * (1.0 - float(l1_ratio))
        z = b.copy()
        t_nesterov = 1.0
        step = step0

        for it in range(max_iter):
            f_z, g_eta = engine.eval(X @ z)
            f_z /= n_f
            grad = (X.T @ g_eta) / n_f

            # Proximal backtracking line search with gentle step recovery
            step = min(step * 1.15, step0 * 4.0)
            u = z
            while step > 1e-10:
                cand = z - step * grad
                if l1_pen > 0.0:
                    cand = np.sign(cand) * np.maximum(np.abs(cand) - step * l1_pen, 0.0)
                if l2_pen > 0.0:
                    cand /= 1.0 + step * l2_pen
                diff = cand - z
                f_cand = engine.eval(X @ cand)[0] / n_f
                quad_ub = f_z + float(diff @ grad) + float(diff @ diff) / (2.0 * step) + 1e-12
                if f_cand <= quad_ub:
                    u = cand
                    break
                step *= 0.5

            # Check proximal gradient mapping KKT residual ||(z - u) / step||_inf <= tol
            kkt_res = float(np.max(np.abs(z - u))) / max(step, 1e-12)
            if it >= 1 and kkt_res <= tol:
                b = u
                break
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_nesterov * t_nesterov))
            z = u + ((t_nesterov - 1.0) / t_next) * (u - b)
            t_nesterov = t_next
            b = u

        coefs[:, a_idx] = b
    return coefs


def fit_coxnet_path(
    X: np.ndarray,
    e: np.ndarray,
    t: np.ndarray,
    l1_ratio: float = 0.5,
    alphas: np.ndarray | None = None,
    n_alphas: int = 18,
    alpha_min_ratio: float = 0.10,
    tol: float = 1e-5,
    max_iter: int = 30000,
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit elastic-net Cox regularization path returning `(coefs, alphas)` where
    `coefs` has shape `(p, len(alphas))`. Uses `scikit-survival` if available
    (`backend='auto'`), falling back seamlessly to pure-NumPy warm-started FISTA.
    """
    X = np.asarray(X, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    n, p = X.shape
    if alphas is None:
        g0 = X.T @ ExactTiedCox(e, t, ties="breslow").eval(np.zeros(n))[1]
        lam_max = max(float(np.max(np.abs(g0))) / float(n) / max(float(l1_ratio), 0.05), 1e-6)
        alphas = np.geomspace(lam_max * 1.10, lam_max * float(alpha_min_ratio), int(n_alphas))
    else:
        alphas = np.asarray(alphas, dtype=np.float64)

    if p == 0 or e.sum() < 2:
        return np.zeros((p, len(alphas)), dtype=np.float64), alphas

    use_sksurv = (backend == "sksurv") or (backend == "auto" and HAS_SKSURV)
    if use_sksurv:
        y_sk = _SksurvSurv.from_arrays(e.astype(bool), t)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                m = _SksurvCoxnet(
                    l1_ratio=float(l1_ratio),
                    alphas=alphas,
                    tol=tol,
                    max_iter=max_iter,
                ).fit(X, y_sk)
                out = np.zeros((p, len(alphas)), dtype=np.float64)
                out[:, : m.coef_.shape[1]] = m.coef_
                return out, alphas
            except Exception:
                if backend == "sksurv":
                    raise

    coefs = _fit_coxnet_path_fista(X, e, t, alphas=alphas, l1_ratio=l1_ratio, tol=max(tol, 1e-5))
    return coefs, alphas


def harrell_c_index(event: np.ndarray, time: np.ndarray, risk: np.ndarray) -> float:
    """
    Exact Harrell's concordance index for right-censored survival outcomes.
    Uses `sksurv` when installed, or an exact O(n log n) Fenwick-tree implementation
    in pure NumPy that handles tied times and tied risk scores identically.
    """
    e = np.asarray(event, dtype=bool)
    t = np.asarray(time, dtype=np.float64)
    r = np.asarray(risk, dtype=np.float64)
    if len(t) < 2 or not np.any(e) or float(np.std(r)) < 1e-12:
        return 0.50

    if HAS_SKSURV:
        return float(_sksurv_cindex(e, t, r)[0])

    # Exact pure-NumPy O(n log n) Fenwick-tree evaluation processing unique times descending
    uniq_r, r_rank = np.unique(np.round(r, 12), return_inverse=True)
    m = len(uniq_r)
    bit = np.zeros(m + 1, dtype=np.int64)

    def _add(idx0: int, delta: int) -> None:
        k = idx0 + 1
        while k <= m:
            bit[k] += delta
            k += k & (-k)

    def _prefix_sum(idx0: int) -> int:
        s = 0
        k = idx0 + 1
        while k > 0:
            s += int(bit[k])
            k -= k & (-k)
        return s

    order = np.argsort(-t, kind="stable")
    t_s = t[order]
    e_s = e[order]
    rk_s = r_rank[order]

    concordant = 0.0
    comparable = 0
    total_in_tree = 0

    starts = np.r_[0, np.flatnonzero(np.diff(t_s)) + 1]
    ends = np.r_[starts[1:], len(t_s)]

    for s0, s1 in zip(starts, ends):
        blk_e = e_s[s0:s1]
        blk_rk = rk_s[s0:s1]
        cens_rk = blk_rk[~blk_e]
        ev_rk = blk_rk[blk_e]

        # Censored observations at time tau_k are still at risk (T_j == T_i, delta_j == 0)
        for cr in cens_rk:
            _add(int(cr), 1)
            total_in_tree += 1

        # Evaluate each event at time tau_k against strictly larger times + same-time censored
        for er in ev_rk:
            er_i = int(er)
            le_cnt = _prefix_sum(er_i)
            lt_cnt = _prefix_sum(er_i - 1) if er_i > 0 else 0
            eq_cnt = le_cnt - lt_cnt
            # Event risk r_i > r_j means j has smaller risk rank (lt_cnt)
            concordant += float(lt_cnt) + 0.5 * float(eq_cnt)
            comparable += total_in_tree

        # Insert events at tau_k into risk tree for earlier event times (< tau_k)
        for er in ev_rk:
            _add(int(er), 1)
            total_in_tree += 1

    return float(concordant / comparable) if comparable > 0 else 0.50


def fit_coxnet_tuned(
    X: np.ndarray,
    e: np.ndarray,
    t: np.ndarray,
    l1_ratio: float = 0.5,
    seed: int = 2026,
    n_alphas: int = 18,
    alpha_min_ratio: float = 0.08,
) -> np.ndarray:
    """Inner 3-fold stratified CV-tuned elastic-net Cox (`l1_ratio=1.0` -> Cox-Lasso)."""
    X = np.asarray(X, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    n, p = X.shape
    if p == 0 or e.sum() < 3 or float(np.max(np.std(X, axis=0))) < 1e-8:
        return np.zeros(p, dtype=np.float64)

    full_coefs, alphas = fit_coxnet_path(
        X, e, t, l1_ratio=l1_ratio, n_alphas=n_alphas, alpha_min_ratio=alpha_min_ratio
    )
    n_splits = min(3, int(e.sum()))
    if n_splits < 2:
        return full_coefs[:, len(alphas) // 2].copy()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros((n, len(alphas)), dtype=np.float64)
    for tr_i, va_i in skf.split(X, e.astype(int)):
        c_i, _ = fit_coxnet_path(X[tr_i], e[tr_i], t[tr_i], l1_ratio=l1_ratio, alphas=alphas)
        oof[va_i] = X[va_i] @ c_i

    best_c, best_j = -1.0, len(alphas) // 2
    for j in range(len(alphas)):
        col = oof[:, j]
        if float(np.std(col)) < 1e-8:
            continue
        cv_c = harrell_c_index(e, t, col)
        if cv_c > best_c:
            best_c = cv_c
            best_j = j
    return full_coefs[:, best_j].copy()


def breslow_surv_probs(
    lp_tr: np.ndarray,
    t_tr: np.ndarray,
    e_tr: np.ndarray,
    lp_te: np.ndarray,
    horizons: np.ndarray,
) -> np.ndarray:
    """
    Compute calibrated survival probabilities S(t | lp_te) at specified time horizons
    strictly from the training-fold Breslow baseline cumulative hazard H_0(t).
    """
    lp_tr = np.asarray(lp_tr, dtype=np.float64)
    t_tr = np.asarray(t_tr, dtype=np.float64)
    e_tr = np.asarray(e_tr, dtype=np.float64)
    lp_te = np.asarray(lp_te, dtype=np.float64)
    horizons = np.asarray(horizons, dtype=np.float64)

    mu = float(np.mean(lp_tr))
    r_tr = np.exp(np.clip(lp_tr - mu, -20.0, 20.0))
    r_te = np.exp(np.clip(lp_te - mu, -20.0, 20.0))
    ev_times = np.sort(np.unique(t_tr[e_tr == 1]))
    h0_cum = np.zeros(len(horizons), dtype=np.float64)
    for ti in ev_times:
        d_i = float(np.sum((t_tr == ti) & (e_tr == 1)))
        denom = max(float(np.sum(r_tr[t_tr >= ti])), 1e-12)
        h0_cum[horizons >= ti] += d_i / denom
    S = np.exp(-r_te[:, None] * h0_cum[None, :])
    return np.clip(S, 1e-4, 1.0 - 1e-6)
