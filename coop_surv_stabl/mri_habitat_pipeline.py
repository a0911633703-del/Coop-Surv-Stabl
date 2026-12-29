# -*- coding: utf-8 -*-
"""
mri_habitat_pipeline.py
-----------------------
Multi-sequence MRI preprocessing, five-mask contour-perturbation ICC(3,1)
reliability screening, collinearity pruning, and sliding-window voxel-wise
spatial habitat intratumoral heterogeneity (ITH) quantification.

Works out-of-the-box with pure NumPy/SciPy/scikit-learn (vectorized 3x3 local
micro-texture habitat extraction), and automatically unlocks SimpleITK N4
B-spline bias-field correction and 93-feature 3x3 PyRadiomics voxel extraction
when `SimpleITK` and `pyradiomics` are installed.
"""
from __future__ import annotations

import logging
import warnings
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    gaussian_filter,
    generate_binary_structure,
    label as cc_label,
)
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


def icc_3_1_fast(X_n_k_p: np.ndarray) -> np.ndarray:
    """
    Fast vectorized two-way mixed single-measure intraclass correlation coefficient
    ICC(3,1) across `n` subjects, `k` perturbation masks, and `p` features.
    """
    X = np.asarray(X_n_k_p, dtype=np.float64)
    if X.ndim != 3:
        raise ValueError(f"Expected 3D array (n_patients, k_masks, p_features), got {X.shape}")
    n, k, _ = X.shape
    mu = X.mean(axis=1, keepdims=True)
    b = k * mu[:, 0, :].var(axis=0, ddof=1)
    resid = X - mu
    v = np.sum((resid - resid.mean(axis=0)) ** 2, axis=(0, 1)) / max((n - 1) * (k - 1), 1)
    return (b - v) / np.maximum(b + (k - 1) * v, 1e-18)


def prune_collinear(X: np.ndarray, max_rho: float = 0.90) -> np.ndarray:
    """Greedy Spearman rank-correlation collinearity pruner returning kept column indices."""
    X = np.asarray(X, dtype=np.float64)
    valid = np.flatnonzero(np.isfinite(X).all(axis=0) & (X.std(axis=0) > 1e-8))
    if len(valid) < 2:
        return valid
    rk = rankdata(X[:, valid], axis=0)
    corr = np.abs(np.corrcoef(rk.T)) > float(max_rho)
    keep = np.ones(len(valid), dtype=bool)
    for j in range(len(valid)):
        if keep[j]:
            keep[j + 1 :] &= ~corr[j, j + 1 :]
    return valid[keep]


def generate_5_contour_perturbations(mask_3d: np.ndarray, seed: int = 2026, min_px: int = 8) -> np.ndarray:
    """
    Generate five morphological ROI contour perturbations `[orig, erode, dilate, shift, jitter]`
    of shape `(5, Z, H, W)` (or `(5, H, W)` if 2D input is given).
    """
    is_2d = mask_3d.ndim == 2
    m = (mask_3d[None, :, :] if is_2d else mask_3d).astype(bool)
    zs = np.flatnonzero(m.any(axis=(1, 2)))
    if len(zs) == 0:
        out = np.zeros((5, *m.shape), dtype=bool)
        return out[:, 0] if is_2d else out

    yy, xx = np.where(m.any(axis=0))
    pad = 8
    y_sl = slice(max(0, int(yy.min()) - pad), min(m.shape[1], int(yy.max()) + pad + 1))
    x_sl = slice(max(0, int(xx.min()) - pad), min(m.shape[2], int(xx.max()) + pad + 1))
    sub = m[zs, y_sl, x_sl]

    rng = np.random.default_rng(seed)
    st = generate_binary_structure(2, 1)[None, :, :]
    er = binary_erosion(sub, structure=st)
    for zi in range(sub.shape[0]):
        if sub[zi].sum() > 0 and er[zi].sum() < min(min_px, int(sub[zi].sum())):
            bnd = sub[zi] & (~er[zi])
            by, bx = np.where(bnd)
            er[zi] = sub[zi].copy()
            nd = max(1, min(len(by) // 3, max(0, int(sub[zi].sum()) - min_px)))
            if len(by) > 0 and nd > 0:
                d_i = rng.choice(len(by), size=nd, replace=False)
                er[zi, by[d_i], bx[d_i]] = False

    di = binary_dilation(sub, structure=st)
    dy, dx = int(rng.choice([-1, 1])), int(rng.choice([-1, 1]))
    sh = ndi.shift(sub, (0, dy, dx), order=0, mode="constant", prefilter=False)
    sm = gaussian_filter(sub.astype(np.float32), sigma=(0.0, 1.0, 1.0))
    fld = gaussian_filter(rng.standard_normal(sub.shape).astype(np.float32), sigma=(0.0, 1.5, 1.5))
    fld /= np.maximum(fld.std(axis=(1, 2), keepdims=True), 1e-7)
    jt = (((sm + 0.15 * fld) >= 0.5) & di) | er
    for zi in range(sub.shape[0]):
        if sub[zi].sum() > 0 and jt[zi].sum() < min(min_px, int(sub[zi].sum())):
            jt[zi] = sub[zi]

    stacked = np.stack([sub, er, di, sh, jt], axis=0)
    out = np.zeros((5, *m.shape), dtype=bool)
    out[:, zs, y_sl, x_sl] = stacked
    return out[:, 0] if is_2d else out


_OFF_2D = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=np.int32)
_PAIR_2D = np.array(
    [(i, j) for i in range(9) for j in range(i + 1, 9) if np.abs(_OFF_2D[i] - _OFF_2D[j]).max() <= 1],
    dtype=np.int32,
).T


def fast_local_5d_features_2d(img2d: np.ndarray, msk2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Pure-NumPy vectorized masked 3x3 sliding-window local micro-texture descriptors
    at every tumor pixel: `[intensity, local_mean, local_sd, local_entropy, log1p(GLCM_contrast)]`.
    """
    img2d = np.asarray(img2d, dtype=np.float64)
    msk2d = np.asarray(msk2d) > 0
    if img2d.shape != msk2d.shape:
        raise ValueError(f"img2d shape {img2d.shape} must match msk2d shape {msk2d.shape}")
    coords = np.argwhere(msk2d)
    if len(coords) == 0:
        return np.zeros((0, 5), dtype=np.float64), coords
    q = (coords[:, None, :] + _OFF_2D[None, :, :] + 1).transpose(2, 0, 1)
    good = np.pad(msk2d, 1)[q[0], q[1]]
    x = np.pad(img2d, 1)[q[0], q[1]]
    n = np.maximum(good.sum(axis=1), 1)
    u = (x * good).sum(axis=1) / n
    sd = np.sqrt(np.maximum((good * (x - u[:, None]) ** 2).sum(axis=1) / n, 0.0))
    bins = np.floor(4.0 * x).astype(np.int32)
    h = (bins[:, :, None] == bins[:, None, :]) & good[:, :, None] & good[:, None, :]
    ent = np.log2(n) - (np.log2(np.maximum(h.sum(axis=2), 1)) * good).sum(axis=1) / n
    pi, pj = _PAIR_2D
    keep = good[:, pi] & good[:, pj]
    contrast = (((bins[:, pi] - bins[:, pj]) ** 2) * keep).sum(axis=1) / np.maximum(keep.sum(axis=1), 1)
    feat = np.column_stack([x[:, 4], u, sd, ent, np.log1p(contrast)]).astype(np.float64)
    return feat, coords


def compute_voxel_habitat_ith_2d(
    slice_img: np.ndarray,
    slice_mask: np.ndarray,
    use_pyradiomics_93: bool = False,
    clustering: str = "adaptive_kmeans",
    random_state: int = 42,
) -> tuple[np.ndarray, float]:
    """
    Partition a 2D axial tumor ROI into ecological subregions via 3x3 sliding-window
    local micro-texture descriptors (either 93 PyRadiomics voxel features when
    `use_pyradiomics_93=True` and `pyradiomics` is installed, or fast pure-NumPy
    masked 3x3 micro-textures) and compute connected-component spatial habitat
    fragmentation ITH in `[0, 1]`.

    Returns
    -------
    habitat_map : np.ndarray of shape `slice_img.shape` (int32, 0 outside ROI, 1..K inside ROI)
    ith_score : float in `[0.0, 1.0]`
    """
    sl_img = np.asarray(slice_img, dtype=np.float64)
    sl_msk = np.asarray(slice_mask) > 0
    coords = np.argwhere(sl_msk)
    n_px = len(coords)
    hmap = np.zeros(sl_img.shape, dtype=np.int32)
    if n_px < 8:
        if n_px > 0:
            hmap[coords[:, 0], coords[:, 1]] = 1
        return hmap, 0.0

    if use_pyradiomics_93:
        import SimpleITK as sitk
        import radiomics
        from radiomics import featureextractor

        radiomics.logger.setLevel(logging.ERROR)
        ext = featureextractor.RadiomicsFeatureExtractor(
            force2D=True,
            force2Ddimension=0,
            kernelRadius=1,
            maskedKernel=True,
            binWidth=0.25,
            voxelArrayShift=10.0,
            normalize=False,
        )
        ext.disableAllImageTypes()
        ext.enableImageTypeByName("Original")
        ext.enableAllFeatures()
        ext.disableFeatureClassByName("shape2D")

        ys, xs = np.where(sl_msk)
        pad = 4
        y0, y1 = max(0, int(ys.min()) - pad), min(sl_img.shape[0], int(ys.max()) + pad + 1)
        x0, x1 = max(0, int(xs.min()) - pad), min(sl_img.shape[1], int(xs.max()) + pad + 1)
        sub_i = sl_img[y0:y1, x0:x1].astype(np.float32)
        sub_u = binary_dilation(sl_msk[y0:y1, x0:x1], iterations=2).astype(np.uint8)
        sitk_i = sitk.GetImageFromArray(sub_i[None, :, :])
        sitk_m = sitk.GetImageFromArray(sub_u[None, :, :])
        res = ext.execute(sitk_i, sitk_m, label=1, voxelBased=True)
        fnames = sorted([k for k in res.keys() if not k.startswith("diagnostics_")])
        maps = [
            np.nan_to_num(sitk.GetArrayFromImage(res[k])[0].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            for k in fnames
        ]
        cube = np.stack(maps, axis=-1)
        sub_coords = coords - np.array([[y0, x0]])
        X_px = cube[sub_coords[:, 0], sub_coords[:, 1], :]
    else:
        X_px, coords = fast_local_5d_features_2d(sl_img, sl_msk)

    anc = sl_img[coords[:, 0], coords[:, 1]]
    keep = np.std(X_px, axis=0) > 1e-8
    X_std = StandardScaler().fit_transform(X_px[:, keep]) if np.any(keep) else np.zeros((n_px, 1))

    if clustering == "soft_gmm":
        n_pc = min(6, X_std.shape[1], n_px - 2)
        Z_pc = PCA(n_components=max(1, n_pc), random_state=random_state).fit_transform(X_std)
        k_use = min(3, max(2, n_px // 6))
        raw_lbl = GaussianMixture(
            n_components=k_use, covariance_type="diag", reg_covar=0.18, random_state=random_state
        ).fit_predict(Z_pc)
    elif clustering == "fixed_k3":
        k_use = min(3, max(2, n_px // 6))
        raw_lbl = KMeans(n_clusters=k_use, n_init=10, max_iter=250, random_state=random_state).fit_predict(X_std)
    else:
        k_max = min(10, max(2, n_px // 6))
        inertias, km_lbls = {}, {}
        for k in range(2, k_max + 1):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                km = KMeans(n_clusters=k, n_init=10, max_iter=250, random_state=random_state).fit(X_std)
            inertias[k] = float(km.inertia_)
            km_lbls[k] = km.labels_
        ks = sorted(inertias.keys())
        if len(ks) <= 2:
            k_opt = ks[0]
        else:
            xn = (np.array(ks) - ks[0]) / max(ks[-1] - ks[0], 1e-9)
            yn = (np.array([inertias[k] for k in ks]) - inertias[ks[-1]]) / max(
                inertias[ks[0]] - inertias[ks[-1]], 1e-9
            )
            d = 1.0 - xn - yn
            k_opt = min(3, ks[-1]) if d.max() <= 0.02 else ks[int(np.argmax(d))]
        raw_lbl = km_lbls[k_opt]

    uniq = np.unique(raw_lbl)
    means = [float(np.mean(anc[raw_lbl == u])) for u in uniq]
    remap = {u: rank + 1 for rank, u in enumerate(uniq[np.argsort(means)])}
    ord_lbl = np.array([remap[u] for u in raw_lbl], dtype=np.int32)
    hmap[coords[:, 0], coords[:, 1]] = ord_lbl

    struct_8 = generate_binary_structure(2, 2)
    sp = 0.0
    for cid in np.unique(ord_lbl):
        lb, nc = cc_label(hmap == cid, structure=struct_8)
        if nc == 0:
            continue
        sz = np.bincount(lb.ravel())[1:]
        vl = sz[sz >= 2]
        if vl.size == 0:
            vl = sz[sz > 1] if np.any(sz > 1) else sz
        sp += float(vl.max()) / float(vl.size)

    ith_val = float(np.clip(1.0 - sp / float(n_px), 0.0, 1.0))
    return hmap, ith_val


def n4_bias_correct_and_zscore(
    img_3d: np.ndarray,
    mask_3d: np.ndarray,
    spacing: tuple[float, float, float] = (1.0, 1.0, 4.0),
    return_bias: bool = False,
):
    """
    SimpleITK N4 B-spline bias-field correction followed by body-foreground
    [0.5, 99.5] percentile clipping and Z-score intensity normalization to
    eliminate radiofrequency coil inhomogeneity and inter-scanner inconsistencies.
    """
    import SimpleITK as sitk

    ia = np.asarray(img_3d, dtype=np.float32)
    ma = np.asarray(mask_3d) > 0
    pos = ia > 0
    if np.sum(pos) >= 100:
        p15 = float(np.percentile(np.log1p(np.maximum(ia[pos], 0.0)), 15.0))
        fg = (np.log1p(np.maximum(ia, 0.0)) > p15) & pos
        for z in range(fg.shape[0]):
            fg[z] = binary_fill_holes(fg[z])
        fg = fg | ma
    else:
        fg = np.ones_like(ia, dtype=bool)

    pos_img = np.maximum(ia, 0.0).astype(np.float32)
    work_arr = (pos_img + 1.0) if (np.any(fg) and float(pos_img[fg].min()) <= 0.0) else pos_img.copy()

    sitk_in = sitk.GetImageFromArray(work_arr)
    sitk_in.SetSpacing(spacing)
    sitk_fg = sitk.GetImageFromArray(fg.astype(np.uint8))
    sitk_fg.SetSpacing(spacing)

    sh_x = 2 if sitk_in.GetSize()[0] >= 32 else 1
    sh_y = 2 if sitk_in.GetSize()[1] >= 32 else 1
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.SetMaximumNumberOfIterations([30, 20])
    n4.SetConvergenceThreshold(0.001)
    _ = n4.Execute(sitk.Shrink(sitk_in, [sh_x, sh_y, 1]), sitk.Shrink(sitk_fg, [sh_x, sh_y, 1]))
    exp_bias = sitk.Exp(n4.GetLogBiasFieldAsImage(sitk_in))
    bias_arr = sitk.GetArrayFromImage(exp_bias).astype(np.float32)
    corr_arr = sitk.GetArrayFromImage(sitk.Cast(sitk_in, sitk.sitkFloat32) / exp_bias).astype(np.float32)

    lo, hi = np.percentile(corr_arr[fg], [0.5, 99.5])
    clipped = np.clip(corr_arr, lo, hi)
    mu = float(np.mean(clipped[fg]))
    sd = max(float(np.std(clipped[fg])), 1e-6)
    z_arr = ((clipped - mu) / sd).astype(np.float32)
    if return_bias:
        return z_arr, bias_arr
    return z_arr
