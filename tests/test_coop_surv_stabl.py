# -*- coding: utf-8 -*-
"""
Unit and mathematical invariant tests for Coop-Surv-Stabl.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coop_surv_stabl import (
    CoopSurvStabl,
    ExactTiedCox,
    FoldPreprocessor,
    compute_voxel_habitat_ith_2d,
    fit_coxnet_path,
    fit_surv_stabl,
    generate_model_x_knockoff,
    generate_5_contour_perturbations,
    harrell_c_index,
    icc_3_1_fast,
    simulate_3view_survival,
)


class TestCoopSurvStabl(unittest.TestCase):
    def test_01_exact_tied_cox_gradient_matches_finite_difference(self) -> None:
        rng = np.random.default_rng(101)
        t = np.array([2.0, 2.0, 5.0, 5.0, 5.0, 8.0, 12.0, 12.0])
        e = np.array([1, 1, 1, 0, 1, 0, 1, 0])
        eta = rng.normal(size=len(t))

        for tie_mode in ("efron", "breslow"):
            eng = ExactTiedCox(e, t, ties=tie_mode)
            f0, grad = eng.eval(eta)
            self.assertTrue(np.isfinite(f0))
            eps = 1e-6
            num_grad = np.zeros_like(eta)
            for i in range(len(eta)):
                d = np.zeros_like(eta)
                d[i] = eps
                num_grad[i] = (eng.eval(eta + d)[0] - eng.eval(eta - d)[0]) / (2.0 * eps)
            np.testing.assert_allclose(grad, num_grad, rtol=1e-5, atol=1e-6)

    def test_02_harrell_c_index_matches_pairwise_definition(self) -> None:
        rng = np.random.default_rng(202)
        t = rng.choice([3.0, 5.0, 8.0, 10.0, 15.0], size=45)
        e = rng.binomial(1, 0.55, size=45)
        r = rng.normal(size=45).round(2)  # induce tied risks as well as tied times

        # Brute-force O(n^2) exact Harrell's C-index
        num, den = 0.0, 0
        for i in range(len(t)):
            if e[i] != 1:
                continue
            for j in range(len(t)):
                if (t[i] < t[j]) or (t[i] == t[j] and e[j] == 0):
                    den += 1
                    if abs(r[i] - r[j]) <= 1e-12:
                        num += 0.5
                    elif r[i] > r[j]:
                        num += 1.0
        expected = num / den
        self.assertAlmostEqual(harrell_c_index(e, t, r), expected, places=12)

    def test_03_row_space_oas_knockoff_p_much_larger_than_n(self) -> None:
        rng = np.random.default_rng(303)
        X = rng.normal(size=(50, 320))
        X = (X - X.mean(axis=0)) / X.std(axis=0)
        X_ko = generate_model_x_knockoff(X, rng=42)
        self.assertEqual(X_ko.shape, X.shape)
        self.assertTrue(np.isfinite(X_ko).all())
        # Knockoffs must not trivially equal X
        self.assertGreater(float(np.linalg.norm(X - X_ko)), 10.0)

    def test_04_surv_stabl_and_dual_mode_coop_shap_additivity(self) -> None:
        X_tr, e_tr, t_tr, betas, _ = simulate_3view_survival(
            n_samples=110, dims=(8, 80, 80), n_true=(2, 4, 3), seed=404
        )
        X_te, e_te, t_te, _, _ = simulate_3view_survival(
            n_samples=200, dims=(8, 80, 80), n_true=(2, 4, 3), betas=betas, seed=505
        )
        v_tr = {"clinical": X_tr[0], "mri": X_tr[1], "lcms": X_tr[2]}
        v_te_m1 = {"clinical": X_te[0], "mri": X_te[1], "lcms": X_te[2]}
        v_te_m2 = {"clinical": X_te[0], "mri": X_te[1]}

        model = CoopSurvStabl(
            anchor_views=("clinical",),
            noninvasive_views=("clinical", "mri"),
            B_outer=50,
            B_inner=30,
            random_state=2026,
        ).fit(v_tr, e_tr, t_tr)

        r1 = model.predict_risk(v_te_m1, mode="auto")
        r2 = model.predict_risk(v_te_m2, mode="auto")
        self.assertGreater(harrell_c_index(e_te, t_te, r1), 0.62)
        self.assertGreater(harrell_c_index(e_te, t_te, r2), 0.60)

        surv = model.predict_survival_proba(v_te_m1, horizons=[10.0, 20.0])
        self.assertEqual(surv.shape, (200, 2))
        self.assertTrue(np.all(surv[:, 0] >= surv[:, 1]))

        shap_m = model.explain_heldout_shap(v_te_m1, mode=1)
        r_tr1 = model.predict_risk(v_tr, mode=1)
        np.testing.assert_allclose(shap_m.sum(axis=1), r1 - r_tr1.mean(), atol=1e-10)

    def test_05_icc_perturbations_fold_preprocessor_and_habitat_ith(self) -> None:
        rng = np.random.default_rng(606)
        # Reliable feature 0 (ICC ~ 0.99) vs pure noise feature 1 (ICC ~ 0)
        subj = rng.normal(size=(40, 1))
        f_good = subj + rng.normal(0, 0.05, size=(40, 5))
        f_bad = rng.normal(0, 1.0, size=(40, 5))
        R5 = np.stack([f_good, f_bad], axis=-1)
        iccs = icc_3_1_fast(R5)
        self.assertGreater(iccs[0], 0.95)
        self.assertLess(iccs[1], 0.30)

        C = rng.normal(size=(40, 4))
        C[0, 1] = np.nan
        M = np.abs(rng.lognormal(mean=10.0, sigma=0.8, size=(40, 25)))
        pp = FoldPreprocessor(ion_modes=["POS"] * 12 + ["NEG"] * 13).fit(C[:30], M[:30], R5[:30])
        out = pp.transform(C[30:], M[30:], R5[30:])
        self.assertEqual(out["radiomics"].shape[1], 1)  # kept only reliable feature 0!

        yy, xx = np.mgrid[:36, :36]
        mask = ((yy - 18) ** 2 + (xx - 18) ** 2) <= 9 ** 2
        m5 = generate_5_contour_perturbations(mask, seed=42)
        self.assertEqual(m5.shape, (5, 36, 36))
        img_hom = np.where(xx < 18, -1.0, 1.0)
        img_het = ((yy + xx) % 3 - 1.0).astype(float)
        _, ith_hom = compute_voxel_habitat_ith_2d(img_hom, mask)
        _, ith_het = compute_voxel_habitat_ith_2d(img_het, mask)
        self.assertGreater(ith_het, ith_hom)

    def test_06_coxnet_fista_path_satisfies_exact_kkt_conditions(self) -> None:
        X_views, e, t, _, _ = simulate_3view_survival(n_samples=80, dims=(60, 60, 60), n_true=(3, 3, 2), seed=707)
        X = np.hstack(X_views)
        X = (X - X.mean(axis=0)) / X.std(axis=0)
        l1_ratio = 0.5
        coefs, alphas = fit_coxnet_path(X, e, t, l1_ratio=l1_ratio, n_alphas=10, tol=1e-6, backend="numpy")
        eng = ExactTiedCox(e, t, ties="breslow")
        b = coefs[:, -1]
        self.assertGreater(int(np.sum(np.abs(b) > 1e-6)), 3)
        grad = (X.T @ eng.eval(X @ b)[1]) / float(len(X)) + alphas[-1] * (1.0 - l1_ratio) * b
        act = np.abs(b) > 1e-6
        np.testing.assert_allclose(grad[act] + alphas[-1] * l1_ratio * np.sign(b[act]), 0.0, atol=2e-4)
        self.assertTrue(np.all(np.abs(grad[~act]) <= alphas[-1] * l1_ratio + 2e-4))


if __name__ == "__main__":
    unittest.main(verbosity=2)
