"""Numerical checks for the Step 2 detector and scoring, using synthetic data."""

import unittest
import numpy as np
from scipy.linalg import eigh

from oscd_baseline import aggregate, counts, indices, irmad, metrics, predict


class BaselineChecks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(19)
        self.before = self.rng.uniform(0.05, 0.7, (96, 96, 6)).astype(np.float32)
        self.valid = np.ones((96, 96), dtype=bool)

    def test_identical_pair_has_no_change(self):
        statistic, _ = irmad(self.before, self.before, self.valid)
        self.assertLess(float(np.max(statistic)), 1e-5)
        self.assertFalse(predict(statistic, np.zeros_like(self.before[..., :3]), self.valid, 0.001).any())

    def test_per_band_gain_and_offset_do_not_create_change(self):
        after = self.before * np.array([1.2, 0.7, 1.1, 0.9, 1.3, 0.8]) + np.array([0.1, 0.04, 0.02, 0.03, 0.05, 0.02])
        statistic, _ = irmad(self.before, after, self.valid)
        self.assertLess(float(np.quantile(statistic, 0.99)), 1e-3)

    def test_first_iteration_matches_independent_generalized_eigen_solver(self):
        # Independent CCA formulation checks the SVD whitening implementation.
        after = self.before * 0.8 + self.rng.normal(0, 0.02, self.before.shape)
        x = self.before.reshape(-1, 6).astype(float)
        y = after.reshape(-1, 6)
        x -= x.mean(0); y -= y.mean(0)
        xx, yy, xy = x.T @ x / len(x), y.T @ y / len(x), x.T @ y / len(x)
        xx_r = xx + np.eye(6) * np.trace(xx) / 6 * 1e-6
        yy_r = yy + np.eye(6) * np.trace(yy) / 6 * 1e-6
        operator = xy @ np.linalg.solve(yy_r, xy.T)
        eigenvalues, a = eigh((operator + operator.T) / 2, xx_r)
        rho = np.sqrt(eigenvalues)
        b = np.linalg.solve(yy_r, xy.T @ a) / rho
        variance = np.diag(a.T @ xx @ a + b.T @ yy @ b - 2 * a.T @ xy @ b)
        mad = x @ a - y @ b
        reference = np.sum(mad * mad / variance, axis=1).reshape(self.valid.shape)
        actual, _ = irmad(self.before, after, self.valid, max_iter=1)
        np.testing.assert_allclose(actual, reference, rtol=1e-5, atol=1e-5)

    def test_planted_change_survives_and_invalid_pixels_do_not(self):
        after = self.before.copy() + self.rng.normal(0, 0.001, self.before.shape)
        after[30:50, 40:60] = self.rng.uniform(0.1, 0.9, (20, 20, 6))
        valid = self.valid.copy()
        valid[:4] = False
        after[:4] = np.nan
        statistic, info = irmad(self.before, after, valid)
        truth = np.zeros_like(valid)
        truth[30:50, 40:60] = True
        prediction = predict(statistic, np.zeros((*valid.shape, 3)), valid, 0.001)
        self.assertTrue(np.isnan(statistic[:4]).all())
        self.assertFalse(prediction[:4].any())
        result = metrics(counts(prediction, truth, valid))
        self.assertGreater(result["recall"], 0.9)
        self.assertGreater(result["precision"], 0.9)
        self.assertLessEqual(info["iterations"], 30)

    def test_index_equations_and_component_filter(self):
        image = np.array([[[0.1, 0.2, 0.1, 0.5, 0.3, 0.2]]])
        np.testing.assert_allclose(indices(image), [[[2/3, -0.25, -0.2]]])
        statistic = np.zeros((8, 8))
        statistic[1, 1] = 100
        statistic[4:6, 4:6] = 100
        valid = np.ones((8, 8), dtype=bool)
        delta = np.zeros((8, 8, 3))
        self.assertEqual(int(predict(statistic, delta, valid, 0.01).sum()), 4)
        self.assertEqual(int(predict(statistic, delta, valid, 0.01, 0.1).sum()), 0)

    def test_scoring_excludes_invalid_and_uses_correct_denominators(self):
        prediction = np.array([True, True, False, True, False])
        truth = np.array([True, False, True, False, False])
        valid = np.array([True, True, True, False, True])
        result = metrics(counts(prediction, truth, valid))
        self.assertEqual(result["valid_pixels"], 4)
        self.assertAlmostEqual(result["precision"], 0.5)
        self.assertAlmostEqual(result["recall"], 0.5)
        self.assertAlmostEqual(result["f1"], 0.5)
        self.assertAlmostEqual(result["iou"], 1/3)
        self.assertAlmostEqual(aggregate([result, result])["micro"]["f1"], 0.5)


if __name__ == "__main__":
    unittest.main()
