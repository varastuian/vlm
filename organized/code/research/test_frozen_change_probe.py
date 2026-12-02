"""Numerical checks for the small diagnostic probe; no model or data downloads."""
import unittest
import numpy as np
from scipy.special import expit
from probe_frozen_change_features import auc, classification, fit_probe


class ProbeChecks(unittest.TestCase):
    def test_separable_signal_with_constant_column(self):
        x = np.array([[-3., 7.], [-2., 7.], [2., 7.], [3., 7.]])
        y = np.array([0, 0, 1, 1])
        mean, std, theta = fit_probe(x, y)
        p = expit(((x - mean) / std) @ theta[:-1] + theta[-1])
        np.testing.assert_array_equal(p >= .5, y.astype(bool))
        self.assertTrue(np.isfinite(p).all())

    def test_one_class_fit_is_rejected(self):
        with self.assertRaises(ValueError):
            fit_probe(np.array([[1.], [2.]]), np.array([1, 1]))

    def test_confusions_and_single_class_metrics(self):
        result = classification(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
        self.assertEqual([result[k] for k in ['tp', 'tn', 'fp', 'fn']], [1, 1, 1, 1])
        self.assertEqual(result['accuracy'], .5)
        self.assertIsNone(classification(np.array([1]), np.array([0]))['vegetation_color_rejection'])

    def test_auc_accounts_for_ties_and_reversed_scores(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(auc(y, np.array([0., 1., 2., 3.])), 1.)
        self.assertEqual(auc(y, np.array([3., 2., 1., 0.])), 0.)
        self.assertEqual(auc(y, np.ones(4)), .5)
        self.assertIsNone(auc(np.ones(4), np.arange(4)))


if __name__ == '__main__':
    unittest.main()
