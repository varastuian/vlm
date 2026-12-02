"""Check exclusions preserve date transitions and cannot hide errors in metrics."""

import unittest
import numpy as np

from oscd_baseline import counts, metrics
from oscd_nuisance_filter import apply_exclusion, persistent_masks, removal_counts


class ExclusionChecks(unittest.TestCase):
    def test_persistent_classes_and_transitions(self):
        # Order: blue, green, red, NIR, SWIR1, SWIR2.
        water = [0.06, 0.07, 0.04, 0.025, 0.01, 0.008]
        vegetation = [0.04, 0.07, 0.03, 0.30, 0.15, 0.10]
        built = [0.12, 0.15, 0.16, 0.18, 0.25, 0.20]
        before = np.array([[water, vegetation, water, vegetation, built, built]], dtype=np.float32)
        after = np.array([[water, vegetation, built, built, vegetation, water]], dtype=np.float32)
        valid = np.ones((1, 6), dtype=bool)
        w, v, _ = persistent_masks(before, after, valid)
        np.testing.assert_array_equal(w, [[True, False, False, False, False, False]])
        np.testing.assert_array_equal(v, [[False, True, False, False, False, False]])
        filtered = apply_exclusion(valid, valid, w | v, min_pixels=1)
        np.testing.assert_array_equal(filtered, [[False, False, True, True, True, True]])

    def test_invalid_pixels_are_not_classified(self):
        image = np.zeros((3, 3, 6), dtype=np.float32)
        image[1, 1] = np.nan
        valid = np.ones((3, 3), dtype=bool); valid[1, 1] = False
        w, v, _ = persistent_masks(image, image, valid)
        self.assertFalse(w[1, 1]); self.assertFalse(v[1, 1])
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            persistent_masks(image, image, np.ones_like(valid))

    def test_removed_true_changes_become_false_negatives(self):
        original = np.ones((2, 3), dtype=bool)
        truth = np.array([[True, True, False], [False, False, False]])
        valid = np.ones_like(original)
        exclusion = np.array([[True, False, True], [False, False, False]])
        filtered = apply_exclusion(original, valid, exclusion, min_pixels=1)
        before, after = counts(original, truth, valid), counts(filtered, truth, valid)
        self.assertEqual(after["fn"], before["fn"] + 1)
        self.assertEqual(after["fp"], before["fp"] - 1)
        self.assertEqual(metrics(after)["valid_pixels"], metrics(before)["valid_pixels"])
        self.assertEqual(removal_counts(original, filtered, truth, valid),
                         {"removed_prediction_pixels": 2, "removed_true_positive_pixels": 1, "removed_false_positive_pixels": 1})

    def test_component_cleanup_never_adds_detections(self):
        original = np.zeros((8, 8), dtype=bool); original[1, 1] = True; original[4:6, 4:6] = True
        valid = np.ones_like(original)
        filtered = apply_exclusion(original, valid, np.zeros_like(original))
        self.assertEqual(int(filtered.sum()), 4)
        self.assertFalse((filtered & ~original).any())


if __name__ == "__main__":
    unittest.main()
