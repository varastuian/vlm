"""Geometry and interpretation checks without relying on semantic ground truth."""

import unittest
import numpy as np

from oscd_remoteclip import crop_array, crop_geometry, extract_regions, interpretation, normalize, rank_classes, stable_preprocess_description, PROMPTS


class RemoteClipChecks(unittest.TestCase):
    def test_regions_preserve_every_source_pixel(self):
        mask = np.zeros((12, 15), dtype=bool)
        mask[1:4, 1:4] = True; mask[8:10, 11:15] = True
        labels, regions = extract_regions(mask)
        self.assertEqual(len(regions), 2)
        self.assertEqual(sum(r["area_pixels"] for r in regions), int(mask.sum()))
        np.testing.assert_array_equal(labels > 0, mask)

    def test_square_context_retains_border_and_full_region(self):
        image = np.ones((20, 40, 3), dtype=np.float32)
        mask = np.zeros((20, 40), dtype=bool); mask[:5, :6] = True
        geometry = crop_geometry([0, 0, 6, 5], 20, 40)
        crop = crop_array(image, geometry)
        target = crop_array(mask, geometry, is_mask=True)
        self.assertEqual(crop.shape, (32, 32, 3))
        self.assertEqual(target.shape, (32, 32))
        self.assertEqual(int(target.sum()), 30)
        np.testing.assert_array_equal(crop, 1)
        # A region wider than the image height must still remain completely visible.
        mask[:] = True
        geometry = crop_geometry([0, 0, 40, 20], 20, 40)
        target = crop_array(mask, geometry, is_mask=True)
        self.assertEqual(int(target.sum()), 800)
        self.assertEqual(target.shape[0], target.shape[1])
        # Ordinary border regions should use real neighboring pixels, not padding.
        geometry = crop_geometry([0, 0, 4, 4], 100, 100)
        self.assertEqual(geometry["requested_xyxy"], [0, 0, 32, 32])
        self.assertEqual(geometry["requested_xyxy"], geometry["clipped_xyxy"])

    def test_cosine_ranking_and_margin_are_not_softmax(self):
        scores = np.array([0.30, 0.29, 0.20, 0.10, 0.05, 0.04, 0.03])
        rank = rank_classes(scores)
        self.assertEqual(rank["label"], list(PROMPTS)[0])
        self.assertAlmostEqual(rank["margin"], 0.01)
        self.assertAlmostEqual(rank["top_three"][0]["cosine_similarity"], 0.30)
        with self.assertRaises(ValueError):
            rank_classes(np.array([np.nan] * len(PROMPTS)))

    def test_same_class_never_establishes_no_change(self):
        b = {"label": "built_up", "margin": 0.1}
        result, ambiguous = interpretation(b, b, 0.0, 0.0, 0.2)
        self.assertEqual(result, "same_context_label_change_unresolved")
        self.assertNotEqual(result, "no_change")

    def test_growth_hypothesis_requires_semantic_and_spectral_support(self):
        b = {"label": "vegetation", "margin": 0.1}
        a = {"label": "built_up", "margin": 0.1}
        self.assertEqual(interpretation(b, a, -0.2, 0.1, 0.2)[0], "possible_built_up_gain")
        self.assertEqual(interpretation(b, a, 0.0, 0.0, 0.2)[0], "context_transition_unconfirmed")
        self.assertEqual(interpretation(b, a, -0.2, 0.1, 0.001)[0], "context_transition_requires_review")
        self.assertEqual(interpretation(b, {"label": "built_up", "margin": 0.001}, -0.2, 0.1, 0.2)[0],
                         "context_transition_requires_review")

    def test_normalization_handles_zero_and_unit_vectors(self):
        array = normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
        np.testing.assert_allclose(array, [[0.6, 0.8], [0, 0]])

    def test_cache_description_ignores_addresses_but_retains_transform_settings(self):
        first = "Resize(224), <function convert_rgb at 0x123ABC>, Normalize(mean=(0.1, 0.2, 0.3))"
        second = first.replace("0x123ABC", "0x99def")
        self.assertEqual(stable_preprocess_description(first), stable_preprocess_description(second))
        self.assertNotEqual(stable_preprocess_description(first), stable_preprocess_description(second.replace("224", "256")))


if __name__ == "__main__":
    unittest.main()
