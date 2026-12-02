"""Check pooling math and conservative evidence interpretation independently."""

import unittest
import numpy as np
import torch
from open_clip.modified_resnet import AttentionPool2d

from oscd_remoteclip_refine import region_attention_pool, supported_surface, transition, surface_fractions


class FocusedInterpretationChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(2)
        self.pool = AttentionPool2d(7, 64, 4, 32).eval()
        self.features = torch.randn(2, 64, 7, 7)

    def test_full_mask_matches_pretrained_global_pooling(self):
        mask = torch.ones(2, 1, 7, 7)
        with torch.inference_mode():
            original = self.pool(self.features)
            focused = region_attention_pool(self.features, mask, self.pool)
        torch.testing.assert_close(original, focused, atol=1e-6, rtol=1e-5)

    def test_outside_feature_cells_cannot_contribute(self):
        mask = torch.zeros(2, 1, 7, 7); mask[:, :, 2:5, 2:5] = 1
        modified = self.features.clone()
        modified += (1 - mask) * 100
        with torch.inference_mode():
            first = region_attention_pool(self.features, mask, self.pool)
            second = region_attention_pool(modified, mask, self.pool)
        torch.testing.assert_close(first, second, atol=1e-6, rtol=1e-5)

    def test_empty_or_invalid_masks_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "no support"):
            region_attention_pool(self.features, torch.zeros(2, 1, 7, 7), self.pool)
        with self.assertRaisesRegex(ValueError, "between zero and one"):
            region_attention_pool(self.features, torch.full((2, 1, 7, 7), 1.5), self.pool)

    def test_unsupported_water_is_not_relabelled_as_buildings(self):
        result = supported_surface({"label": "water", "margin": 0.5},
                                   {"water_fraction": 0.01, "vegetation_fraction": 0.01})
        self.assertEqual(result["label"], "land_surface_unresolved")
        self.assertEqual(result["status"], "unresolved")

    def test_region_indices_can_override_context_water(self):
        result = supported_surface({"label": "water", "margin": 0.5},
                                   {"water_fraction": 0.01, "vegetation_fraction": 0.9})
        self.assertEqual(result["label"], "vegetation")
        self.assertEqual(result["basis"], "strong_region_index_support")
        self.assertEqual(result["status"], "index_hypothesis")

    def test_transitions_preserve_unknown_land_type(self):
        self.assertEqual(transition({"label": "water"}, {"label": "land_surface_unresolved"}), "possible_water_to_land")
        self.assertEqual(transition({"label": "land_surface_unresolved"}, {"label": "land_surface_unresolved"}),
                         "within_class_change_unresolved")
        self.assertNotIn("built_up", transition({"label": "water"}, {"label": "land_surface_unresolved"}))

    def test_surface_statistics_use_only_region_pixels(self):
        image = np.zeros((6, 6, 6), dtype=np.float32)
        image[:] = [0.06, 0.07, 0.04, 0.025, 0.01, 0.008]  # surrounding water
        image[2:4, 2:4] = [0.12, 0.15, 0.16, 0.18, 0.25, 0.20]  # target non-water land
        labels = np.zeros((6, 6), dtype=int); labels[2:4, 2:4] = 1
        stats = surface_fractions(image, labels, 1)[0]
        self.assertEqual(stats["water_fraction"], 0)
        self.assertEqual(stats["vegetation_fraction"], 0)
        self.assertEqual(stats["nonwater_nonvegetated_fraction"], 1)


if __name__ == "__main__":
    unittest.main()
