"""Feature geometry and region pooling checks, without downloading models."""
import unittest
import numpy as np
import torch
from PIL import Image
from oscd_anyup import cosine_map, normalized_image, region_pool


class AnyUpPipelineChecks(unittest.TestCase):
    def test_cosine_identity_and_positive_scale(self):
        x = torch.tensor([[[[1., 2.]], [[3., 4.]]]])
        torch.testing.assert_close(cosine_map(x, x * 7), torch.zeros(1, 1, 2), atol=1e-6, rtol=0)

    def test_opposite_features_have_maximum_distance(self):
        x = torch.ones(1, 4, 2, 2)
        torch.testing.assert_close(cosine_map(x, -x), torch.full((1, 2, 2), 2.))

    def test_pooling_ignores_outside_region(self):
        x = torch.tensor([[[[3., 100.]], [[4., -500.]]]])
        mask = np.array([[True, False]])
        torch.testing.assert_close(region_pool(x, mask), torch.tensor([.6, .8]))
        changed = x.clone(); changed[:, :, :, 1] = 9999
        torch.testing.assert_close(region_pool(changed, mask), region_pool(x, mask))

    def test_invalid_geometry_and_empty_region_rejected(self):
        with self.assertRaises(ValueError):
            cosine_map(torch.ones(1, 2, 3, 3), torch.ones(1, 2, 4, 4))
        with self.assertRaises(ValueError):
            region_pool(torch.ones(1, 2, 3, 3), np.zeros((3, 3), bool))

    def test_guidance_preserves_native_grid_and_imagenet_normalization(self):
        image = Image.fromarray(np.zeros((7, 9, 3), dtype=np.uint8))
        x = normalized_image(image, 'cpu')
        self.assertEqual(tuple(x.shape), (1, 3, 7, 9))
        torch.testing.assert_close(x[0, :, 0, 0], -torch.tensor([.485, .456, .406]) / torch.tensor([.229, .224, .225]))


if __name__ == '__main__':
    unittest.main()
