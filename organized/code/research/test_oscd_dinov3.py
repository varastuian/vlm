"""Step 3 geometry, access, and mask checks; no pretrained weights required."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import oscd_dinov3 as dino


class DinoIntegrationChecks(unittest.TestCase):
    def test_missing_checkpoint_fails_without_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "No DINOv3 predictions"):
                dino.check_model_files(Path(directory))

    def test_different_model_architecture_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.safetensors").write_bytes(b"test placeholder, never loaded")
            (root / "config.json").write_text(json.dumps({"model_type": "dinov2", "patch_size": 14, "hidden_size": 384}))
            with self.assertRaisesRegex(ValueError, "refusing another architecture"):
                dino.check_model_files(root)

    def test_small_and_base_architectures_are_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.safetensors").write_bytes(b"placeholder, file loading is tested separately")
            for hidden, heads, intermediate in ((384, 6, 1536), (768, 12, 3072)):
                config = {"model_type": "dinov3_vit", "patch_size": 16, "num_register_tokens": 4,
                          "hidden_size": hidden, "num_attention_heads": heads,
                          "intermediate_size": intermediate, "num_channels": 3, "num_hidden_layers": 12}
                (root / "config.json").write_text(json.dumps(config))
                self.assertEqual(dino.check_model_files(root)["hidden_size"], hidden)

    def test_whole_location_split_and_test_exclusion(self):
        split = {"train": [f"train{i}" for i in range(11)], "validation": [f"val{i}" for i in range(3)],
                 "test": [f"test{i}" for i in range(10)]}
        inventory = [{"city": city, "official_split": "train"} for city in split["train"] + split["validation"]]
        inventory += [{"city": city, "official_split": "test"} for city in split["test"]]
        self.assertEqual(len(dino.development_records(inventory, split)), 14)
        inventory[0]["official_split"] = "test"
        with self.assertRaisesRegex(ValueError, "not permitted"):
            dino.development_records(inventory, split)
        split["validation"][0] = split["test"][0]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            dino.development_records(inventory, split)

    def test_tile_coverage_padding_and_blending(self):
        for h, w in ((17, 21), (128, 128), (135, 291), (301, 97)):
            before = np.zeros((h, w, 3), dtype=np.float32)
            with patch.object(dino, "patch_cosine", return_value=np.full((128, 128), 0.25, dtype=np.float32)):
                score, tiles = dino.tiled_score(None, before, before, "cpu")
            self.assertEqual(score.shape, (h, w))
            self.assertGreater(tiles, 0)
            np.testing.assert_allclose(score, 0.25, atol=1e-6)
        with self.assertRaises(ValueError):
            dino.starts(200, 128, 129)

    def test_fused_gate_cannot_add_baseline_pixels_or_invalid_pixels(self):
        valid = np.ones((8, 8), dtype=bool)
        valid[0] = False
        baseline = np.zeros_like(valid); baseline[2:6, 2:6] = True
        score = np.ones_like(valid, dtype=np.float32)
        fused = dino.change_mask("irmad_indices_dinov3", score, valid, baseline, 0.1)
        self.assertTrue(np.array_equal(fused, baseline))
        self.assertFalse((fused & ~valid).any())
        self.assertFalse((fused & ~baseline).any())
        self.assertFalse(dino.change_mask("dinov3", score, valid, baseline, 1.1).any())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch installation pending")
    def test_tensor_normalization_and_cls_register_exclusion(self):
        import torch
        from types import SimpleNamespace

        class FakeBackbone:
            config = SimpleNamespace(patch_size=16, num_register_tokens=4)
            def __init__(self):
                self.calls = 0
            def __call__(self, pixel_values):
                # Assert inference mode and create orthogonal patch embeddings.
                assert not torch.is_grad_enabled()
                assert pixel_values.shape == (1, 3, 256, 256)
                states = torch.full((1, 261, 2), 999.0, device=pixel_values.device)
                states[:, 5:] = 0
                states[:, 5:, self.calls % 2] = 1
                self.calls += 1
                return SimpleNamespace(last_hidden_state=states)

        rgb = np.full((128, 128, 3), 0.15, dtype=np.float32)
        tensor = dino.rgb_tensor(rgb, 256, "cpu")
        expected = (torch.tensor([0.5, 0.5, 0.5]) - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
        torch.testing.assert_close(tensor[0, :, 0, 0], expected)
        score = dino.patch_cosine(FakeBackbone(), rgb, rgb, 256, 128, "cpu")
        np.testing.assert_allclose(score, 1, atol=1e-6)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                         "PyTorch / Transformers installation pending")
    def test_actual_dinov3_architecture_with_random_tiny_config(self):
        # Architecture/IO check only: these are explicitly random tiny weights,
        # never used to generate OSCD predictions or saved as pretrained weights.
        import torch
        from transformers import DINOv3ViTConfig, DINOv3ViTModel
        model = DINOv3ViTModel(DINOv3ViTConfig(hidden_size=48, intermediate_size=96,
                                             num_hidden_layers=1, num_attention_heads=3,
                                             num_register_tokens=4, patch_size=16))
        model = model.eval().requires_grad_(False)
        rgb = np.random.default_rng(0).uniform(0, 0.3, (32, 32, 3)).astype(np.float32)
        score = dino.patch_cosine(model, rgb, rgb, 32, 32, "cpu")
        self.assertEqual(score.shape, (32, 32))
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        np.testing.assert_allclose(score, 0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
