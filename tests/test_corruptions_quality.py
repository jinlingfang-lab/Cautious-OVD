"""Unit tests for high-resolution corruptions and no-reference quality features."""

import unittest

import torch

from src.corruptions import CORRUPTIONS, corrupt
from src.quality import QUALITY_FEATURE_NAMES, extract_quality_features


class TestCorruptionsAndQuality(unittest.TestCase):
    def test_all_corruptions_bounded_and_deterministic(self):
        for h, w in ((64, 64), (180, 320)):
            x = torch.rand((2, 3, h, w), dtype=torch.float32)
            for name in CORRUPTIONS:
                out_a = corrupt(x, name, severity=3, seed=123)
                out_b = corrupt(x, name, severity=3, seed=123)
                self.assertEqual(out_a.shape, x.shape)
                self.assertTrue(torch.all(out_a >= 0.0) and torch.all(out_a <= 1.0))
                self.assertTrue(torch.allclose(out_a, out_b))

    def test_quality_features_directional_sensitivity(self):
        yy = torch.linspace(0.0, 1.0, 180).view(1, 1, 180, 1)
        xx = torch.linspace(0.0, 1.0, 320).view(1, 1, 1, 320)
        checker = ((torch.sin(xx * 40.0) * torch.cos(yy * 40.0)) * 0.4 + 0.5).clamp(0.0, 1.0)
        clean = checker.repeat(1, 3, 1, 1)

        q_clean = extract_quality_features(clean[0])
        self.assertEqual(q_clean.shape, (len(QUALITY_FEATURE_NAMES),))

        q_blur = extract_quality_features(corrupt(clean, "defocus_blur", severity=5, seed=1)[0])
        q_dark = extract_quality_features(corrupt(clean, "low_light", severity=5, seed=1)[0])
        q_noisy = extract_quality_features(corrupt(clean, "gaussian_noise", severity=5, seed=1)[0])

        # Index 0: laplacian_var drops under defocus blur
        self.assertLess(q_blur[0], q_clean[0])
        # Index 1: luminance_mean drops under low_light
        self.assertLess(q_dark[1], q_clean[1])
        # Index 5: highfreq_noise rises under gaussian_noise
        self.assertGreater(q_noisy[5], q_clean[5])


if __name__ == "__main__":
    unittest.main()
