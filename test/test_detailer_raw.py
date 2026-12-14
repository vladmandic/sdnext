import os
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.detailer.detailer import _composite_raw, _raw_rgb


class TestDetailerRaw(unittest.TestCase):
    def test_raw_rgb_preserves_float_samples(self):
        raw = np.full((2, 3, 3), 0.375, dtype=np.float32)

        result = _raw_rgb(raw)

        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result, raw)

    def test_composite_raw_applies_cropped_overlay(self):
        base = np.full((4, 4, 3), 0.25, dtype=np.float32)
        patch = np.full((2, 2, 3), 0.75, dtype=np.float32)
        overlay = np.zeros((4, 4, 4), dtype=np.uint8)
        overlay[:, :, 3] = 255
        overlay[1:3, 1:3, 3] = 0

        result = _composite_raw(base, patch, (1, 1, 2, 2), Image.fromarray(overlay), Image.new('RGB', (4, 4)))

        expected = base.copy()
        expected[1:3, 1:3] = patch
        np.testing.assert_array_equal(result, expected)

    def test_composite_raw_resizes_cropped_sample(self):
        base = np.full((4, 4, 3), 0.25, dtype=np.float32)
        patch = np.full((4, 4, 3), 0.75, dtype=np.float32)
        overlay = np.zeros((4, 4, 4), dtype=np.uint8)
        overlay[:, :, 3] = 255
        overlay[1:3, 1:3, 3] = 0

        result = _composite_raw(base, patch, (1, 1, 2, 2), Image.fromarray(overlay), Image.new('RGB', (4, 4)))

        expected = base.copy()
        expected[1:3, 1:3] = 0.75
        np.testing.assert_allclose(result, expected, atol=1e-7)

    def test_composite_raw_blends_soft_mask(self):
        base = np.full((2, 2, 3), 0.25, dtype=np.float32)
        patch = np.full((2, 2, 3), 0.75, dtype=np.float32)
        overlay = np.zeros((2, 2, 4), dtype=np.uint8)
        overlay[:, :, 3] = 128

        result = _composite_raw(base, patch, None, Image.fromarray(overlay), Image.new('RGB', (2, 2)))

        alpha = 128 / 255.0
        expected = patch * (1.0 - alpha) + base * alpha
        np.testing.assert_allclose(result, expected, atol=1e-7)


if __name__ == '__main__':
    unittest.main()
