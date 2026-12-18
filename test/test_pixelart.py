import unittest
from unittest.mock import patch

import torch
from PIL import Image

from modules import devices
from modules.postprocess.pixelart import edge_detect_for_pixelart, img_to_pixelart
from modules.scripts_postprocessing import PostprocessedImage
from scripts.postprocessing_pixelart import ScriptPixelArt


def make_image(size):
    width, height = size
    pixels = bytes(value % 256 for value in range(width * height * 3))
    return Image.frombytes("RGB", size, pixels)


def run_postprocessing(image, block_size, edge_block_size):
    pp = PostprocessedImage(image)
    ScriptPixelArt().process(
        pp,
        pixelart_enabled=True,
        pixelart_use_edge_detection=True,
        pixelart_block_size=block_size,
        pixelart_edge_block_size=edge_block_size,
        pixelart_image_weight=1.0,
        pixelart_sharpen_amount=0.1,
    )
    return pp.image


class TestPixelArt(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(devices, "device", devices.cpu))

    def _run_oversized(self, operation, *args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except RuntimeError as error:
            self.fail(f"{operation.__name__} raised with an oversized block: {error}")

    def _assert_main_block(self, size, fitting_block, cropped_size):
        image = make_image(size)
        actual, = self._run_oversized(img_to_pixelart, image, block_size=64)
        expected, = img_to_pixelart(image, block_size=fitting_block)
        self.assertEqual(actual.size, cropped_size)
        self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_oversized_main_block_on_rectangle(self):
        for size, cropped_size in (((30, 70), (30, 60)), ((70, 30), (60, 30))):
            with self.subTest(size=size):
                self._assert_main_block(size, 30, cropped_size)

    def test_oversized_edge_block(self):
        for (width, height), fitting_block in (((50, 50), 50), ((30, 70), 30), ((70, 30), 30)):
            with self.subTest(width=width, height=height):
                image = make_image((width, height))
                actual = self._run_oversized(edge_detect_for_pixelart, image, block_size=64)
                expected = edge_detect_for_pixelart(image, block_size=fitting_block)
                self.assertEqual(actual.shape, (1, height, width, 3))
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_oversized_edge_block_on_solid_image(self):
        color = (255, 0, 255)
        image = Image.new("RGB", (30, 70), color)
        actual = self._run_oversized(edge_detect_for_pixelart, image, block_size=64)
        expected = torch.tensor(color, dtype=torch.float32).expand(1, 70, 30, 3)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_postprocessing_clamps_both_blocks(self):
        image = make_image((30, 70))
        actual = self._run_oversized(run_postprocessing, image, 64, 64)
        expected = run_postprocessing(image, 30, 30)
        self.assertEqual(actual.size, (30, 60))
        self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_postprocessing_preserves_fitting_main_block_crop(self):
        image = make_image((30, 70))
        actual = self._run_oversized(run_postprocessing, image, 8, 64)
        expected = run_postprocessing(image, 8, 30)
        self.assertEqual(actual.size, (24, 64))
        self.assertEqual(actual.tobytes(), expected.tobytes())


if __name__ == "__main__":
    unittest.main()
