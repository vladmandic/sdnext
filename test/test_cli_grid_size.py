"""Check cell bounds in cli/image-grid.py before the final JPEG encoding."""

from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

from PIL import Image


CLI = Path(__file__).resolve().parents[1] / 'cli'
with patch.object(sys, 'path', [str(CLI), *sys.path]):
    grid = runpy.run_path(str(CLI / 'image-grid.py'))['grid']


class TestImageGridSize(unittest.TestCase):
    def test_fixed_size_keeps_the_border_inside_each_cell(self):
        for horizontal in (True, False):
            with self.subTest(horizontal=horizontal):
                cells = [Image.new('RGB', (10, 10), color) for color in ('red', 'green', 'blue')]
                size = (42, 14) if horizontal else (14, 42)
                result = grid(cells, width=size[0], height=size[1], border=4, horizontal=horizontal, vertical=not horizontal)
                self.assertEqual(result.size, size)
                self.assertEqual(result.getbbox(), (2, 2, size[0] - 2, size[1] - 2))
                self.assertEqual(result.getpixel((size[0] - 3, size[1] - 3)), (0, 0, 255))

    def test_non_divisible_width_does_not_crop_the_last_image(self):
        cells = [Image.new('RGB', (10, 10), 'white') for _ in range(3)]
        result = grid(cells, width=29, horizontal=True)
        self.assertEqual(result.size, (29, 10))
        self.assertEqual(result.getbbox(), (0, 0, 27, 9))

    def test_border_must_leave_room_for_the_image(self):
        with self.assertRaisesRegex(ValueError, 'border'):
            grid([Image.new('RGB', (10, 10))], width=4, border=4)
