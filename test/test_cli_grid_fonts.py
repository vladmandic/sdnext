"""Offline font regression tests for cli/image-grid.py and cli/api-grid.py."""

import importlib
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageFont

CLI = Path(__file__).resolve().parents[1] / 'cli'
CELL_SIZE = (96, 64)
COLORS = ((16, 32, 96), (16, 96, 32), (96, 32, 16))
LABELS = ['first', 'second', 'third']
TRUETYPE = ImageFont.truetype


def missing_system_font(font, *args, **kwargs):
    if font == 'DejaVuSansMono':
        raise OSError('cannot open resource')
    # Pillow uses truetype with the bundled font bytes inside load_default.
    return TRUETYPE(font, *args, **kwargs)


class TestCliGridFonts(unittest.TestCase):
    def read_saved_grid(self, name, save):
        with TemporaryDirectory() as folder:
            output = Path(folder) / name
            try:
                save(output)
            except OSError as error:
                self.fail(f'Grid write failed ({error})')
            self.assertTrue(output.is_file(), f'Expected a grid at {output}')
            with Image.open(output) as image:
                return image.copy()

    def image_grid(self, *options):
        script = str(CLI / 'image-grid.py')

        def save(output):
            inputs = output.parent / 'inputs'
            inputs.mkdir()
            for name, color in zip(LABELS, COLORS):
                Image.new('RGB', CELL_SIZE, color).save(inputs / f'{name}.png')
            args = [script, *options, str(output), str(inputs)]
            with patch.object(sys, 'path', [str(CLI), *sys.path]), patch.object(sys, 'argv', args):
                runpy.run_path(script, run_name='__main__')

        return self.read_saved_grid('image-grid.jpg', save)

    def api_merge(self, horizontal, labels):
        with patch.object(sys, 'path', [str(CLI), *sys.path]):
            api_grid = importlib.import_module('api-grid')
        cells = [Image.new('RGB', CELL_SIZE, color) for color in COLORS]
        return self.read_saved_grid('api-merge.png', lambda output: api_grid.merge(cells, horizontal, labels).save(output))

    def assert_labels_drawn(self, image):
        self.assertGreater(image.getchannel('R').getextrema()[1], 180)

    def check_label_fonts(self, build_grid, size):
        available_font = ImageFont.load_default_imagefont()
        with patch.object(ImageFont, 'truetype', return_value=available_font) as preferred, patch.object(ImageFont, 'load_default', wraps=ImageFont.load_default) as fallback:
            self.assert_labels_drawn(build_grid())
        preferred.assert_called_once_with('DejaVuSansMono', size)
        fallback.assert_not_called()
        self.assert_labels_drawn(self.grid_with_fallback(build_grid, size))

    def grid_with_fallback(self, build_grid, size):
        with patch.object(ImageFont, 'truetype', side_effect=missing_system_font), patch.object(ImageFont, 'load_default', wraps=ImageFont.load_default) as fallback:
            image = build_grid()
        fallback.assert_called_once_with(size=size)
        return image

    def test_image_grid_without_labels_skips_fonts_in_all_layouts(self):
        layouts = [((), (288, 64)), (('--horizontal',), (288, 64)), (('--vertical',), (96, 192)), (('--square',), (192, 128))]
        for options, size in layouts:
            with self.subTest(options=options), patch.object(ImageFont, 'truetype', side_effect=OSError('cannot open resource')) as truetype:
                self.assertEqual(self.image_grid('--nolabels', *options).size, size)
                truetype.assert_not_called()

    def test_image_grid_uses_preferred_font_or_falls_back_at_requested_size(self):
        self.check_label_fonts(lambda: self.image_grid('--font', '16'), 16)

    def test_image_grid_minimum_automatic_font_size(self):
        # Three 20-pixel cells would give round(20 / 40) == 0.
        image = self.grid_with_fallback(lambda: self.image_grid('--width', '60'), 1)
        self.assertEqual(image.size, (60, 64))

    def test_api_merge_skips_fonts_without_matching_labels(self):
        layouts = [(True, None, (288, 64)), (True, [], (288, 64)), (False, ['first'], (96, 192))]
        for horizontal, labels, size in layouts:
            with self.subTest(horizontal=horizontal, labels=labels), patch.object(ImageFont, 'truetype', side_effect=OSError('cannot open resource')) as truetype:
                image = self.api_merge(horizontal, labels)
                self.assertEqual(image.size, size)
                self.assertEqual(image.getpixel((48, 32)), COLORS[0])
                truetype.assert_not_called()

    def test_api_merge_uses_preferred_font_or_falls_back_for_labels(self):
        self.check_label_fonts(lambda: self.api_merge(horizontal=True, labels=LABELS), 32)


if __name__ == '__main__':
    unittest.main()
