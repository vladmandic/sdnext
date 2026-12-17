#!/usr/bin/env python
"""
Offline unit tests for image grid layout and tiling (modules/image/grid.py).

Checks that an explicit rows/cols from the caller (XYZ grid, prompt matrix) is not mixed
with the "Grid max rows/columns count" settings, while the batch grid still uses them.
Checks RGB pixel identity after splitting and recombining tiles.

No running server required. Tests core logic with synthetic inputs.

Usage:
    python test/test-image-grid.py
"""

import os
import sys
import runpy
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, script_dir)
os.chdir(script_dir)

PRELOADED = (np, ImageDraw, ImageFont)  # imported before sys.modules is patched, so native modules are not loaded twice


def load_grid(n_rows=-1, n_cols=-1):
    opts = SimpleNamespace(n_rows=n_rows, n_cols=n_cols, grid_background='white', font='', font_color='black')
    callbacks = MagicMock()
    callbacks.ImageGridLoopParams = lambda imgs, cols, rows: SimpleNamespace(imgs=imgs, cols=cols, rows=rows)
    stubs = {
        'modules.shared': SimpleNamespace(opts=opts),
        'modules.script_callbacks': callbacks,
        'modules.logger': MagicMock(),
        'modules.paths': SimpleNamespace(script_path=script_dir),
    }
    with patch.dict(sys.modules, stubs):
        return runpy.run_path(os.path.join(script_dir, 'modules', 'image', 'grid.py'))


class TestImageGridSettings(unittest.TestCase):
    def test_explicit_rows_ignores_n_cols_setting(self):
        grid = load_grid(n_cols=2)
        cells = [Image.new('RGB', (64, 64)) for _ in range(8)]
        im = grid['image_grid'](cells, rows=2)
        self.assertIsNotNone(im)
        self.assertEqual(im.size, (256, 128))
        label = grid['GridAnnotation']
        x = [[label(i)] for i in range(4)]
        y = [[label(i)] for i in range(2)]
        self.assertIsNotNone(grid['draw_grid_annotations'](im, 64, 64, x, y))

    def test_explicit_rows_ignores_zero_n_cols_setting(self):
        grid = load_grid(n_cols=0)
        cells = [Image.new('RGB', (64, 64)) for _ in range(8)]
        self.assertEqual(grid['get_grid_size'](cells, rows=2), (2, 4))

    def test_explicit_cols_ignores_n_rows_setting(self):
        cells = [Image.new('RGB', (8, 8)) for _ in range(8)]
        self.assertEqual(load_grid(n_rows=1)['get_grid_size'](cells, cols=4), (2, 4))
        self.assertEqual(load_grid(n_rows=0)['get_grid_size'](cells, cols=4), (2, 4))

    def test_explicit_single_row(self):
        cells = [Image.new('RGB', (8, 8)) for _ in range(3)]
        self.assertEqual(load_grid(n_cols=2)['get_grid_size'](cells, rows=1), (1, 3))

    def test_settings_used_without_rows_and_cols(self):
        cells = [Image.new('RGB', (8, 8)) for _ in range(8)]
        self.assertEqual(load_grid(n_cols=0)['get_grid_size'](cells), (0, 0))
        self.assertEqual(load_grid(n_cols=2)['get_grid_size'](cells), (4, 2))
        self.assertEqual(load_grid(n_cols=4)['get_grid_size'](cells), (2, 4))


class TestImageGridTiling(unittest.TestCase):
    def test_split_and_combine_preserve_rgb_pixels(self):
        grid = load_grid()
        rng = np.random.default_rng(7)
        for width, height in ((500, 700), (700, 500), (500, 501), (448, 447), (64, 700), (700, 63), (1024, 768)):
            with self.subTest(width=width, height=height):
                pixels = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
                tiles = grid['split_grid'](Image.fromarray(pixels), tile_w=512, tile_h=512, overlap=64)
                result = grid['combine_grid'](tiles)
                self.assertEqual(result.mode, 'RGB')
                np.testing.assert_array_equal(np.asarray(result), pixels)


if __name__ == '__main__':
    unittest.main()
