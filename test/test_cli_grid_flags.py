"""Offline tests for the true/false options of cli/api-grid.py."""

import base64
import io
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image, ImageFont

SCRIPT = str(Path(__file__).resolve().parents[1] / 'cli' / 'api-grid.py')


class TestCliGridFlags(unittest.TestCase):
    def run_grid(self, *options):
        """Return the names of the files written for a single generated image."""
        buffer = io.BytesIO()
        Image.new('RGB', (96, 64)).save(buffer, format='JPEG')
        result = {'images': [base64.b64encode(buffer.getvalue()).decode()], 'info': ''}
        response = SimpleNamespace(status_code=200, json=lambda: result)
        with TemporaryDirectory() as folder:
            args = [SCRIPT, '--folder', folder, '--name', 'test', *options]
            with patch.object(sys, 'argv', args), patch('requests.post', return_value=response):
                runpy.run_path(SCRIPT, run_name='__main__')
            return sorted(path.name for path in Path(folder).iterdir())

    def test_defaults(self):
        self.assertEqual(self.run_grid(), ['test.jpg'])

    def test_grid(self):
        self.assertEqual(self.run_grid('--grid', 'True'), ['test.jpg'])
        self.assertEqual(self.run_grid('--grid', 'False'), [])

    def test_image(self):
        self.assertEqual(self.run_grid('--image', 'true'), ['test-0-0.jpg', 'test.jpg'])
        self.assertEqual(self.run_grid('--image', 'false'), ['test.jpg'])

    def test_labels(self):
        with patch.object(ImageFont, 'truetype', return_value=ImageFont.load_default_imagefont()) as font:
            self.run_grid('--labels', 'True')
            font.assert_called_once()
            font.reset_mock()
            self.run_grid('--labels', 'False')
            font.assert_not_called()


if __name__ == '__main__':
    unittest.main()
