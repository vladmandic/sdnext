import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from modules import images, shared


class TestImageSaveExtension(unittest.TestCase):
    def _save_image(self, extension):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            shared.opts.data,
            save_to_dirs=False,
            save_images_add_number=False,
            image_max_depth=False,
            image_max_hdr=False,
        ):
            image = Image.new('RGB', (16, 16), 'white')
            filename, _, _ = images.save_image(image, path=directory, extension=extension, forced_filename='sample')

            self.assertEqual(filename, str(Path(directory) / f'sample{extension}'))
            return Path(filename).read_bytes()

    def test_uppercase_png(self):
        self.assertEqual(self._save_image('.PNG')[:8], b'\x89PNG\r\n\x1a\n')

    def test_uppercase_webp(self):
        header = self._save_image('.WEBP')[:12]
        self.assertEqual((header[:4], header[8:12]), (b'RIFF', b'WEBP'))

    def test_uppercase_tiff(self):
        self.assertIn(self._save_image('.TIFF')[:4], (b'II*\x00', b'MM\x00*'))

    def test_lowercase_png(self):
        self.assertEqual(self._save_image('.png')[:8], b'\x89PNG\r\n\x1a\n')

    def test_unknown_extension(self):
        self.assertEqual(self._save_image('.unknown')[:3], b'\xff\xd8\xff')


if __name__ == '__main__':
    unittest.main()
