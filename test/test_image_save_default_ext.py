import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from modules import images, shared


class TestImageSaveDefaultExtension(unittest.TestCase):
    def _check_saved_format(self, samples_format, expected_extension, expected_format, **kwargs):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            shared.opts.data,
            samples_format=samples_format,
            save_to_dirs=False,
            save_images_add_number=False,
            image_advanced=False,
        ):
            image = Image.new('RGB', (16, 16), 'white')
            filename, _, _ = images.save_image(image, path=directory, forced_filename='sample', **kwargs)

            with Image.open(filename) as saved:
                self.assertEqual(saved.format, expected_format)
            self.assertEqual(Path(filename), Path(directory) / f'sample.{expected_extension}')

    def test_omitted_extension_uses_current_samples_format(self):
        for extension, image_format in (('jpg', 'JPEG'), ('png', 'PNG')):
            with self.subTest(samples_format=extension):
                self._check_saved_format(extension, extension, image_format)

    def test_explicit_extension_overrides_samples_format(self):
        self._check_saved_format('jpg', 'png', 'PNG', extension='png')


if __name__ == '__main__':
    unittest.main()
