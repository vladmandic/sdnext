import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from PIL import Image


class TestImageSaveJxl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import_module('pillow_jxl')
        except ImportError as exc:
            raise unittest.SkipTest('pillow-jxl-plugin is unavailable') from exc

    def _assert_roundtrip(self, quality, lossless):
        from modules import shared
        from modules.image.save import save_image_to_file

        source = Image.new('RGB', (16, 16), (10, 20, 30))
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'roundtrip.jxl'
            with patch.dict(shared.opts.data, image_advanced=False, image_quality=quality, image_lossless=lossless, image_compression=5):
                save_image_to_file(source, path, 'JXL')
            with Image.open(path) as saved:
                saved.load()
                self.assertEqual(saved.format, 'JXL')
                self.assertEqual(saved.size, source.size)

    def test_quality_100_with_lossless_off(self):
        self._assert_roundtrip(100, False)

    def test_quality_99_with_lossless_off(self):
        self._assert_roundtrip(99, False)

    def test_quality_100_with_lossless_on(self):
        self._assert_roundtrip(100, True)


if __name__ == '__main__':
    unittest.main()
