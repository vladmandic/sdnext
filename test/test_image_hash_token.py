import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image
from modules import shared
from modules.image.namegen import FilenameGenerator
from modules.image.save import save_image


class TestImageHashToken(unittest.TestCase):
    def test_rgba_token_and_rgb_control(self):
        rgb = Image.new('RGB', (8, 8), (20, 40, 60))
        rgba = Image.new('RGBA', (8, 8), (20, 40, 60, 120))
        self.assertEqual(FilenameGenerator(image=rgb).apply('[image_hash]'), '1cab9faf')
        self.assertRegex(FilenameGenerator(image=rgba).apply('[image_hash]'), r'^[0-9a-f]{8}$')

    def test_palette_token_and_alias(self):
        image = Image.new('P', (8, 8), 1)
        image.putpalette([0, 0, 0, 20, 40, 60])
        image.putpixel((0, 0), 0)
        image.info['transparency'] = 0
        tokens = FilenameGenerator(image=image).apply('[image_hash]-[hash]')
        self.assertRegex(tokens, r'^([0-9a-f]{8})-\1$')
        del image.info['transparency']
        self.assertNotEqual(FilenameGenerator(image=image).apply('[image_hash]'), tokens[:8])

    def test_numeric_modes_keep_distinct_values(self):
        for mode in ('I;16', 'I;16B', 'I', 'F'):
            with self.subTest(mode=mode):
                first = Image.new(mode, (8, 8), 1000)
                second = Image.new(mode, (8, 8), 1001)
                first_hash = FilenameGenerator(image=first).apply('[image_hash]')
                second_hash = FilenameGenerator(image=second).apply('[image_hash]')
                self.assertNotEqual(first_hash, second_hash)
                self.assertRegex(first_hash, r'^[0-9a-f]{8}$')
                self.assertRegex(second_hash, r'^[0-9a-f]{8}$')

    def test_rgba_save_uses_hash_in_png_filename(self):
        image = Image.new('RGBA', (8, 8), (20, 40, 60, 120))
        with TemporaryDirectory() as directory, patch.dict(
            shared.opts.data, samples_filename_pattern='[image_hash]-sample', save_to_dirs=False,
            save_images_add_number=False, save_txt=False, image_advanced=False,
        ):
            filename, _, _ = save_image(image, path=directory, extension='png')
            saved = Path(filename)
            self.assertTrue(saved.is_file())
            self.assertRegex(saved.name, r'^[0-9a-f]{8}-sample\.png$')
            with Image.open(saved) as written:
                self.assertEqual(written.mode, 'RGBA')
                self.assertEqual(written.getpixel((0, 0)), (20, 40, 60, 120))
