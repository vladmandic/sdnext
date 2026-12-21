import io
import time
import base64
import tempfile
import unittest
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import piexif
import piexif.helper
from PIL import Image

from modules.api.helpers import encode_pil_to_base64
from modules.image import save, save_max, save_std
from modules.image.save_max import check_imagecodecs_capabilities


FORMATS = (
    ('jpg', 'JPEG'),
    ('png', 'PNG'),
    ('webp', 'WEBP'),
    ('tiff', 'TIFF'),
    ('jp2', 'JP2'),
    ('jxl', 'JXL'),
    ('heif', 'HEIF'),
    ('avif', 'AVIF'),
    ('exr', 'EXR'),
)

STANDARD_CASES = (
    ('default', {}),
    ('lossless', {'image_lossless': True}),
)

ADVANCED_CASES = (
    ('default', {}),
    ('max-depth', {'image_max_depth': True}),
    ('optimize', {'image_optimize': True}),
    ('max-hdr', {'image_max_hdr': True}),
    ('lossless', {'image_lossless': True}),
    ('max-depth-lossless', {'image_max_depth': True, 'image_lossless': True}),
    ('max-hdr-lossless', {'image_max_hdr': True, 'image_lossless': True}),
)


@contextmanager
def advanced_options(**overrides):
    values = {'image_advanced': True, 'image_max_depth': False, 'image_optimize': False, 'image_max_hdr': False, 'image_lossless': False, 'image_quality': 85, 'image_compression': 5}
    values.update(overrides)
    options = SimpleNamespace(**values)
    with patch.object(save.shared, 'opts', options), patch.object(save_std, 'opts', options), patch.object(save_max, 'opts', options):
        yield


class TestImageSave(unittest.TestCase):
    def test_supported_formats_and_image_options(self):
        Image.init()
        _, advanced_capabilities = check_imagecodecs_capabilities()
        source = Image.fromarray(np.arange(1024 * 1024 * 3, dtype=np.uint8).reshape(1024, 1024, 3))

        with tempfile.TemporaryDirectory() as temp_dir:
            for extension, fmt in FORMATS:
                standard_fmt = 'JPEG2000' if fmt == 'JP2' else fmt
                standard_supported = find_spec('OpenEXR') is not None if fmt == 'EXR' else standard_fmt in Image.SAVE
                modes = (
                    ('standard', False, standard_supported, STANDARD_CASES),
                    ('advanced', True, advanced_capabilities.get(fmt, False), ADVANCED_CASES),
                )
                for mode, advanced, supported, cases in modes:
                    if not supported:
                        with self.subTest(format=extension, mode=mode):
                            self.skipTest(f'{mode} encoder for {extension} is unavailable')
                        continue
                    for case, overrides in cases:
                        with self.subTest(format=extension, mode=mode, options=case):
                            values = {
                                'image_advanced': advanced,
                                'image_max_depth': False,
                                'image_optimize': False,
                                'image_max_hdr': False,
                                'image_lossless': False,
                                'image_quality': 85,
                                'image_compression': 5,
                            }
                            values.update(overrides)
                            options = SimpleNamespace(**values)
                            path = Path(temp_dir) / f'{extension}-{mode}-{case}.{extension}'
                            with (
                                patch.object(save.shared, 'opts', options),
                                patch.object(save_std, 'opts', options),
                                patch.object(save_max, 'opts', options),
                            ):
                                t0 = time.time()
                                result = save.save_image_to_file(source, str(path), extension, metadata=False)
                                t1 = time.time()
                                print(f'size={path.stat().st_size} time={t1 - t0} path={path}')

                            self.assertIs(result, source)
                            self.assertTrue(path.is_file())
                            self.assertGreater(path.stat().st_size, 0)

    def test_advanced_codecs_save_to_memory(self):
        source = Image.new('RGB', (32, 32), 'teal')
        with advanced_options():
            for fmt in ('PNG', 'JPEG', 'WEBP', 'TIFF', 'AVIF', 'JP2'):
                with self.subTest(format=fmt), io.BytesIO() as buffer:
                    save.save_image_to_file(source, buffer, fmt, metadata=False)
                    with Image.open(buffer) as saved:
                        saved.load()
                        self.assertEqual(saved.size, source.size)

    def test_advanced_codecs_api_response_keeps_exif(self):
        source = Image.new('RGB', (32, 32), 'teal')
        source.info['parameters'] = 'a cat, café'
        with advanced_options():
            for extension in ('jpg', 'webp'):
                with self.subTest(extension=extension):
                    data = base64.b64decode(encode_pil_to_base64(source, extension))
                    comment = piexif.load(data)['Exif'][piexif.ExifIFD.UserComment]
                    self.assertEqual(piexif.helper.UserComment.load(comment), 'a cat, café')

    def test_advanced_tiff_with_accented_text_still_writes_a_file(self):
        source = Image.new('RGB', (32, 32), 'teal')
        with tempfile.TemporaryDirectory() as temp_dir, advanced_options(image_max_depth=True):
            path = Path(temp_dir) / 'accented.tiff'
            save.save_image_to_file(source, str(path), 'TIFF', exifinfo='a cat, café')
            with Image.open(path) as saved:
                self.assertEqual(saved.getpixel((0, 0)), source.getpixel((0, 0)))
            path = Path(temp_dir) / 'ascii.tiff'
            save.save_image_to_file(source, str(path), 'TIFF', exifinfo='a cat')
            with Image.open(path) as saved:
                self.assertEqual(saved.tag_v2[258], (16, 16, 16)) # the advanced encoder is still used when it succeeds

    def test_advanced_codecs_skip_unavailable_encoder(self):
        source = Image.new('RGB', (32, 32), 'teal')
        with tempfile.TemporaryDirectory() as temp_dir, advanced_options():
            path = Path(temp_dir) / 'fallback.png'
            with patch.object(save_max, 'check_imagecodecs_capabilities', return_value=('test', {'PNG': False})), patch('imagecodecs.png_encode', return_value=b'unexpected') as encode:
                save.save_image_to_file(source, path, 'PNG')
                encode.assert_not_called()
            with Image.open(path) as saved:
                self.assertEqual(saved.getpixel((0, 0)), source.getpixel((0, 0)))

    def test_advanced_codecs_keep_write_errors(self):
        source = Image.new('RGB', (32, 32), 'teal')
        with tempfile.TemporaryDirectory() as temp_dir, advanced_options():
            with patch.object(save_std, 'save_image_std', wraps=save_std.save_image_std) as standard:
                with self.assertRaises(FileNotFoundError):
                    save.save_image_to_file(source, str(Path(temp_dir) / 'missing' / 'a.png'), 'PNG')
                with patch.object(piexif, 'insert', side_effect=OSError('EXIF write failed')), self.assertRaisesRegex(OSError, 'EXIF write failed'):
                    save.save_image_to_file(source, Path(temp_dir) / 'a.jpg', 'JPEG', exifinfo='a cat')
                standard.assert_not_called()


if __name__ == '__main__':
    unittest.main()
