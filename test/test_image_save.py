import time
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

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


if __name__ == '__main__':
    unittest.main()
