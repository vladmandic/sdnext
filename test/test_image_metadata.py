import base64
import io
import struct
import tempfile
import unittest
from contextlib import closing
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from PIL import Image

from modules import images
from modules.api.helpers import encode_pil_to_base64


def _read_exr_chromaticities(path: Path) -> tuple[float, ...]:
    data = path.read_bytes()
    assert data[:4] == b'\x76\x2f\x31\x01', 'invalid EXR magic number'
    offset = 8  # Skip the magic number and version field.
    while data[offset]:
        name_end = data.index(b'\0', offset)
        name = data[offset:name_end]
        type_end = data.index(b'\0', name_end + 1)
        size, = struct.unpack_from('<I', data, type_end + 1)
        offset = type_end + 5
        if name == b'chromaticities':
            assert data[name_end + 1:type_end] == b'chromaticities', 'invalid EXR chromaticities attribute type'
            return struct.unpack('<8f', data[offset:offset + size])
        offset += size
    raise AssertionError('missing EXR chromaticities attribute')


class TestImageMetadataRoundtrip(unittest.TestCase):
    @unittest.skipUnless(find_spec('OpenEXR') is not None, 'OpenEXR is unavailable')
    def test_exr_preserves_chromaticities_and_rgb(self):
        import Imath
        import OpenEXR
        from modules.image.exr import _CHROMATICITIES, save_exr

        rgb = np.array([[[0.1, 0.2, 0.3], [1.1, 1.2, 1.3]], [[2.1, 2.2, 2.3], [4.1, 4.2, 4.3]]], dtype=np.float32)
        pixel_type = Imath.PixelType(Imath.PixelType.FLOAT)
        with tempfile.TemporaryDirectory() as temp_dir:
            for gamut, primaries in _CHROMATICITIES.items():
                with self.subTest(gamut=gamut):
                    path = Path(temp_dir) / f'{gamut}.exr'
                    save_exr(str(path), rgb, gamut.upper())
                    with closing(OpenEXR.InputFile(str(path))) as exr:  # pylint: disable=c-extension-no-member
                        for index, name in enumerate(('R', 'G', 'B')):
                            pixels = np.frombuffer(exr.channel(name, pixel_type), dtype=np.float32).reshape(rgb.shape[:2])
                            np.testing.assert_array_equal(pixels, rgb[:, :, index], err_msg=f'{gamut} {name} samples')
                    expected = tuple(value for point in primaries for value in point)
                    np.testing.assert_allclose(_read_exr_chromaticities(path), expected, rtol=0, atol=1e-7, err_msg=f'{gamut} EXR chromaticities')

    @unittest.skipUnless(find_spec('OpenEXR') is not None, 'OpenEXR is unavailable')
    def test_exr_opens_as_pillow_rgb_image(self):
        from unittest.mock import patch
        from modules.image import exr

        rgb = np.array([[[0.1, 0.2, 0.3], [1.2, -0.1, 0.4]]], dtype=np.float32)
        expected = (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'roundtrip.exr'
            exr.save_exr(str(path), rgb)
            exr.register_openexr()
            with patch.object(exr, 'install_exr'):
                with Image.open(path) as image:
                    self.assertEqual(image.format, 'EXR')
                    self.assertEqual(image.mode, 'RGB')
                    self.assertEqual(image.size, (2, 1))
                    np.testing.assert_array_equal(np.asarray(image), expected)
                    self.assertIsNone(image.fp)

    @unittest.skipUnless(find_spec('OpenEXR') is not None, 'OpenEXR is unavailable')
    def test_exr_saver_accepts_pillow_raw_image(self):
        import Imath
        import OpenEXR
        from types import SimpleNamespace
        from modules.image import save
        from unittest.mock import patch

        image = Image.new('RGB', (2, 1))
        image.putdata([(128, 64, 32), (255, 0, 127)])
        rgb = np.asarray(image, dtype=np.float32) / 255.0
        expected = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'raw-image.exr'
            with patch.object(save.shared, 'opts', SimpleNamespace(image_max_depth=False, image_max_hdr=False)):
                save.save_image_to_file(image, str(path), 'EXR', raw=image)
            pixel_type = Imath.PixelType(Imath.PixelType.FLOAT)
            with closing(OpenEXR.InputFile(str(path))) as exr:
                for index, name in enumerate(('R', 'G', 'B')):
                    pixels = np.frombuffer(exr.channel(name, pixel_type), dtype=np.float32).reshape((1, 2))
                    np.testing.assert_allclose(pixels, expected[:, :, index], rtol=0, atol=1e-7)

    def test_legacy_tiff_stores_generation_text_as_image_description(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from modules.image import metadata, save

        text = 'Steps: 20, Sampler: test'
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'legacy.tiff'
            with patch.object(save.shared, 'opts', SimpleNamespace(image_max_depth=False, image_max_hdr=False)):
                save.save_image_to_file(Image.new('RGB', (16, 16), 'white'), str(path), 'TIFF', exifinfo=text)

            info, _items = metadata.read_info_from_image(str(path))
        self.assertEqual(info, text)

    def test_imagecodecs_capabilities_use_codec_availability(self):
        import imagecodecs
        from modules.image.save_max import FORMAT_CODEC_MAP, check_imagecodecs_capabilities

        expected_codecs = {
            'JPEG': 'JPEG',
            'PNG': 'PNG',
            'WEBP': 'WEBP',
            'TIFF': 'TIFF',
            'JP2': 'JPEG2K',
            'JXL': 'JPEGXL',
            'HEIF': 'HEIF',
            'AVIF': 'AVIF',
        }

        _, capabilities = check_imagecodecs_capabilities()
        for fmt, codec_name in expected_codecs.items():
            with self.subTest(format=fmt):
                fn_name, flag_name = FORMAT_CODEC_MAP[fmt]
                self.assertEqual(flag_name, codec_name)
                codec = getattr(imagecodecs, codec_name, False)
                expected = callable(getattr(imagecodecs, fn_name, None)) and bool(getattr(codec, 'available', codec))
                self.assertEqual(capabilities[fmt], expected)

    def test_hdr_conversion_clips_sdr_input_but_preserves_hdr_values(self):
        from modules.image.save_max_hdr import linear_srgb_to_bt2020_pq, sdr_to_hdr_linear

        source = np.array([[[-1.0, -0.5, 0.0, -0.25], [2.0, 1.5, 3.0, 2.0]]], dtype=np.float32)
        linear = sdr_to_hdr_linear(None, raw=source)
        np.testing.assert_allclose(linear[0, 0], [0.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(linear[0, 1], [4.9, 4.9, 4.9, 1.0], rtol=1e-5)
        pq = linear_srgb_to_bt2020_pq(linear)
        self.assertGreater(float(pq[0, 1, :3].max()), 0.7)

    def test_api_encoded_images_load_through_ui_metadata_reader(self):
        source = Image.new('RGB', (32, 32), 'navy')
        source.info['parameters'] = 'Steps: 12, Sampler: Euler, Seed: 98765, Model: metadata-roundtrip'

        for extension in ('png', 'jpg', 'webp', 'avif', 'heif', 'jxl'):
            if f'.{extension}' not in Image.registered_extensions():
                continue
            with self.subTest(extension=extension):
                encoded = encode_pil_to_base64(source, ext=extension)
                image = Image.open(io.BytesIO(base64.b64decode(encoded)))
                info, items = images.read_info_from_image(image)

                self.assertIn('Steps: 12', info)
                self.assertIn('Seed: 98765', info)
                self.assertEqual(items.get('parameters'), source.info['parameters'])

    def test_imagecodecs_hdr_avif_uses_pq_bt2020(self):
        import imagecodecs
        import piexif.helper
        from modules.image.save_max import save_image_max

        if not imagecodecs.AVIF.available:
            self.skipTest('imagecodecs AVIF encoder is unavailable')

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'hdr.avif'
            save_image_max(Image.new('RGB', (32, 32), 'white'), str(path), 'AVIF', exifinfo='HDR test', hdr=True)
            data = path.read_bytes()
            info = imagecodecs.avif_info(data)
            decoded = imagecodecs.avif_decode(data)

        self.assertEqual(info['bitspersample'], 10)
        self.assertEqual(info['pixelformat'], imagecodecs.AVIF.PIXEL_FORMAT.YUV420)
        self.assertEqual(info['primaries'], imagecodecs.AVIF.COLOR_PRIMARIES.BT2020)
        self.assertEqual(info['transfer'], imagecodecs.AVIF.TRANSFER_CHARACTERISTICS.PQ)
        self.assertEqual(info['matrix'], imagecodecs.AVIF.MATRIX_COEFFICIENTS.BT2020_NCL)
        self.assertIsNone(info['iccprofile'])
        self.assertGreater(int(decoded[..., :3].max()), 700)


if __name__ == '__main__':
    unittest.main()
