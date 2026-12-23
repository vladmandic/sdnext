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
            with patch.dict(save.shared.opts.data, image_advanced=False, image_lossless=False, image_max_depth=False, image_max_hdr=False):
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

    def test_exif_infotext_preserves_internal_whitespace(self):
        from unittest.mock import patch
        from modules.image import save

        multiline = 'café\t\t你好  \r\n\tSteps: 12, Seed: 42'
        cases = (
            ('tab', 'word\ttab', 'word\ttab'),
            ('mixed whitespace', multiline, multiline),
            ('padding', ' \t\x00word\x00\x01\x02\x03\x04\t\x05\x06\x07\x08tab\x00\t ', 'word\ttab'),
        )
        Image.init()
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            Image.new('RGB', (16, 16), 'white') as source,
            patch.dict(save.shared.opts.data, image_advanced=False),
        ):
            for extension, fmt in (('jpg', 'JPEG'), ('webp', 'WEBP'), ('avif', 'AVIF')):
                if fmt != 'JPEG' and fmt not in Image.SAVE:
                    with self.subTest(format=fmt):
                        self.skipTest(f'{fmt} encoder is unavailable')
                    continue
                path = Path(temp_dir) / f'prompt.{extension}'
                for case, text, expected in cases:
                    with self.subTest(format=fmt, case=case):
                        save.save_image_to_file(source, str(path), fmt, exifinfo=text)
                        with Image.open(path) as image:
                            info, items = images.read_info_from_image(image)
                        self.assertEqual(info, expected)
                        self.assertEqual(items.get('parameters'), expected)

    def test_imagecodecs_capabilities_use_codec_availability(self):
        import imagecodecs
        from modules.image.save_max import FORMAT_CODEC_MAP, check_imagecodecs_capabilities

        expected_codecs = {
            'JPEG': 'JPEG',
            'JPEGLI': 'JPEGLI',
            'UltraHDR': 'ULTRAHDR',
            'PNG': 'PNG',
            'WEBP': 'WEBP',
            'TIFF': 'TIFF',
            'JP2': 'JPEG2K',
            'JXL': 'JPEGXL',
            'HEIF': 'HEIF',
            'AVIF': 'AVIF',
            'EXR': 'EXR',
        }

        _, capabilities = check_imagecodecs_capabilities()
        for fmt, codec_name in expected_codecs.items():
            with self.subTest(format=fmt):
                fn_name, flag_name = FORMAT_CODEC_MAP[fmt]
                self.assertEqual(flag_name, codec_name)
                codec = getattr(imagecodecs, codec_name, False)
                expected = callable(getattr(imagecodecs, fn_name, None)) and bool(getattr(codec, 'available', codec))
                self.assertEqual(capabilities[fmt], expected)

    def test_imagecodecs_exr_saver_roundtrips_float_samples(self):
        import imagecodecs
        from modules.image.save_max import save_image_max

        samples = np.array([[[0.1, 0.2, 0.3], [1.1, 1.2, 1.3]]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'native.exr'
            save_image_max(Image.new('RGB', (2, 1)), str(path), 'EXR', raw=samples, metadata=False)
            data = path.read_bytes()
            info = imagecodecs.exr_info(data)
            decoded = imagecodecs.exr_decode(data)

        self.assertEqual(info['compression'], imagecodecs.EXR.COMPRESSION.ZIP)
        self.assertEqual(info['colorinteropid'], 'lin_rec709_scene')
        np.testing.assert_array_equal(decoded, samples)

    def test_imagecodecs_lossless_option_roundtrips_supported_formats(self):
        import imagecodecs
        from types import SimpleNamespace
        from unittest.mock import patch
        from modules.image.save_max import save_image_max
        from modules.image.save_helpers import image_to_float, scale_uint

        source = Image.fromarray(np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3))
        formats = (
            ('JPEG', 'jpg', 'JPEG', 'jpeg_decode'),
            ('WEBP', 'webp', 'WEBP', 'webp_decode'),
            ('JP2', 'jp2', 'JPEG2K', 'jpeg2k_decode'),
            ('HEIF', 'heif', 'HEIF', 'heif_decode'),
            ('JXL', 'jxl', 'JPEGXL', 'jpegxl_decode'),
            ('AVIF', 'avif', 'AVIF', 'avif_decode'),
        )
        expected_pixels = {
            'JPEG': scale_uint(image_to_float(source), 12, drop_alpha=True),
            'WEBP': scale_uint(image_to_float(source), 8),
            'JP2': scale_uint(image_to_float(source), 16),
            'HEIF': scale_uint(image_to_float(source), 12),
            'JXL': scale_uint(image_to_float(source), 16),
            'AVIF': scale_uint(image_to_float(source), 12),
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch('modules.image.save_max.opts', SimpleNamespace(image_quality=85, image_lossless=True)):
                for fmt, extension, codec_name, decoder_name in formats:
                    with self.subTest(format=fmt):
                        codec = getattr(imagecodecs, codec_name, None)
                        if not getattr(codec, 'available', False):
                            continue
                        path = Path(temp_dir) / f'lossless.{extension}'
                        save_image_max(source, str(path), fmt, metadata=False)
                        decoded = getattr(imagecodecs, decoder_name)(path.read_bytes())
                        np.testing.assert_array_equal(decoded, expected_pixels[fmt])

    def test_imagecodecs_lossy_webp_uses_image_quality(self):
        import imagecodecs
        from types import SimpleNamespace
        from unittest.mock import patch
        from modules.image.save_max import save_image_max

        if not getattr(imagecodecs.WEBP, 'available', False):
            self.skipTest('imagecodecs WebP encoder is unavailable')
        pixels = np.random.default_rng(0).integers(0, 256, (96, 96, 3), dtype=np.uint8)
        source = Image.fromarray(pixels)
        options = SimpleNamespace(image_quality=20, image_optimize=False, image_compression=5, image_max_depth=False, image_max_hdr=False)
        outputs = {}
        with tempfile.TemporaryDirectory() as temp_dir, patch('modules.image.save_max.opts', options):
            path = Path(temp_dir) / 'lossy.webp'
            for quality in (20, 95):
                with self.subTest(quality=quality):
                    options.image_quality = quality
                    save_image_max(source, str(path), 'WEBP', metadata=False, lossless=False)
                    outputs[quality] = path.read_bytes()
                    self.assertEqual(outputs[quality], imagecodecs.webp_encode(pixels, level=float(quality), lossless=False))
            save_image_max(source, str(path), 'WEBP', metadata=False, lossless=True)
            np.testing.assert_array_equal(imagecodecs.webp_decode(path.read_bytes()), pixels) # lossless keeps its effort level
        self.assertNotEqual(outputs[20], outputs[95])

    def test_imagecodecs_heif_lossless_uses_supported_sample_depth(self):
        import imagecodecs
        from types import SimpleNamespace
        from unittest.mock import patch
        from modules.image.save_max import save_image_max

        source = Image.fromarray(np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3))
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'lossless.heif'
            with (
                patch('modules.image.save_max.opts', SimpleNamespace(image_quality=85, image_optimize=False, image_compression=5, image_max_depth=False, image_max_hdr=False)),
                patch.object(imagecodecs, 'heif_encode', return_value=b'heif') as encode,
            ):
                save_image_max(source, str(path), 'HEIF', metadata=False, lossless=True)

        samples = encode.call_args.args[0]
        self.assertIsNone(encode.call_args.kwargs['level'])
        self.assertEqual(encode.call_args.kwargs['bitspersample'], 12)
        self.assertLessEqual(int(samples.max()), (1 << 12) - 1)

    def test_hdr_conversion_clips_sdr_input_but_preserves_hdr_values(self):
        from modules.image.helpers import linear_srgb_to_bt2020_pq, sdr_to_hdr_linear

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

    def test_imagecodecs_lossless_hdr_avif_uses_identity_rgb(self):
        import imagecodecs
        from types import SimpleNamespace
        from unittest.mock import patch
        from modules.image.save_max import save_image_max
        from modules.image.helpers import linear_srgb_to_bt2020_pq, scale_uint, sdr_to_hdr_linear

        if not imagecodecs.AVIF.available:
            self.skipTest('imagecodecs AVIF encoder is unavailable')

        source = Image.fromarray(np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3))
        expected = scale_uint(linear_srgb_to_bt2020_pq(sdr_to_hdr_linear(source)), 10)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'hdr-lossless.avif'
            with patch('modules.image.save_max.opts', SimpleNamespace(image_quality=85, image_optimize=False, image_compression=5, image_max_depth=False, image_max_hdr=True)):
                save_image_max(source, str(path), 'AVIF', metadata=False, lossless=True)
            data = path.read_bytes()
            info = imagecodecs.avif_info(data)
            decoded = imagecodecs.avif_decode(data)

        self.assertEqual(info['pixelformat'], imagecodecs.AVIF.PIXEL_FORMAT.YUV444)
        self.assertEqual(info['matrix'], imagecodecs.AVIF.MATRIX_COEFFICIENTS.IDENTITY)
        np.testing.assert_array_equal(decoded, expected)

    def test_imagecodecs_ultrahdr_jpeg_preserves_gainmap_and_exif(self):
        import imagecodecs
        import piexif
        import piexif.helper
        from types import SimpleNamespace
        from unittest.mock import patch
        from modules.image.save_max import save_image_max

        if not imagecodecs.ULTRAHDR.available:
            self.skipTest('imagecodecs Ultra HDR encoder is unavailable')

        source = Image.fromarray(np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3))
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'ultrahdr.jpg'
            with patch('modules.image.save_max.opts', SimpleNamespace(image_quality=85, image_optimize=False, image_compression=5, image_max_depth=False, image_max_hdr=True)):
                save_image_max(source, str(path), 'JPEG', exifinfo='Steps: Ultra HDR test')
            data = path.read_bytes()
            info = imagecodecs.ultrahdr_info(data)
            decoded = imagecodecs.ultrahdr_decode(data, dtype=np.float16)
            exif = piexif.load(data)

        self.assertEqual(info['codec'], imagecodecs.ULTRAHDR.CODEC.JPEG)
        self.assertEqual(decoded.shape, (16, 16, 4))
        self.assertGreater(max(info['boostmax']), 1.0)
        self.assertIn('Ultra HDR test', piexif.helper.UserComment.load(exif['Exif'][piexif.ExifIFD.UserComment]))

    def test_imagecodecs_png_text_keeps_non_latin1_characters(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from modules.image.save_max import save_image_max

        source = Image.new('RGB', (16, 16), 'navy')
        text = 'café Привет 你好'
        options = SimpleNamespace(image_quality=85, image_optimize=False, image_compression=5, image_max_depth=False, image_max_hdr=False)
        with tempfile.TemporaryDirectory() as temp_dir, patch('modules.image.save_max.opts', options):
            path = Path(temp_dir) / 'advanced.png'
            save_image_max(source, str(path), 'PNG', pnginfo={'parameters': text})
            with Image.open(path) as image:
                image.load()
                self.assertEqual(image.info.get('parameters'), text)
            save_image_max(source, str(path), 'PNG', pnginfo={'parameters': text}, metadata=False)
            with Image.open(path) as image:
                image.load()
                self.assertNotIn('parameters', image.info)

    def test_png_text_chunk_invalid_characters(self):
        from modules.image.save_max_meta import png_make_text_chunk
        self.assertEqual(png_make_text_chunk('Title', 'ca\x00fé')[4:-4], b'tEXtTitle\x00caf\xe9')
        self.assertEqual(png_make_text_chunk('Title', '你\x00好\ud800')[4:-4], b'iTXtTitle' + bytes(5) + '你好?'.encode('utf-8'))


if __name__ == '__main__':
    unittest.main()
