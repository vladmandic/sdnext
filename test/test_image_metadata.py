import base64
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from modules import images
from modules.api.helpers import encode_pil_to_base64


class TestImageMetadataRoundtrip(unittest.TestCase):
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
