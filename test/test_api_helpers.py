import base64
import binascii
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from fastapi.exceptions import HTTPException
from PIL import Image, PngImagePlugin, UnidentifiedImageError

from modules.api import endpoints, helpers, models


def encode_image(image: Image.Image, fmt: str = 'PNG', **save_kwargs) -> str:
    with io.BytesIO() as buffer:
        image.save(buffer, format=fmt, **save_kwargs)
        return base64.b64encode(buffer.getvalue()).decode('ascii')


class TestDecodeBase64ToImage(unittest.TestCase):
    def setUp(self):
        self.rgb_png = encode_image(Image.new('RGB', (4, 4), (10, 20, 30)))
        self.rgba_png = encode_image(Image.new('RGBA', (4, 4), (10, 20, 30, 128)))
        self.gray_png = encode_image(Image.new('L', (4, 4), 200))

    def assert_decode_raises(self, payload, expected_status: int, expected_cause=None, **kwargs):
        with self.assertRaises(HTTPException) as caught:
            helpers.decode_base64_to_image(payload, **kwargs)
        self.assertEqual(caught.exception.status_code, expected_status)
        self.assertEqual(caught.exception.detail, 'Invalid encoded image')
        if expected_cause is not None:
            self.assertIsInstance(caught.exception.__cause__, expected_cause)
        return caught.exception

    def test_valid_images_and_mode_options(self):
        rgb = helpers.decode_base64_to_image(self.rgb_png)
        self.assertEqual(rgb.mode, 'RGB')
        self.assertEqual(rgb.size, (4, 4))
        self.assertEqual(rgb.getpixel((0, 0)), (10, 20, 30))

        rgb_from_rgba = helpers.decode_base64_to_image(self.rgba_png, keep_alpha=False)
        self.assertEqual(rgb_from_rgba.mode, 'RGB')

        rgba = helpers.decode_base64_to_image(self.rgba_png, keep_alpha=True)
        self.assertEqual(rgba.mode, 'RGBA')
        self.assertEqual(rgba.getpixel((0, 0)), (10, 20, 30, 128))

        gray = helpers.decode_base64_to_image(self.gray_png, preserve_mode=True)
        self.assertEqual(gray.mode, 'L')
        self.assertEqual(gray.getpixel((0, 0)), 200)

    def test_valid_data_uri_wrapped_whitespace_and_bytes(self):
        wrapped = f'  {self.rgb_png[:24]}\n{self.rgb_png[24:48]}\r\n\t{self.rgb_png[48:]}  '
        data_uri = f'  data:image/png;base64,{wrapped}'
        for label, payload in (
            ('wrapped_base64', wrapped),
            ('data_uri_with_whitespace', data_uri),
            ('raw_bytes', self.rgb_png.encode('ascii')),
            ('wrapped_bytes', wrapped.encode('ascii')),
        ):
            with self.subTest(case=label):
                decoded = helpers.decode_base64_to_image(payload)
                self.assertEqual(decoded.mode, 'RGB')
                self.assertEqual(decoded.size, (4, 4))

    def test_preserves_png_metadata_info(self):
        pnginfo = PngImagePlugin.PngInfo()
        pnginfo.add_text('parameters', 'prompt text\nSteps: 20')
        encoded = encode_image(Image.new('RGB', (4, 4), 'white'), pnginfo=pnginfo)
        decoded = helpers.decode_base64_to_image(encoded)
        self.assertEqual(decoded.info.get('parameters'), 'prompt text\nSteps: 20')

    def test_none_and_upload_ref_behavior(self):
        self.assertIsNone(helpers.decode_base64_to_image(None))

        sentinel = Image.new('RGB', (2, 2), 'green')
        store = SimpleNamespace(resolve_to_image=lambda ref_id: sentinel if ref_id == 'ok' else None)
        with patch.object(helpers, '_upload_store_getter', lambda: store):
            self.assertIs(helpers.decode_base64_to_image('upload:ok'), sentinel)
            with self.assertRaises(HTTPException) as caught:
                helpers.decode_base64_to_image('upload:missing')
            self.assertEqual(caught.exception.status_code, 400)
            self.assertIsNone(helpers.decode_base64_to_image('upload:missing', quiet=True))

    def test_clear_input_rejections_return_400(self):
        png_sig_only = base64.b64encode(b'\x89PNG\r\n\x1a\n').decode('ascii')
        cases = (
            ('bad_base64_chars', 'not!base64!', binascii.Error),
            ('garbage_prefix_before_valid_b64', f'!!!!{self.rgb_png}', binascii.Error),
            ('bad_base64_padding', 'abc', binascii.Error),
            ('bad_base64_extra_padding', 'a===', binascii.Error),
            ('embedded_base64_padding', 'AA==AA==', binascii.Error),
            ('leading_base64_padding', '====', binascii.Error),
            ('non_ascii_string', 'h\u00e9llo', ValueError),
            ('non_ascii_whitespace', 'a\u00a0b=', ValueError),
            ('empty_string', '', ValueError),
            ('whitespace_only', '   \r\n\t  ', ValueError),
            ('empty_bytes', b'', ValueError),
            ('data_uri_empty_payload', 'data:image/png;base64,', ValueError),
            ('data_uri_missing_comma', 'data:image/png;base64', binascii.Error),
            ('data_uri_missing_semicolon', f'data:image/png,{self.rgb_png}', binascii.Error),
            ('data_uri_bad_base64', 'data:image/png;base64,not!base64!', binascii.Error),
            ('data_uri_non_base64_text', 'data:image/png;charset=utf-8,hello', binascii.Error),
            ('non_image_data_uri', 'data:text/plain;base64,aGVsbG8=', binascii.Error),
            ('hello_world_unidentified', 'aGVsbG8gd29ybGQ=', UnidentifiedImageError),
            ('png_signature_only_unidentified', png_sig_only, UnidentifiedImageError),
        )
        for label, payload, cause in cases:
            with self.subTest(case=label):
                self.assert_decode_raises(payload, 400, expected_cause=cause)

    def test_active_pixel_limit_returns_400(self):
        with patch.object(Image, 'MAX_IMAGE_PIXELS', 4):
            self.assert_decode_raises(self.rgb_png, 400, expected_cause=Image.DecompressionBombError)

    def test_ambiguous_and_decoder_failures_stay_500(self):
        raw_png = base64.b64decode(self.rgb_png)
        truncated_png = base64.b64encode(raw_png[:45]).decode('ascii')
        corrupt_webp = base64.b64encode(b'RIFF\x10\x00\x00\x00WEBPVP8 \x04\x00\x00\x00xxxx').decode('ascii')

        for label, payload, cause, kwargs in (
            ('ppm_missing_dimensions_UDYK', 'UDYK', ValueError, {}),
            ('truncated_png_convert', truncated_png, OSError, {}),
            ('truncated_png_preserve_mode', truncated_png, OSError, {'preserve_mode': True}),
            ('corrupt_webp_decoder_error', corrupt_webp, OSError, {}),
            ('invalid_non_string_type', 12345, TypeError, {}),
        ):
            with self.subTest(case=label):
                self.assert_decode_raises(payload, 500, expected_cause=cause, **kwargs)

        for label, exc in (
            ('avif_invalid_codec_config', ValueError('Invalid opening codec')),
            ('memory_error_on_open', MemoryError('out of memory')),
        ):
            with self.subTest(case=label), patch.object(Image, 'open', side_effect=exc):
                self.assert_decode_raises(self.rgb_png, 500, expected_cause=type(exc))

    def test_load_and_convert_decoder_failures_stay_500(self):
        class FailingImage:
            def __init__(self, exc: Exception):
                self._exc = exc

            def load(self):
                raise self._exc

            def convert(self, _mode):
                raise self._exc

            def copy(self):
                raise AssertionError('copy should not be reached after load fails')

        for label, exc in (
            ('webp_frame_read_eof', EOFError('failed to decode next frame in WebP file')),
            ('missing_codec_oserror', OSError('decoder jpeg not available')),
            ('bad_config_oserror', OSError('bad configuration when reading image file')),
            ('memory_error_on_decode', MemoryError('out of memory')),
        ):
            for mode_label, kwargs in (
                ('rgb', {}),
                ('rgba', {'keep_alpha': True}),
                ('preserve_mode', {'preserve_mode': True}),
            ):
                with self.subTest(case=f'{label}:{mode_label}'), patch.object(Image, 'open', return_value=FailingImage(exc)):
                    self.assert_decode_raises(self.rgb_png, 500, expected_cause=type(exc), **kwargs)

    def test_quiet_returns_none_for_400_and_500_failures(self):
        for label, payload in (
            ('bad_base64', 'not!base64!'),
            ('hello_world', 'aGVsbG8gd29ybGQ='),
            ('empty', ''),
            ('ppm_UDYK', 'UDYK'),
            ('non_string', 12345),
        ):
            with self.subTest(case=label):
                self.assertIsNone(helpers.decode_base64_to_image(payload, quiet=True))

        with patch.object(Image, 'MAX_IMAGE_PIXELS', 4):
            self.assertIsNone(helpers.decode_base64_to_image(self.rgb_png, quiet=True))

        with patch.object(Image, 'open', side_effect=EOFError('failed to decode next frame in WebP file')):
            self.assertIsNone(helpers.decode_base64_to_image(self.rgb_png, quiet=True))


class TestPostPngInfoStatus(unittest.IsolatedAsyncioTestCase):
    path = '/sdapi/v1/png-info'

    def make_app(self):
        app = FastAPI()
        app.add_api_route(self.path, endpoints.post_pnginfo, methods=['POST'], response_model=models.ResImageInfo)
        return app

    async def post_image(self, image_value: str):
        app = self.make_app()
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url='http://test') as client:
            return await client.post(self.path, json={'image': image_value})

    async def test_png_info_returns_400_for_clear_input_rejections(self):
        for label, payload in (
            ('bad_base64', 'not!base64!'),
            ('hello_world', 'aGVsbG8gd29ybGQ='),
        ):
            with self.subTest(case=label):
                response = await self.post_image(payload)
                self.assertEqual(response.status_code, 400, response.text)
                self.assertEqual(response.json()['detail'], 'Invalid encoded image')

        valid_png = encode_image(Image.new('RGB', (4, 4), 'red'))
        with patch.object(Image, 'MAX_IMAGE_PIXELS', 4):
            response = await self.post_image(valid_png)
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()['detail'], 'Invalid encoded image')

    async def test_png_info_keeps_500_for_ambiguous_decode_failures(self):
        valid_png = encode_image(Image.new('RGB', (4, 4), 'red'))
        truncated_png = base64.b64encode(base64.b64decode(valid_png)[:45]).decode('ascii')

        for label, payload in (
            ('ppm_UDYK', 'UDYK'),
            ('truncated_png', truncated_png),
        ):
            with self.subTest(case=label):
                response = await self.post_image(payload)
                self.assertEqual(response.status_code, 500, response.text)
                self.assertEqual(response.json()['detail'], 'Invalid encoded image')

        class FailingWebP:
            def convert(self, _mode):
                raise EOFError('failed to decode next frame in WebP file')

        with patch.object(Image, 'open', return_value=FailingWebP()):
            response = await self.post_image(valid_png)
        self.assertEqual(response.status_code, 500, response.text)
        self.assertEqual(response.json()['detail'], 'Invalid encoded image')

    async def test_png_info_handles_blank_and_valid_images(self):
        blank_response = await self.post_image('   ')
        self.assertEqual(blank_response.status_code, 200, blank_response.text)
        self.assertEqual(blank_response.json(), {'info': '', 'items': {}, 'parameters': {}})

        valid_png = encode_image(Image.new('RGB', (4, 4), 'blue'))
        with patch('modules.images.read_info_from_image', return_value=('a cat', {'source': 'test'})), \
                patch('modules.infotext.parse', return_value={'Prompt': 'a cat'}), \
                patch('modules.script_callbacks.infotext_pasted_callback'):
            ok_response = await self.post_image(valid_png)
        self.assertEqual(ok_response.status_code, 200, ok_response.text)
        self.assertEqual(ok_response.json(), {'info': 'a cat', 'items': {'source': 'test'}, 'parameters': {'Prompt': 'a cat'}})


if __name__ == '__main__':
    unittest.main()
