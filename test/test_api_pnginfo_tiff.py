import base64
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from PIL import Image

from modules import shared
from modules.api import endpoints, helpers, models
from modules.image.save_std import save_image_std

INFO = 'a cat on a mat\nSteps: 20, Seed: 5'


def sdnext_image(fmt: str) -> bytes:
    with io.BytesIO() as buffer:
        save_image_std(Image.new('RGB', (16, 16), (10, 20, 30)), buffer, fmt, exifinfo=INFO, pnginfo={'parameters': INFO}, metadata=True)
        return buffer.getvalue()


class TestPngInfoTiff(unittest.IsolatedAsyncioTestCase):
    path = '/sdapi/v1/png-info'

    async def request(self, method: str, **kwargs):
        app = FastAPI()
        app.add_api_route(self.path, endpoints.get_pnginfo, methods=['GET'], response_model=models.ResImageInfo)
        app.add_api_route(self.path, endpoints.post_pnginfo, methods=['POST'], response_model=models.ResImageInfo)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url='http://test') as client:
            return await client.request(method, self.path, **kwargs)

    async def post_info(self, data: bytes) -> dict:
        response = await self.request('POST', json={'image': base64.b64encode(data).decode('ascii')})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    async def get_info(self, data: bytes, name: str) -> dict:
        with tempfile.TemporaryDirectory(suffix='-pnginfo') as folder:
            path = Path(folder) / name
            path.write_bytes(data)
            with patch.object(shared, 'demo', SimpleNamespace(allowed_paths=[folder]), create=True):
                response = await self.request('GET', params={'file': str(path)})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    async def test_get_reads_tiff_infotext(self):
        body = await self.get_info(sdnext_image('TIFF'), 'image.tiff')
        self.assertEqual(body['info'], INFO)

    async def test_post_reads_png_infotext(self):
        data = sdnext_image('PNG')
        body = await self.post_info(data)
        self.assertEqual(body['info'], INFO)
        self.assertEqual(body, await self.get_info(data, 'image.png'))

    async def test_post_reads_tiff_infotext(self):
        body = await self.post_info(sdnext_image('TIFF'))
        self.assertEqual(body['info'], INFO)

    async def test_post_matches_get_for_tiff(self):
        data = sdnext_image('TIFF')
        self.assertEqual(await self.post_info(data), await self.get_info(data, 'image.tiff'))

    async def test_tiff_rational_tags(self):
        with io.BytesIO() as buffer:
            Image.new('RGB', (16, 16)).save(buffer, 'TIFF', description=INFO, dpi=(300, 300), tiffinfo={318: (0.25, 0.5)})
            data = buffer.getvalue()
        body = await self.post_info(data)
        self.assertEqual(body['info'], INFO)
        self.assertEqual(body['items']['XResolution'], 300)
        self.assertEqual(body['items']['YResolution'], 300)
        self.assertEqual(body['items']['WhitePoint'], [0.25, 0.5])
        self.assertEqual(body, await self.get_info(data, 'image.tiff'))

    async def test_tiff_byte_user_comment(self):
        with io.BytesIO() as buffer:
            Image.new('RGB', (16, 16)).save(buffer, 'TIFF', tiffinfo={37510: b'ASCII\x00\x00\x00sunset'})
            data = buffer.getvalue()
        body = await self.post_info(data)
        self.assertEqual(body['info'], 'sunset')
        self.assertEqual(body, await self.get_info(data, 'image.tiff'))

    async def test_post_passes_infotext_to_pasted_callback(self):
        for fmt in ('TIFF', 'PNG'):
            with self.subTest(fmt=fmt), patch('modules.script_callbacks.infotext_pasted_callback') as callback:
                body = await self.post_info(sdnext_image(fmt))
                callback.assert_called_once_with(INFO, body['parameters'])

    async def test_post_reads_upload_reference_as_stored(self):
        stored = Image.open(io.BytesIO(sdnext_image('TIFF')))
        stored.load()
        store = SimpleNamespace(resolve_to_image=lambda ref_id: stored if ref_id == 'ok' else None)
        with patch.object(helpers, '_upload_store_getter', lambda: store):
            response = await self.request('POST', json={'image': 'upload:ok'})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['info'], INFO)


if __name__ == '__main__':
    unittest.main()
