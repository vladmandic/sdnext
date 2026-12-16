import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from PIL import Image

from modules import shared
from modules.api import endpoints, models
from modules.image.save import save_image_to_file


PNG_INFO_PATH = '/sdapi/v1/png-info'
DELETE_IMAGE_PATH = '/sdapi/v1/delete-image'
INFO = 'a cat on a mat\nSteps: 20, Seed: 5'


@asynccontextmanager
async def _image_routes():
    app = FastAPI()
    app.add_api_route(PNG_INFO_PATH, endpoints.get_pnginfo, methods=['GET'], response_model=models.ResImageInfo)
    app.add_api_route(DELETE_IMAGE_PATH, endpoints.get_deleteimage, methods=['DELETE'])
    transport = httpx.ASGITransport(app=app)

    with tempfile.TemporaryDirectory(suffix='-image-paths') as directory, patch.dict(shared.opts.data, image_advanced=False):
        output = Path(directory).resolve() / 'outputs'
        output.mkdir()
        with patch.object(shared, 'demo', SimpleNamespace(allowed_paths=[str(output)])):
            async with httpx.AsyncClient(transport=transport, base_url='http://test') as client:
                yield client, output


class TestAPIImagePaths(unittest.IsolatedAsyncioTestCase):
    def _save_image(self, directory, extension):
        path = directory / f'sample.{extension}'
        if Image.registered_extensions().get(path.suffix) not in Image.SAVE:
            self.skipTest(f'No encoder for {path.suffix}')
        with Image.new('RGB', (16, 16), (10, 20, 30)) as image:
            save_image_to_file(image, path, extension, exifinfo=INFO, pnginfo={'parameters': INFO})
        return path

    async def test_saved_images(self):
        async with _image_routes() as (client, output):
            for extension in ('jxl', 'avif', 'jp2', 'png', 'jpg'):
                with self.subTest(extension=extension):
                    path = self._save_image(output, extension)
                    with self.subTest(method='GET'):
                        response = await client.get(PNG_INFO_PATH, params={'file': str(path)})
                        self.assertEqual(response.status_code, 200, response.text)
                        self.assertEqual(response.json()['info'], '' if extension == 'jp2' else INFO)
                    with self.subTest(method='DELETE'):
                        response = await client.delete(DELETE_IMAGE_PATH, params={'file': str(path)})
                        self.assertEqual(response.status_code, 200, response.text)
                        self.assertEqual(response.json(), {'deleted': str(path)})
                        self.assertFalse(path.exists())

    async def _assert_refused(self, client, path, detail):
        for method, route in (('GET', PNG_INFO_PATH), ('DELETE', DELETE_IMAGE_PATH)):
            with self.subTest(method=method):
                response = await client.request(method, route, params={'file': str(path)})
                self.assertEqual(response.status_code, 403, response.text)
                self.assertEqual(response.json()['detail'], detail)
                self.assertTrue(path.is_file())

    async def test_refuses_non_image_file(self):
        async with _image_routes() as (client, output):
            path = output / 'sample.txt'
            path.write_text('sample', encoding='utf-8')
            await self._assert_refused(client, path, f'file {path}: not an image file')

    async def test_refuses_image_outside_allowed_paths(self):
        async with _image_routes() as (client, output):
            path = self._save_image(output.parent, 'jxl')
            await self._assert_refused(client, path, f'file not allowed: {path}')


if __name__ == '__main__':
    unittest.main()
