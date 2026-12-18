import base64
import io
import unittest
from threading import Lock
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from PIL import Image

from modules import modelloader, postprocessing, shared
from modules.api import models
from modules.api.process import APIProcess


def encode_image() -> str:
    with io.BytesIO() as buffer:
        Image.new('RGB', (4, 4), (10, 20, 30)).save(buffer, format='PNG')
        return base64.b64encode(buffer.getvalue()).decode('ascii')


class TestExtrasUpscalerName(unittest.IsolatedAsyncioTestCase):
    single = '/sdapi/v1/extra-single-image'
    batch = '/sdapi/v1/extra-batch-images'

    def setUp(self):
        self.upscalers = [SimpleNamespace(name=name) for name in ('None', 'Resize Lanczos', 'Resize Nearest')]
        self.enterContext(patch.object(shared, 'sd_upscalers', self.upscalers))
        self.refresh = self.enterContext(patch.object(modelloader, 'load_upscalers')) # do not rescan the real upscaler classes
        self.run_extras = self.enterContext(patch.object(postprocessing, 'run_extras', return_value=([Image.new('RGB', (8, 8))], None, 'info', {})))

    async def post(self, path, **fields):
        self.run_extras.reset_mock() # judge each request on its own calls, not on those of an earlier sub-test
        process = APIProcess(Lock())
        app = FastAPI()
        app.add_api_route(self.single, process.extras_single_image_api, methods=['POST'], response_model=models.ResProcessImage)
        app.add_api_route(self.batch, process.extras_batch_images_api, methods=['POST'], response_model=models.ResProcessBatch)
        images = {'imageList': [{'data': encode_image(), 'name': 'a.png'}]} if path == self.batch else {'image': encode_image()}
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url='http://test') as client:
            return await client.post(path, json={'upscaling_resize': 2, **images, **fields})

    def names_passed_on(self):
        kwargs = self.run_extras.call_args.kwargs
        return kwargs['extras_upscaler_1'], kwargs['extras_upscaler_2']

    async def test_unknown_primary_is_a_client_error(self):
        for path in (self.single, self.batch):
            with self.subTest(path=path):
                response = await self.post(path, upscaler_1='No Such Upscaler')
                self.assertEqual(response.status_code, 400, response.text[:200])
                self.assertIn('Resize Lanczos', response.json()['detail'])
                self.run_extras.assert_not_called()
        self.refresh.assert_not_called()

    async def test_unknown_secondary_is_a_client_error(self):
        for path in (self.single, self.batch):
            for fields in ({'extras_upscaler_2_visibility': 0.5}, {'script_args': {'Upscale': {'upscaler_2_visibility': 1}}}):
                with self.subTest(path=path, fields=fields):
                    response = await self.post(path, upscaler_1='Resize Lanczos', upscaler_2='No Such Upscaler', **fields)
                    self.assertEqual(response.status_code, 400, response.text[:200])
                    self.run_extras.assert_not_called()
        self.refresh.assert_not_called()

    async def test_upscale_script_overrides_take_precedence(self):
        response = await self.post(self.single, script_args={'Upscale': {'upscaler_1_name': 'No Such Upscaler'}})
        self.assertEqual(response.status_code, 400, response.text[:200])
        self.run_extras.assert_not_called()
        response = await self.post(self.single, upscaler_1='No Such Upscaler', script_args={'Upscale': {'upscaler_1_name': 'resize lanczos', 'upscale_by': 3}})
        self.assertEqual(response.status_code, 200, response.text[:200])
        self.assertEqual(self.names_passed_on(), ('Resize Lanczos', 'None'))
        self.assertEqual(self.run_extras.call_args.kwargs['script_args']['Upscale'], {'upscale_by': 3})

    async def test_case_variant_gets_the_canonical_name(self):
        response = await self.post(self.single, upscaler_1='resize lanczos', upscaler_2='RESIZE NEAREST', extras_upscaler_2_visibility=0.5)
        self.assertEqual(response.status_code, 200, response.text[:200])
        self.assertEqual(self.names_passed_on(), ('Resize Lanczos', 'Resize Nearest'))

    async def test_listed_names_are_unchanged(self):
        self.upscalers.insert(0, SimpleNamespace(name='resize lanczos'))
        for path in (self.single, self.batch):
            with self.subTest(path=path):
                response = await self.post(path, upscaler_1='Resize Lanczos', upscaler_2='Resize Nearest', extras_upscaler_2_visibility=0.5)
                self.assertEqual(response.status_code, 200, response.text[:200])
                self.assertEqual(self.names_passed_on(), ('Resize Lanczos', 'Resize Nearest'))
        self.refresh.assert_not_called()

    async def test_none_and_inactive_secondary_are_unchanged(self):
        cases = [
            ({}, ('None', 'None')),
            ({'upscaler_1': 'None', 'upscaler_2': 'None'}, ('None', 'None')),
            ({'upscaler_1': 'Resize Lanczos', 'upscaler_2': 'None'}, ('Resize Lanczos', 'None')),
            ({'upscaler_1': 'Resize Lanczos', 'upscaler_2': 'Resize Nearest', 'extras_upscaler_2_visibility': 0}, ('Resize Lanczos', 'Resize Nearest')),
            ({'upscaler_1': 'Resize Lanczos', 'upscaler_2': 'No Such Upscaler', 'extras_upscaler_2_visibility': 0}, ('Resize Lanczos', 'No Such Upscaler')),
            ({'upscaler_1': 'None', 'upscaler_2': 'No Such Upscaler', 'extras_upscaler_2_visibility': 0.5}, ('None', 'No Such Upscaler')),
            ({'upscaler_1': ''}, ('', 'None')),
            ({'upscaler_1': 'Resize Lanczos', 'upscaler_2': ''}, ('Resize Lanczos', '')),
        ]
        for fields, expected in cases:
            with self.subTest(fields=fields):
                response = await self.post(self.single, **fields)
                self.assertEqual(response.status_code, 200, response.text[:200])
                self.assertEqual(self.names_passed_on(), expected)
        self.refresh.assert_not_called()


if __name__ == '__main__':
    unittest.main()
