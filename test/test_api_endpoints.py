import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from pydantic import TypeAdapter, ValidationError

from modules import shared
from modules.api import endpoints, models, server


class TestAPICommandFlags(unittest.IsolatedAsyncioTestCase):
    path = '/sdapi/v1/cmd-flags'

    def make_app(self):
        app = FastAPI()
        app.add_api_route(self.path, server.get_cmd_flags, methods=['GET'], response_model=models.FlagsModel)
        return app

    async def test_cmd_flags_returns_parsed_port(self):
        transport = httpx.ASGITransport(app=self.make_app(), raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url='http://test') as client:
            response = await client.get(self.path)
        self.assertEqual(response.status_code, 200, response.text[:300])
        flags = response.json()
        self.assertIs(type(flags['port']), int)
        self.assertEqual(flags['port'], shared.cmd_opts.port)
        self.assertEqual(flags['data_dir'], shared.cmd_opts.data_dir)

    def test_cmd_flags_openapi_declares_integer_port(self):
        schema = self.make_app().openapi()
        response = schema['paths'][self.path]['get']['responses']['200']['content']['application/json']['schema']
        properties = schema['components']['schemas'][response['$ref'].rsplit('/', 1)[-1]]['properties']
        self.assertEqual(properties['port']['type'], 'integer')
        self.assertEqual(properties['data_dir']['type'], 'string')


class TestAPILog(unittest.IsolatedAsyncioTestCase):
    path = '/sdapi/v1/log'

    async def assert_post_log(self, payload, expected_line):
        app = FastAPI()
        app.add_api_route(self.path, server.post_log, methods=['POST'], status_code=204)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        with self.assertLogs(server.log, level='INFO') as captured:
            async with httpx.AsyncClient(transport=transport, base_url='http://test') as client:
                response = await client.post(self.path, json=payload)
            self.assertEqual(response.status_code, 204, response.text)
        self.assertEqual([record.getMessage() for record in captured.records], [expected_line])

    async def test_json_object(self):
        await self.assert_post_log({'message': 'x', 'json': {'a': 1}}, "UI x: {'a': 1}")

    async def test_multiline_json_object(self):
        await self.assert_post_log(
            {'message': 'line one\nline two', 'json': {'a': 'line  one\nline two'}},
            "UI line one line two: {'a': 'line  one\\nline two'}",
        )

    async def test_empty_json_object(self):
        await self.assert_post_log({'message': 'x', 'json': {}}, 'UI x: {}')


class TestAPIEnumerators(unittest.TestCase):
    def test_schedulers_list_concrete_entries(self):
        schedulers = endpoints.get_schedulers()
        names = {scheduler['name'] for scheduler in schedulers}
        self.assertIn('Euler', names)
        self.assertEqual([scheduler['name'] for scheduler in schedulers if scheduler['cls'] is None], [])
        self.assertEqual(names & {'Default', '── Euler ──', 'Same as primary'}, set())

    def test_schedulers_match_response_model(self):
        schedulers = endpoints.get_schedulers()
        try:
            TypeAdapter(list[models.ItemScheduler]).validate_python(schedulers)
        except ValidationError as error:
            self.fail(f'Invalid scheduler response: {error}')


class TestAPIExtraNetworkDetail(unittest.IsolatedAsyncioTestCase):
    path = '/sdapi/v1/extra-network-detail'

    async def get_detail(self, page, name):
        lora_page = SimpleNamespace(name='lora', items=[{'name': 'subdir/model.v1', 'filename': '/models/lora/subdir/model.v1.safetensors'}])
        app = FastAPI()
        app.add_api_route(self.path, endpoints.get_extra_network_detail, methods=['GET'], response_model=models.ItemExtraNetworkFull)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        with patch.object(shared, 'extra_networks', [lora_page]):
            async with httpx.AsyncClient(transport=transport, base_url='http://test') as client:
                return await client.get(self.path, params={'page': page, 'name': name})

    async def test_known_item_returns_detail(self):
        response = await self.get_detail('LORA', 'SUBDIR/MODEL.V1')
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body['name'], 'subdir/model.v1')
        self.assertEqual(body['type'], 'lora')
        self.assertEqual(body['filename'], '/models/lora/subdir/model.v1.safetensors')

    async def test_unknown_item_returns_404(self):
        response = await self.get_detail('lora', 'model_v1')
        self.assertEqual(response.status_code, 404, response.text)
        self.assertEqual(response.json()['detail'], "Extra network 'model_v1' not found on page 'lora'")

    async def test_unknown_page_returns_404(self):
        response = await self.get_detail('missing', 'subdir/model.v1')
        self.assertEqual(response.status_code, 404, response.text)
        self.assertEqual(response.json()['detail'], "Extra network 'subdir/model.v1' not found on page 'missing'")


if __name__ == '__main__':
    unittest.main()
