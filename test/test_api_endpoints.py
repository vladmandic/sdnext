import json
import tempfile
import unittest
from pathlib import Path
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


class TestAPICheckpoint(unittest.IsolatedAsyncioTestCase):
    path = '/sdapi/v1/checkpoint'

    async def asyncSetUp(self):
        from modules import devices, sd_checkpoint, sd_models, shared_state
        from modules.api import options
        from modules.modeldata import model_data
        self.model_data = model_data
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = directory / 'config.json'
        self.enterContext(patch.multiple(shared.opts, filename=str(self.config), secretsfn=str(directory / 'secrets.json'), save=shared.opts.save_atomic))
        self.current = sd_checkpoint.CheckpointInfo('current-file', name='Current checkpoint')
        self.replacement = sd_checkpoint.CheckpointInfo('replacement-file', name='Replacement checkpoint')
        self.enterContext(patch.multiple(sd_checkpoint, checkpoints_list={}, checkpoint_aliases={}))
        self.current.register()
        self.replacement.register()
        self.enterContext(patch.dict(
            shared.opts.data, sd_model_checkpoint=self.current.title, sd_checkpoint_autodownload=False,
            sd_unet='Default', sd_unet_secondary='Default', sd_text_encoder='Default', cuda_dtype='Auto', samples_save=False,
        ))
        self.active = SimpleNamespace(sd_checkpoint_info=self.current)
        self.enterContext(patch.object(shared, 'state', shared_state.State()))
        self.enterContext(patch.object(model_data, 'sd_model', self.active))
        self.enterContext(patch.object(sd_models, 'move_model'))
        self.unload = self.enterContext(patch.object(sd_models, 'unload_model_weights', side_effect=self.unload_stub))
        self.load = self.enterContext(patch.object(sd_models, 'load_diffuser', side_effect=self.load_stub))
        self.set_dtype = self.enterContext(patch.object(devices, 'set_dtype'))
        app = FastAPI()
        app.add_api_route(self.path, endpoints.set_checkpoint, methods=['POST'], response_model=models.ResCheckpoint)
        options.register_api(app)
        transport = httpx.ASGITransport(app=app)
        self.client = await self.enterAsyncContext(httpx.AsyncClient(transport=transport, base_url='http://test'))

    def unload_stub(self, op):
        if op == 'model':
            self.model_data.sd_model = None

    def load_stub(self, info, op, revision): # pylint: disable=unused-argument
        self.model_data.sd_model = SimpleNamespace(sd_checkpoint_info=info)

    def saved_checkpoint(self):
        return json.loads(self.config.read_text(encoding='utf-8'))['sd_model_checkpoint']

    def assert_ok(self, response, ok):
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {'ok': ok})

    async def test_unknown_checkpoint_keeps_model_and_setting(self):
        shared.opts.save()
        response = await self.client.post(self.path, params={'sd_model_checkpoint': 'missing-checkpoint'})
        self.assert_ok(response, ok=False)
        self.assertEqual(shared.opts.sd_model_checkpoint, self.current.title)
        self.assertIs(self.model_data.sd_model, self.active)
        saved = await self.client.post('/sdapi/v1/options', json={'samples_save': True})
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertEqual(self.saved_checkpoint(), self.current.title)

    async def test_unknown_checkpoint_skips_force_and_dtype(self):
        response = await self.client.post(self.path, json={'model_name': 'missing-checkpoint', 'force': True, 'dtype': 'FP32'})
        self.assert_ok(response, ok=False)
        self.unload.assert_not_called()
        self.set_dtype.assert_not_called()
        self.assertEqual(shared.opts.cuda_dtype, 'Auto')

    async def test_known_alias_loads_and_records_canonical_title(self):
        response = await self.client.post(self.path, json={'sd_model_checkpoint': self.replacement.filename})
        self.assert_ok(response, ok=True)
        self.load.assert_called_once_with(self.replacement, op='model', revision=None)
        self.assertEqual(shared.opts.sd_model_checkpoint, self.replacement.title)

    async def test_none_sentinel_still_unloads(self):
        response = await self.client.post(self.path, json={'model_name': 'None'})
        self.assert_ok(response, ok=False)
        self.assertIsNone(self.model_data.sd_model)
        self.assertEqual(shared.opts.sd_model_checkpoint, 'None')


if __name__ == '__main__':
    unittest.main()
