import base64
import io
import unittest
from threading import Lock
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from modules.api import dlss


class TestAPIDLSS(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        dlss.register_api(SimpleNamespace(queue_lock=Lock(), add_api_route=app.add_api_route))
        self.client = self.enterContext(TestClient(app))
        self.runner = self.enterContext(patch('scripts.dlss.dlss_run.dlss_run', return_value=None))
        with io.BytesIO() as buffer:
            Image.new('RGB', (4, 4)).save(buffer, format='PNG')
            self.image = base64.b64encode(buffer.getvalue()).decode('ascii')

    def post(self, operations, **inputs):
        return self.client.post('/sdapi/v1/dlss', json={'dlss_enabled': operations, **inputs})

    def test_invalid_selection_returns_422(self):
        choices = 'NeuralRender, SuperRes, FrameGen'
        for operations, detail in (
            (['Unrecognized'], choices), ([' s '], choices), (', ,', choices),
            ('FrameGen', 'at least two frames'), (['Super Frame', 'Unrecognized'], 'at least two frames'),
        ):
            with self.subTest(operations=operations):
                response = self.post(operations, image=self.image)
                self.assertEqual(response.status_code, 422, response.text)
                self.assertIn(detail, response.json()['detail'])
        self.runner.assert_not_called()

    def test_supported_selection_reaches_the_runner(self):
        self.runner.side_effect = lambda _p, pp, **_kwargs: pp
        for operations in (['sUpErReS'], ' N , s ', ['SuperRes', 'FrameGen'], ['Neural Frame'], ['Unrecognized', 'vsr']):
            with self.subTest(operations=operations):
                response = self.post(operations, image=self.image)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(self.runner.call_args.kwargs['dlss_enabled'], operations)
        response = self.post(' fg ', video=__file__) # the stub only needs an existing path
        self.assertEqual(response.status_code, 200, response.text)


if __name__ == '__main__':
    unittest.main()
