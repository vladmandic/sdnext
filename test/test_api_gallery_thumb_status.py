import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from modules import shared
from modules.api import gallery


class TestGalleryThumbStatus(unittest.TestCase):
    route = '/sdapi/v1/browser/thumb'

    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory(suffix='-gallery-thumb')))
        self.image_path = self.folder / 'image.png'
        with Image.new('RGB', (32, 24), 'red') as image:
            image.save(self.image_path, compress_level=0)  # exceed the thumbnailer's 1 KiB minimum

        self.enterContext(patch.object(shared, 'demo', SimpleNamespace(allowed_paths=[str(self.folder)])))
        app = FastAPI()
        gallery.register_api(SimpleNamespace(app=app, credentials={}, add_api_route=app.add_api_route))
        self.client = self.enterContext(TestClient(app))

    def test_missing_file_returns_404(self):
        response = self.client.get(self.route, params={'file': str(self.folder / 'missing.png')})
        self.assertEqual(response.status_code, 404, response.text)
        self.assertTrue(response.json()['error'].startswith('404: file not found: '))

    def test_empty_name_returns_400(self):
        response = self.client.get(self.route, params={'file': ''})
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json(), {'error': '400: file path is required'})

    def test_valid_image_returns_thumbnail(self):
        response = self.client.get(self.route, params={'file': str(self.image_path)})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()['data'].startswith('data:image/jpeg;base64,'))

    def test_unexpected_error_returns_500(self):
        with patch.object(gallery, 'is_video_file', side_effect=RuntimeError('thumbnail failure')):
            response = self.client.get(self.route, params={'file': str(self.image_path)})
        self.assertEqual(response.status_code, 500, response.text)
        self.assertEqual(response.json(), {'error': 'thumbnail failure'})


if __name__ == '__main__':
    unittest.main()
