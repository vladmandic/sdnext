import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from modules import shared
from modules.api import gallery


class FakeApi:
    """Minimal stand-in for modules.api.api.Api; gallery.register_api only needs app, credentials and add_api_route."""

    def __init__(self, app):
        self.app = app
        self.credentials = {}

    def add_api_route(self, path, fn, **kwargs):
        self.app.add_api_route(path, fn, **kwargs)


class TestAPIGalleryWS(unittest.TestCase):
    ws_path = '/sdapi/v1/browser/files'

    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory(suffix='-gallery')
        self.addCleanup(temp_dir.cleanup)
        root = Path(temp_dir.name).resolve()
        self.working_dir = root / 'working'
        self.data_dir = root / 'data'
        self.private_dir = root / 'private'
        for folder in (self.working_dir, self.data_dir, self.private_dir):
            folder.mkdir()
        gallery_dir = self.working_dir / 'gallery'
        gallery_dir.mkdir()
        (gallery_dir / 'image.png').write_bytes(b'x')
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.working_dir)

        demo = SimpleNamespace(allowed_paths=[str(self.working_dir)])
        opts = SimpleNamespace(
            outdir_samples=str(self.data_dir),
            outdir_grids=str(self.data_dir),
            outdir_txt2img_samples='outputs/text',
            outdir_img2img_samples='outputs/img2img-image',
            outdir_control_samples='outputs/control',
            outdir_extras_samples='outputs/extras',
            outdir_save='outputs/saved',
            outdir_video='outputs/video',
            outdir_init_images='outputs/init-images',
            outdir_txt2img_grids='outputs/grids',
            outdir_img2img_grids='outputs/grids',
            outdir_control_grids='outputs/grids',
            browser_folders='',
        )
        cmd_opts = SimpleNamespace(cors_origins=None, cors_regex=None, auth_file=None)
        for patcher in (
            patch.object(shared, 'demo', demo),
            patch.object(shared, 'opts', opts),
            patch.object(shared, 'cmd_opts', cmd_opts),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

        app = FastAPI()
        gallery.register_api(FakeApi(app))
        self.client = TestClient(app)
        self.gallery_dir = str(gallery_dir)

    def collect(self, ws):
        messages = []
        while True:
            message = ws.receive_text()
            if message == '#END#':
                break
            messages.append(message)
        return messages

    def assertListsGallery(self, messages):
        self.assertTrue(any('##F##image.png' in message for message in messages), messages)

    def test_ws_lists_allowed_folder(self):
        with self.client.websocket_connect(self.ws_path, headers={'origin': 'http://testserver'}) as ws:
            ws.send_text(self.gallery_dir)
            messages = self.collect(ws)
        self.assertListsGallery(messages)

    def test_ws_allows_missing_origin(self):
        # non-browser clients do not send an Origin header; no cross-site context applies
        with self.client.websocket_connect(self.ws_path, headers={}) as ws:
            ws.send_text(self.gallery_dir)
            messages = self.collect(ws)
        self.assertListsGallery(messages)

    def test_ws_allows_configured_cors_origin(self):
        with patch.object(shared.cmd_opts, 'cors_origins', 'https://allowed.example'):
            with self.client.websocket_connect(self.ws_path, headers={'origin': 'https://allowed.example'}) as ws:
                ws.send_text(self.gallery_dir)
                messages = self.collect(ws)
        self.assertListsGallery(messages)

    def test_ws_rejects_cross_origin(self):
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect(self.ws_path, headers={'origin': 'https://evil.example'}):
                pass

    def test_ws_rejects_folder_outside_allowed(self):
        with self.client.websocket_connect(self.ws_path, headers={'origin': 'http://testserver'}) as ws:
            ws.send_text(str(self.private_dir))
            with self.assertRaises(WebSocketDisconnect):
                ws.receive_text()


if __name__ == '__main__':
    unittest.main()
