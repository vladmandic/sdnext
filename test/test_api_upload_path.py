import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import FastAPI

from modules import shared
from modules.api import upload


class TestAPIUploadPath(unittest.IsolatedAsyncioTestCase):
    payload = b'upload test'
    filename = 'upload.bin'

    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory(suffix='-upload')
        self.addCleanup(temp_dir.cleanup)
        root = Path(temp_dir.name).resolve()
        self.working_dir = root / 'working'
        self.data_dir = root / 'data'
        self.working_dir.mkdir()
        self.data_dir.mkdir()
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.working_dir)

        demo = SimpleNamespace(allowed_paths=[str(self.working_dir), str(self.data_dir)])
        for patcher in (
            patch.multiple(upload.paths, script_path=str(self.working_dir), data_path=str(self.data_dir)),
            patch.object(shared, 'demo', demo),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

        app = FastAPI()
        upload.register_api(app)
        self.transport = httpx.ASGITransport(app=app)

    async def put_file(self, path):
        async with httpx.AsyncClient(transport=self.transport, base_url='http://test') as client:
            return await client.put('/sdapi/v1/upload', headers={'filename': self.filename, 'path': str(path)}, content=self.payload)

    async def test_upload_to_data_only_directory(self):
        folder = self.data_dir / 'uploads'
        folder.mkdir()
        response = await self.put_file(folder.name)
        self.assertEqual(response.status_code, 200, response.text)
        target = folder / self.filename
        self.assertEqual(response.json()['output'], str(target))
        self.assertEqual(target.read_bytes(), self.payload)

    async def test_rejects_working_directory_only(self):
        folder = self.working_dir / 'uploads'
        folder.mkdir()
        response = await self.put_file(folder.name)
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()['detail'], 'Invalid path')

    async def test_rejects_rewritten_upload_directory(self):
        (self.data_dir / 'uploads').mkdir()
        response = await self.put_file('uploads_')
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()['detail'], 'Invalid path')
        self.assertFalse((self.data_dir / 'uploads' / self.filename).exists())

    async def test_rejects_rewritten_data_directory(self):
        data_dir = self.data_dir / 'my  data'
        for root in (data_dir, self.data_dir / 'my data'):
            (root / 'uploads').mkdir(parents=True)
        with patch.object(upload.paths, 'data_path', str(data_dir)):
            response = await self.put_file('uploads')
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()['detail'], 'Invalid path')
        self.assertFalse((self.data_dir / 'my data' / 'uploads' / self.filename).exists())

    async def test_rejects_absolute_path(self):
        folder = self.data_dir / 'uploads'
        folder.mkdir()
        response = await self.put_file(folder)
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()['detail'], 'Invalid path')

    async def test_rejects_protected_folder(self):
        folder = self.data_dir / 'scripts'
        folder.mkdir()
        (self.working_dir / folder.name).mkdir()
        response = await self.put_file(folder.name)
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()['detail'], 'Uploads to executable folders are not allowed')

    async def test_rejects_venv_folder(self):
        folder = self.data_dir / 'venv'
        folder.mkdir()
        (self.working_dir / folder.name).mkdir()
        response = await self.put_file(folder.name)
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()['detail'], 'Uploads to executable folders are not allowed')
        self.assertFalse((folder / self.filename).exists())


if __name__ == '__main__':
    unittest.main()
