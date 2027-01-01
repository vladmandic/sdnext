import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from fastapi.exceptions import HTTPException

from modules.api import upload


class TestAPIUploadPut(unittest.IsolatedAsyncioTestCase):
    chunks = (b'\x00' * 2048, b'a' * 2048, b'b' * 2048, b'\xff' * 2048)
    body = b''.join(chunks)

    async def assert_put_stores_body(self, content):
        app = FastAPI()
        app.add_api_route('/sdapi/v1/upload', upload.put_upload, methods=['PUT'], response_model=upload.ResUpload)
        transport = httpx.ASGITransport(app=app)
        with tempfile.TemporaryDirectory() as work_dir:
            target = Path(work_dir) / 'out.bin'
            with patch.object(upload, 'check_file', return_value=str(target)):
                async with httpx.AsyncClient(transport=transport, base_url='http://test') as client:
                    response = await asyncio.wait_for(client.put('/sdapi/v1/upload', headers={'filename': target.name}, content=content), timeout=5)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()['size'], len(self.body))
            self.assertEqual(target.read_bytes(), self.body)

    async def test_put_body_in_one_chunk(self):
        await self.assert_put_stores_body(self.body)

    async def test_put_body_in_several_chunks(self):
        request_loop = asyncio.get_running_loop()
        read_loops = []

        async def content():
            for chunk in self.chunks:
                await asyncio.sleep(0)
                read_loops.append(asyncio.get_running_loop())
                yield chunk

        await self.assert_put_stores_body(content())
        self.assertEqual(read_loops, [request_loop] * len(self.chunks), 'upload body read outside the request loop')


class TestCheckFile(unittest.TestCase):
    def test_rejects_executable_folders(self):
        protected_folders = ('venv', 'extensions', 'extensions-builtin', 'scripts', 'modules', 'pipelines')
        with tempfile.TemporaryDirectory() as root:
            with patch.object(upload.paths, 'script_path', root), patch.object(upload.paths, 'data_path', root):
                with patch.object(upload.os.path, 'isdir', return_value=True):
                    for folder in protected_folders:
                        with self.subTest(folder=folder), self.assertRaises(HTTPException) as exc:
                            upload.check_file('upload.bin', folder, '')
                        self.assertEqual(exc.exception.status_code, 400)
                        self.assertEqual(exc.exception.detail, 'Uploads to executable folders are not allowed')

    def test_rejects_case_variants_of_executable_folders(self):
        with tempfile.TemporaryDirectory() as root:
            with patch.object(upload.paths, 'script_path', root), patch.object(upload.paths, 'data_path', root):
                with patch.object(upload.os.path, 'isdir', return_value=True):
                    with self.assertRaises(HTTPException):
                        upload.check_file('upload.bin', 'Scripts', '')

    def test_rejects_python_environment_prefix(self):
        with tempfile.TemporaryDirectory() as root:
            env = Path(root) / 'myenv'
            (env / 'lib').mkdir(parents=True)
            with patch.object(upload.paths, 'script_path', root), patch.object(upload.paths, 'data_path', root), patch.object(upload.sys, 'prefix', str(env)):
                with patch.object(upload.os.path, 'isdir', return_value=True):
                    with self.assertRaises(HTTPException) as exc:
                        upload.check_file('upload.bin', 'myenv/lib', '')
                    self.assertEqual(exc.exception.status_code, 400)
                    self.assertEqual(exc.exception.detail, 'Uploads to executable folders are not allowed')

    def test_allows_other_folders(self):
        with tempfile.TemporaryDirectory() as root:
            target = str(Path(root) / 'uploads' / 'upload.bin')
            with patch.object(upload.paths, 'script_path', root), patch.object(upload.paths, 'data_path', root):
                with patch.object(upload.os.path, 'isdir', return_value=True), patch('modules.api.helpers.validate_path', return_value=target):
                    self.assertEqual(upload.check_file('upload.bin', 'uploads', ''), target)

    def test_allows_other_folders_when_prefix_is_data_root(self):
        with tempfile.TemporaryDirectory() as root:
            target = str(Path(root) / 'uploads' / 'upload.bin')
            with patch.object(upload.paths, 'script_path', root), patch.object(upload.paths, 'data_path', root), patch.object(upload.sys, 'prefix', root):
                with patch.object(upload.os.path, 'isdir', return_value=True), patch('modules.api.helpers.validate_path', return_value=target):
                    self.assertEqual(upload.check_file('upload.bin', 'uploads', ''), target)


if __name__ == '__main__':
    unittest.main()
