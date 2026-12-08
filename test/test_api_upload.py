import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi import FastAPI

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


if __name__ == '__main__':
    unittest.main()
