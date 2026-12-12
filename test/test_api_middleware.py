import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import FastAPI

from modules.api import middleware


class TestCrossOriginMiddleware(unittest.IsolatedAsyncioTestCase):
    def make_app(self, cors_origins='', cors_regex=None):
        app = FastAPI()
        calls = []

        async def update():
            calls.append(True)
            return {'ok': True}

        app.add_api_route('/update', update, methods=['POST'])
        middleware.setup_middleware(app, SimpleNamespace(
            cors_origins=cors_origins,
            cors_regex=cors_regex,
            subpath=None,
            api_log=False,
        ))
        return app, calls

    async def test_rejects_cross_origin_state_changes(self):
        app, calls = self.make_app()
        transport = httpx.ASGITransport(app=app)
        with patch.object(middleware, 'validate_request'), patch.object(middleware, 'validate_log', return_value=True):
            async with httpx.AsyncClient(transport=transport, base_url='http://127.0.0.1') as client:
                response = await client.post('/update', headers={
                    'Origin': 'http://attacker.example',
                    'Sec-Fetch-Site': 'cross-site',
                })
                self.assertEqual(response.status_code, 403)
                self.assertEqual(calls, [])

                response = await client.post('/update', headers={
                    'Origin': 'http://127.0.0.1',
                    'Sec-Fetch-Site': 'same-origin',
                })
                self.assertEqual(response.status_code, 200)

                response = await client.post('/update')
                self.assertEqual(response.status_code, 200)

    async def test_allows_configured_cross_origin(self):
        app, calls = self.make_app(cors_origins='http://trusted.example')
        transport = httpx.ASGITransport(app=app)
        with patch.object(middleware, 'validate_request'), patch.object(middleware, 'validate_log', return_value=True):
            async with httpx.AsyncClient(transport=transport, base_url='http://127.0.0.1') as client:
                response = await client.post('/update', headers={
                    'Origin': 'http://trusted.example',
                    'Sec-Fetch-Site': 'cross-site',
                })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(calls, [True])

    async def test_allows_configured_origin_regex(self):
        app, calls = self.make_app(cors_regex=r'https://trusted\.example')
        transport = httpx.ASGITransport(app=app)
        with patch.object(middleware, 'validate_request'), patch.object(middleware, 'validate_log', return_value=True):
            async with httpx.AsyncClient(transport=transport, base_url='http://127.0.0.1') as client:
                response = await client.post('/update', headers={
                    'Origin': 'https://trusted.example',
                    'Sec-Fetch-Site': 'cross-site',
                })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(calls, [True])


if __name__ == '__main__':
    unittest.main()
