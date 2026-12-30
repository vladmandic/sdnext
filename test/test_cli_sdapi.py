"""Offline tests for the CLI HTTP response helpers."""

import json
import ssl
import sys
import unittest
import warnings
from http import HTTPStatus
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

# Keep the CLI's import-time settings out of the rest of the test suite.
with (
    patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'cli'), *sys.path]),
    patch.object(ssl, 'create_default_context', ssl.create_default_context),
    patch('asyncio.set_event_loop_policy'),
    patch('logging.basicConfig'),
    warnings.catch_warnings(),
):
    import sdapi


API_URL = 'http://127.0.0.1:7860'
PROGRESS = '/sdapi/v1/progress?skip_current_image=true'
INTERRUPT = '/sdapi/v1/interrupt'
PROGRESS_BODY = b'{"state":{"job_count":1}}'


def async_response(endpoint, status, body=b''):
    response = MagicMock(spec=sdapi.aiohttp.ClientResponse, status=status, reason=HTTPStatus(status).phrase, url=f'{API_URL}{endpoint}')
    response.__aenter__.return_value = response
    response.read.return_value = body
    response.json.side_effect = lambda: json.loads(body)
    return response


def sync_response(endpoint, status, body=b''):
    return Mock(spec=sdapi.requests.Response, status_code=status, reason=HTTPStatus(status).phrase, url=f'{API_URL}{endpoint}', content=body, json=Mock(side_effect=lambda: json.loads(body)))


class TestCLIHTTPResponses(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.object(sdapi, 'sess', None))
        self.enterContext(patch.object(sdapi, 'quiet', False))

    async def test_interrupt_accepts_204_without_logging_an_error(self):
        client = MagicMock(spec=sdapi.aiohttp.ClientSession, closed=False)
        client.get.return_value = async_response(PROGRESS, 200, PROGRESS_BODY)
        client.post.return_value = async_response(INTERRUPT, 204)
        with patch.object(sdapi, 'session', return_value=client), patch('asyncio.sleep'), self.assertNoLogs(sdapi.log, level='ERROR'):
            self.assertEqual(await sdapi.interrupt(), {})
        client.post.assert_called_once_with(url=INTERRUPT, json=None, verify_ssl=False)
        client.post.return_value.json.assert_not_called()

    def test_interruptsync_accepts_204_without_logging_an_error(self):
        with (
            patch.object(sdapi.requests, 'get', return_value=sync_response(PROGRESS, 200, PROGRESS_BODY)),
            patch.object(sdapi.requests, 'post', return_value=sync_response(INTERRUPT, 204)) as post,
            self.assertNoLogs(sdapi.log, level='ERROR'),
        ):
            self.assertEqual(sdapi.interruptsync(), {})
        post.assert_called_once()
        self.assertEqual(post.call_args.args[0], f'{sdapi.sd_url}{INTERRUPT}')
        post.return_value.json.assert_not_called()

    def test_getsync_preserves_json_and_accepts_empty_200(self):
        for body, expected in ((b'["entry"]', ['entry']), (b'null', {}), (b'', {})):
            response = sync_response('/sdapi/v1/log', 200, body)
            with self.subTest(body=body), patch.object(sdapi.requests, 'get', return_value=response), self.assertNoLogs(sdapi.log, level='ERROR'):
                self.assertEqual(sdapi.getsync('/sdapi/v1/log'), expected)

    async def test_response_status_codes(self):
        endpoint = '/sdapi/v1/scheduler/tasks/1/execute'
        for status in (302, 404, 503):
            with self.subTest(status=status), self.assertLogs(sdapi.log, level='ERROR') as logs:
                expected = {'error': status, 'reason': HTTPStatus(status).phrase, 'url': f'{API_URL}{endpoint}'}
                self.assertEqual(await sdapi.result(async_response(endpoint, status)), expected)
                self.assertEqual(sdapi.resultsync(sync_response(endpoint, status)), expected)
                self.assertEqual([record.msg['request error'] for record in logs.records], [status, status])

        body = b'{"task_id":1,"status":"scheduled"}'
        with self.assertNoLogs(sdapi.log, level='ERROR'):
            self.assertEqual(await sdapi.result(async_response(endpoint, 202, body)), json.loads(body))
            self.assertEqual(sdapi.resultsync(sync_response(endpoint, 202, body)), json.loads(body))


if __name__ == '__main__':
    unittest.main()
