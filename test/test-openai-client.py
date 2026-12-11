"""Offline tests for the OpenAI-compatible client request contract."""

import ast
import base64
import io
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch
import httpx


root = Path(__file__).resolve().parent.parent


def load_client_functions(opts, logger):
    source = (root / 'modules/caption/openai_client.py').read_text(encoding='utf8')
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in {'_completion_url', '_unsupported_reasoning_effort', '_request_completion', 'predict'}]
    namespace = {
        'MAX_ATTEMPTS': 3,
        'REQUEST_TIMEOUT': 180,
        'RETRY_BACKOFF': 1,
        'base64': base64,
        'httpx': httpx,
        'io': io,
        'log': logger,
        'shared': SimpleNamespace(opts=opts),
        'time': time,
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), 'modules/caption/openai_client.py', 'exec'), namespace) # pylint: disable=exec-used
    return namespace


class FakeImage:
    def convert(self, _mode):
        return self

    def save(self, stream, format):
        self.format = format
        stream.write(b'image-data')


class OpenAIClientTests(unittest.TestCase):
    def setUp(self):
        self.opts = SimpleNamespace(
            openai_endpoint='http://localhost:1234/v1',
            openai_api_key='',
            openai_model='',
            caption_vlm_system='default system',
        )
        self.logger = Mock()
        self.client = load_client_functions(self.opts, self.logger)

    def test_completion_url_accepts_base_and_full_endpoint(self):
        cases = [
            ('http://localhost:1234', 'http://localhost:1234/v1/chat/completions'),
            ('http://localhost:1234/v1/', 'http://localhost:1234/v1/chat/completions'),
            ('http://localhost:1234/v1/chat/completions', 'http://localhost:1234/v1/chat/completions'),
        ]
        for endpoint, expected in cases:
            with self.subTest(endpoint=endpoint):
                self.assertEqual(self.client['_completion_url'](endpoint), expected)

    def test_predict_omits_empty_auth_and_model_and_sends_image(self):
        response = Mock(is_error=False, status_code=200)
        response.json.return_value = {'choices': [{'message': {'content': ' caption '}}]}
        with patch.object(httpx, 'post', return_value=response) as post:
            result = self.client['predict']('Describe', FakeImage(), 'OpenAI client', '', '', False, {'temperature': 0.2})

        self.assertEqual(result, 'caption')
        args, kwargs = post.call_args
        self.assertEqual(args[0], 'http://localhost:1234/v1/chat/completions')
        self.assertEqual(kwargs['headers'], {})
        self.assertEqual(kwargs['timeout'], 180)
        self.assertNotIn('model', kwargs['json'])
        self.assertEqual(kwargs['json']['messages'][0]['content'], 'default system')
        content = kwargs['json']['messages'][1]['content']
        self.assertEqual(content[1]['text'], 'Describe')
        self.assertEqual(content[0]['image_url']['url'], f'data:image/jpeg;base64,{base64.b64encode(b"image-data").decode()}')

    def test_predict_adds_configured_auth_model_and_reasoning_effort(self):
        self.opts.openai_api_key = 'secret'
        self.opts.openai_model = 'local-vlm'
        response = Mock(is_error=False, status_code=200)
        response.json.return_value = {'choices': [{'message': {'content': 'ok'}}]}
        with patch.object(httpx, 'post', return_value=response) as post:
            result = self.client['predict']('Hello', None, 'OpenAI client', 'system', '', False, {})

        self.assertEqual(result, 'ok')
        request = post.call_args.kwargs
        self.assertEqual(request['headers'], {'Authorization': 'Bearer secret'})
        self.assertEqual(request['json']['model'], 'local-vlm')
        self.assertEqual(request['json']['reasoning_effort'], 'low')
        debug_message = self.logger.debug.call_args.args[0]
        self.assertIn('provider="http://localhost:1234/v1"', debug_message)
        self.assertIn('model="local-vlm"', debug_message)
        self.assertRegex(debug_message, r'time=\d+\.\d{2}s')

    def test_predict_returns_and_logs_request_errors(self):
        with patch.object(httpx, 'post', side_effect=httpx.ConnectTimeout('connection failed')) as post, patch.object(time, 'sleep') as sleep:
            result = self.client['predict']('Hello', None, 'OpenAI client', 'system', '', False, {})

        self.assertEqual(result, 'Error: connection failed')
        self.assertEqual(post.call_count, 3)
        sleep.assert_has_calls([call(1), call(2)])
        self.logger.error.assert_called_once_with('OpenAI: connection failed')

    def test_predict_retries_server_errors(self):
        unavailable = Mock(is_error=True, status_code=503)
        success = Mock(is_error=False, status_code=200)
        success.json.return_value = {'choices': [{'message': {'content': 'ok'}}]}
        with patch.object(httpx, 'post', side_effect=[unavailable, success]) as post, patch.object(time, 'sleep') as sleep:
            result = self.client['predict']('Hello', None, 'OpenAI client', 'system', '', False, {})

        self.assertEqual(result, 'ok')
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(1)

    def test_predict_uses_high_reasoning_effort_when_enabled(self):
        response = Mock(is_error=False, status_code=200)
        response.json.return_value = {'choices': [{'message': {'content': 'ok'}}]}
        with patch.object(httpx, 'post', return_value=response) as post:
            result = self.client['predict']('Hello', None, 'OpenAI client', 'system', '', True, {})

        self.assertEqual(result, 'ok')
        self.assertEqual(post.call_args.kwargs['json']['reasoning_effort'], 'high')

    def test_predict_retries_without_unsupported_reasoning_effort(self):
        unsupported = Mock(is_error=True, status_code=400)
        unsupported.json.return_value = {'error': {'message': 'Unrecognized reasoning_effort'}}
        success = Mock(is_error=False, status_code=200)
        success.json.return_value = {'choices': [{'message': {'content': 'ok'}}]}
        with patch.object(httpx, 'post', side_effect=[unsupported, success]) as post:
            result = self.client['predict']('Hello', None, 'OpenAI client', 'system', '', True, {})

        self.assertEqual(result, 'ok')
        self.assertEqual(post.call_count, 2)
        self.assertIn('reasoning_effort', post.call_args_list[0].kwargs['json'])
        self.assertNotIn('reasoning_effort', post.call_args_list[1].kwargs['json'])
        self.logger.warning.assert_called_once_with('OpenAI: endpoint rejected reasoning_effort; retrying without it')

    def test_predict_returns_server_error_messages(self):
        response = Mock(is_error=True, status_code=401, text='unauthorized')
        response.json.return_value = {'error': {'message': 'invalid API key'}}
        with patch.object(httpx, 'post', return_value=response):
            result = self.client['predict']('Hello', None, 'OpenAI client', 'system', '', False, {})

        self.assertEqual(result, 'Error: HTTP 401: invalid API key')
        self.logger.error.assert_called_once_with('OpenAI: HTTP 401: invalid API key')


if __name__ == '__main__':
    unittest.main()
