import json
import logging
import os
import runpy
import ssl
import sys
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, patch


CLI_PATH = Path(__file__).resolve().parents[1] / 'cli' / 'sdapi.py'
API_URL = 'http://sdnext.test'
PLATFORM_URL = f'{API_URL}/sdapi/v1/platform'


class TestCLIInfo(unittest.TestCase):
    def test_info_requests_platform_and_prints_returned_fields(self):
        fields = {'arch': 'aarch64', 'torch': '2.14.1+cpu'}
        body = json.dumps(fields).encode()
        response = SimpleNamespace(status_code=200, reason='OK', url=PLATFORM_URL, content=body, json=lambda: json.loads(body))
        with (
            patch.object(sys, 'argv', [str(CLI_PATH), 'info']),
            patch.object(sys, 'path', [str(CLI_PATH.parent), *sys.path]),
            patch.dict(os.environ, {'SDAPI_URL': API_URL}),
            patch('requests.get', return_value=response) as request,
            patch('rich.print') as printed,
            patch('logging.basicConfig'),
            patch.object(logging.getLogger('sd'), 'setLevel'),
            patch('asyncio.set_event_loop_policy'),
            patch.object(ssl, 'create_default_context', ssl.create_default_context),
            warnings.catch_warnings(),
        ):
            runpy.run_path(str(CLI_PATH), run_name='__main__')
        request.assert_called_once()
        self.assertEqual(request.call_args.args, (PLATFORM_URL,))
        printed.assert_called_once_with({'duration': ANY, **fields})


if __name__ == '__main__':
    unittest.main()
