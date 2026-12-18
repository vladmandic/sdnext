import ssl
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware.gzip import GZipMiddleware

from modules import shared
from modules.api import middleware, options, validate
from modules.options_handler import Options


SCHEDULER_IMAGE_ROUTE = '/sdapi/v1/scheduler/tasks/{task_id}/images/{image_index}'
SCHEDULER_IMAGE_PATH = '/sdapi/v1/scheduler/tasks/example/images/0'
OPTIONS_PATH = '/sdapi/v1/options'


class TestAPIRateLimit(unittest.TestCase):
    def _make_app(self, limit, subpath=None, cors_origins='', api_log=False, opts=None):
        if opts is None:
            opts = SimpleNamespace(server_rate_limit=limit)
        self.enterContext(patch.object(shared, 'opts', opts))
        self.enterContext(patch.object(validate, 'limiter', validate.Limiter(limit, subpath)))
        self.enterContext(patch.object(ssl, '_create_default_https_context'))
        app = FastAPI()
        middleware.setup_middleware(app, SimpleNamespace(subpath=subpath, cors_origins=cors_origins, cors_regex=None, api_log=api_log))
        return app

    def test_settings_posts_use_incoming_limit_and_only_save_admitted_values(self):
        labels = {key: shared.opts.data_labels[key] for key in ('server_rate_limit', 'image_quality')}
        with patch.object(Options, 'load'):
            opts = Options(labels)
        opts.data['server_rate_limit'] = 0
        app = self._make_app(0, opts=opts)
        previous_limiter = validate.limiter
        self.enterContext(patch.object(options, 'opts', opts))
        save = self.enterContext(patch.object(opts, 'save'))
        app.add_api_route(OPTIONS_PATH, options.set_options, methods=['POST'])
        with TestClient(app) as client:
            enabled = client.post(OPTIONS_PATH, json={'server_rate_limit': 1})
            allowed = client.post(OPTIONS_PATH, json={'image_quality': 61})
            rejected = client.post(OPTIONS_PATH, json={'image_quality': 62})

        self.assertEqual(enabled.status_code, 200)
        self.assertEqual(allowed.status_code, 200)
        self.assertEqual(allowed.content, b'{"updated":[{"image_quality":true}]}')
        self.assertIn('X-Process-Time', allowed.headers)
        self.assertEqual(rejected.status_code, 429)
        detail = f'testclient:{OPTIONS_PATH}: rate limit exceeded'
        self.assertEqual(rejected.json(), {'error': 'HTTPException', 'code': 429, 'detail': detail, 'body': '', 'errors': f'429: {detail}'})
        self.assertEqual(dict(rejected.headers), {'content-length': str(len(rejected.content)), 'content-type': 'application/json'})
        self.assertEqual(opts.image_quality, 61)
        self.assertEqual(save.call_count, 2)
        self.assertEqual(list(previous_limiter.summary.values()), [1])
        self.assertEqual(list(validate.limiter.summary.values()), [2])

    def test_rejected_chat_post_does_not_create_session(self):
        app = self._make_app(limit=1)
        sessions = []
        path = '/sdapi/v1/chat/sessions'

        @app.post(path)
        async def create_session():
            session_id = f'session-{len(sessions) + 1}'
            sessions.append(session_id)
            return {'session_id': session_id}

        session_route = app.routes[-1]
        with patch.object(session_route, 'matches', wraps=session_route.matches) as matches, TestClient(app) as client:
            self.assertEqual(client.post(path).status_code, 200)
            self.assertEqual(client.post(path).status_code, 429)
        self.assertEqual(sessions, ['session-1'])
        self.assertEqual(matches.call_count, 1)

    def test_custom_converter_only_runs_during_dispatch(self):
        app = self._make_app(limit=1)

        @app.get('/items/{item}')
        async def read_item(item: str):
            return item

        convert = Mock(side_effect=['first', 'second', 'third'])
        with patch.dict(app.routes[-1].param_convertors, item=SimpleNamespace(convert=convert)), TestClient(app) as client:
            self.assertEqual(client.get('/items/a').json(), 'first')
            self.assertEqual(client.get('/items/a').status_code, 429)
        convert.assert_called_once_with('a')

    def test_mounted_post_uses_route_template_cost(self):
        app = self._make_app(limit=2, subpath='/ui', api_log=True)
        mounted = FastAPI()
        writes = []
        template = '/items/{item_id}'

        @mounted.get('/items/{name}')
        async def read_item(name: str):
            return {'item': name}

        @mounted.post(template)
        async def write_item(item_id: str):
            writes.append(item_id)
            return {'item': item_id}

        app.mount('/ui', mounted)
        app.add_api_route(template, write_item, methods=['POST'])
        with patch.dict(validate.request_cost, {template: 3, '/items/control': 1}), \
                patch.object(middleware, 'validate_log', wraps=validate.validate_log) as log_request, \
                TestClient(app) as client:
            allowed = client.post('/ui/items/control')
            rejected = client.post('/ui/items/rejected')
            redirected = client.post('/items/redirected', follow_redirects=False)

        self.assertEqual(allowed.status_code, 200)
        self.assertEqual(allowed.json(), {'item': 'control'})
        self.assertEqual(rejected.status_code, 429)
        self.assertEqual(writes, ['control'])
        self.assertEqual(redirected.status_code, 308)
        self.assertEqual(redirected.headers['Location'], '/ui/items/redirected')
        self.assertEqual(sum(validate.limiter.summary.values()), 2)
        log_request.assert_called_once()
        self.assertEqual(log_request.call_args.args[1:], ('/ui/items/control', template))

    def test_gzip_wrapped_child_uses_concrete_path_cost(self):
        app = self._make_app(limit=1)
        mounted = FastAPI()
        reads = []

        @mounted.get(SCHEDULER_IMAGE_ROUTE)
        async def read_image(task_id: str, image_index: int):
            reads.append((task_id, image_index))
            return {'task_id': task_id, 'image_index': image_index}

        wrapped = GZipMiddleware(mounted, minimum_size=1)
        app.mount('/child', wrapped)
        with TestClient(app, headers={'Accept-Encoding': 'gzip'}) as client:
            allowed = client.get(f'/child{SCHEDULER_IMAGE_PATH}')
            rejected = client.get(f'/child{SCHEDULER_IMAGE_PATH}')
            with patch.object(wrapped, 'routes', None, create=True):
                self.assertEqual(client.get(f'/child{SCHEDULER_IMAGE_PATH}').status_code, 429)

        self.assertEqual(allowed.status_code, 200)
        self.assertEqual(allowed.content, b'{"task_id":"example","image_index":0}')
        self.assertEqual(allowed.headers['Content-Encoding'], 'gzip')
        self.assertEqual(rejected.status_code, 429)
        self.assertEqual(reads, [('example', 0)])
        self.assertEqual(list(validate.limiter.summary.values()), [3])

    def test_preflights_use_concrete_cost_and_stop_before_cors(self):
        origin = 'https://example.test'
        headers = {'Origin': origin, 'Access-Control-Request-Method': 'GET'}
        path = f'/child{SCHEDULER_IMAGE_PATH}'
        for location in ('parent', 'child'):
            with self.subTest(cors=location):
                app = self._make_app(limit=1, cors_origins=origin if location == 'parent' else '')
                mounted = FastAPI()
                if location == 'child':
                    mounted.add_middleware(CORSMiddleware, allow_origins=[origin], allow_methods=['GET'])
                mounted.add_api_route(SCHEDULER_IMAGE_ROUTE, lambda: None, methods=['GET'])
                app.mount('/child', mounted)
                with patch.object(CORSMiddleware, 'preflight_response', autospec=True, side_effect=CORSMiddleware.preflight_response) as preflight, TestClient(app) as client:
                    allowed = client.options(path, headers=headers)
                    self.assertEqual(allowed.status_code, 200)
                    self.assertEqual(allowed.headers['Access-Control-Allow-Origin'], origin)
                    self.assertEqual(client.options(path, headers=headers).status_code, 429)
                    self.assertEqual(client.options(path).status_code, 405)
                self.assertEqual(preflight.call_count, 1)


if __name__ == '__main__':
    unittest.main()
