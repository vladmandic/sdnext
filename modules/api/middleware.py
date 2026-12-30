import ssl
import time
import logging
import asyncio
import re
from asyncio.exceptions import CancelledError
from urllib.parse import urlparse
import anyio
import starlette
import uvicorn
import fastapi
from starlette.convertors import FloatConvertor, IntegerConvertor, PathConvertor, StringConvertor, UUIDConvertor  # codespell:ignore convertors
from starlette.responses import JSONResponse
from starlette.routing import Host, Match, Mount, Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import HTTPException
from fastapi.responses import RedirectResponse
from fastapi.routing import APIRoute, APIWebSocketRoute
from fastapi.encoders import jsonable_encoder
from modules.logger import log
import modules.errors as errors
from modules.api.validate import validate_request, validate_log

errors.install()


def validate_subpath(endpoint: str, subpath: str | None):
    if (subpath is not None) and (len(subpath) > 0) and (not endpoint.startswith(subpath)):
        if not subpath.endswith('/'):
            subpath = f'{subpath}/'
        if endpoint.startswith('/'):
            url = f'{subpath}{endpoint[1:]}'
        else:
            url = f'{subpath}{endpoint}'
        log.trace(f'API: redirect subpath={subpath} url="{endpoint}" redirect="{url}"')
        return RedirectResponse(url=url, status_code=308)
    return None


_ROUTE_MATCHERS = {Route.matches, APIRoute.matches, WebSocketRoute.matches, APIWebSocketRoute.matches, Mount.matches, Host.matches}
_PATH_CONVERTERS = {StringConvertor.convert, PathConvertor.convert, IntegerConvertor.convert, FloatConvertor.convert, UUIDConvertor.convert}


def get_route_template(routes, scope) -> str | None:
    # Follow Starlette's first full match, falling back to the first method mismatch.
    if not isinstance(routes, (list, tuple)):
        return None
    matched_scope = None
    for route in routes:
        # Leave extension matchers and converters to the router.
        matches = route.matches
        if getattr(matches, '__func__', None) not in _ROUTE_MATCHERS:
            return None
        if any(getattr(c.convert, '__func__', None) not in _PATH_CONVERTERS for c in route.param_convertors.values()):
            return None
        match, child_scope = matches(scope)
        if match == Match.FULL:
            if isinstance(route, (Host, Mount)):
                return get_route_template(route.routes, {**scope, **child_scope})
            matched_scope = child_scope
            break
        if match == Match.PARTIAL and matched_scope is None:
            matched_scope = child_scope
    return getattr((matched_scope or {}).get('route', scope.get('route')), 'path', None)


class LoopInstrumentorMiddleware:
    def __init__(self, app):
        self.app = app
        self.instrumented = False

    async def __call__(self, scope, receive, send):
        if not self.instrumented:
            loop = asyncio.get_running_loop()
            def verbose_task_factory(loop, coro, context=None):
                coro_name = getattr(coro, '__qualname__', str(coro))
                frame = getattr(coro, 'cr_frame', None)
                origin = f"{frame.f_code.co_filename}:{frame.f_lineno}" if frame else "unknown"
                log.trace(f"HTTP: coro={coro_name} fn={origin}")
                if context is not None:
                    return asyncio.Task(coro, loop=loop, name=coro_name, context=context)
                return asyncio.Task(coro, loop=loop, name=coro_name)

            loop.set_task_factory(verbose_task_factory)
            self.instrumented = True

        await self.app(scope, receive, send)


def setup_logging(debug: bool = False):
    level = logging.DEBUG if debug else logging.WARNING
    logging.getLogger("httpcore").setLevel(level)
    logging.getLogger("httpx").setLevel(level)
    logging.getLogger("uvicorn.access").setLevel(level)
    logging.getLogger("asyncio").setLevel(level)
    if not debug:
        logging.getLogger("uvicorn.error").disabled = True
    if debug:
        asyncio_logger = logging.getLogger("asyncio")
        if not asyncio_logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("[asyncio] %(message)s"))
            asyncio_logger.addHandler(handler)


def origin_allowed(origin: str, host: str | None, origins: list[str], cors_regex: str | None) -> bool:
    """An origin is allowed when it matches the server host or an operator-configured CORS origin."""
    if host and urlparse(origin).netloc.casefold() == host.casefold():
        return True
    return '*' in origins or origin in origins or bool(cors_regex and re.fullmatch(cors_regex, origin))


def is_cross_origin(req: Request, origins: list[str], cors_regex: str | None) -> bool:
    if req.method in ('GET', 'HEAD', 'OPTIONS'):
        return False
    origin = req.headers.get('origin')
    if origin and origin_allowed(origin, req.headers.get('host'), origins, cors_regex):
        return False
    cross = req.headers.get('sec-fetch-site', '').lower() == 'cross-site'
    host = req.headers.get('host')
    if origin:
        cross = cross or not host or urlparse(origin).netloc.casefold() != host.casefold()
    return cross


def validate_ws_origin(ws: WebSocket, origins: list[str], cors_regex: str | None) -> bool:
    """Validate the Origin header of a WebSocket handshake; the HTTP cross-origin middleware does not run for WebSocket scopes."""
    origin = ws.headers.get('origin')
    if not origin:
        return True # non-browser client; no cross-site context
    return origin_allowed(origin, ws.headers.get('host') or ws.url.netloc, origins, cors_regex)


def setup_middleware(app: FastAPI, cmd_opts):
    ssl._create_default_https_context = ssl._create_unverified_context # pylint: disable=protected-access
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.middleware.gzip import GZipMiddleware
    from modules import shared
    app.user_middleware = [x for x in app.user_middleware if x.cls.__name__ != 'CORSMiddleware']
    app.middleware_stack = None # reset current middleware to allow modifying user provided list
    app.add_middleware(GZipMiddleware, minimum_size=2048)
    # if cmd_opts.profile:
    #     app.add_middleware(LoopInstrumentorMiddleware)
    origins = [x.strip() for x in (cmd_opts.cors_origins or '').split(',') if x.strip()] # starlette compares origins verbatim
    if origins and cmd_opts.cors_regex:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_origin_regex=cmd_opts.cors_regex, allow_methods=['*'], allow_credentials=True, allow_headers=['*'])
    elif origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=['*'], allow_credentials=True, allow_headers=['*'])
    elif cmd_opts.cors_regex:
        app.add_middleware(CORSMiddleware, allow_origin_regex=cmd_opts.cors_regex, allow_methods=['*'], allow_credentials=True, allow_headers=['*'])

    @app.middleware("http")
    async def api_preprocess(req: Request, call_next):
        try:
            if is_cross_origin(req, origins, cmd_opts.cors_regex):
                return JSONResponse(status_code=403, content={'error': 'cross-origin request rejected'})
            endpoint = req.scope.get('path', 'err')
            redirect = validate_subpath(endpoint, cmd_opts.subpath)
            if redirect:
                return redirect

            client = req.scope.get('client', ('0:0.0.0', 0))[0]
            # Parent or mounted middleware can answer CORS preflights before routing.
            preflight = req.method == 'OPTIONS' and 'origin' in req.headers and 'access-control-request-method' in req.headers
            route = None
            if shared.opts.server_rate_limit > 0 and not preflight:
                scope = dict(req.scope)
                scope.setdefault('router', app.router)
                try:
                    route = get_route_template(app.router.routes, scope)
                except Exception: # pylint: disable=broad-exception-caught
                    route = None # Dispatch handles routing errors.
            validate_request(client, endpoint, route)

            ts = time.time()
            res: Response = await call_next(req)
            duration = str(round(time.time() - ts, 4))
            res.headers["X-Process-Time"] = duration
            if cmd_opts.api_log:
                endpoint = req.scope.get('path', 'err')
                client = req.scope.get('client', ('0:0.0.0', 0))[0]
                route = getattr(req.scope.get('route'), 'path', None)
                if not validate_log(client, endpoint, route):
                    return res
                token = req.cookies.get("access-token") or req.cookies.get("access-token-unsecure")
                log.info('API user={user} code={code} {prot}/{ver} {method} {endpoint} {client} {duration}'.format( # pylint: disable=consider-using-f-string, logging-format-interpolation
                    user = app.tokens.get(token) if hasattr(app, 'tokens') else None,
                    code = res.status_code,
                    ver = req.scope.get('http_version', '0.0'),
                    client = client,
                    prot = req.scope.get('scheme', 'err'),
                    method = req.scope.get('method', 'err'),
                    endpoint = endpoint,
                    duration = duration,
                ))
            return res
        except CancelledError:
            log.warning('WebSocket closed')
            raise
        except BaseException as e:
            return handle_exception(req, e)

    def handle_exception(req: Request, e: Exception):
        err = {
            "error": type(e).__name__,
            "code": vars(e).get('status_code', 500),
            "detail": vars(e).get('detail', ''),
            "body": vars(e).get('body', ''),
            "errors": str(e),
        }
        if err['code'] == 401 and 'file=' in req.url.path: # dont spam with unauth
            return JSONResponse(status_code=err['code'], content=jsonable_encoder(err))
        if err['code'] == 404 and 'file=ui/' in req.url.path: # dont spam with locales
            return JSONResponse(status_code=err['code'], content=jsonable_encoder(err))
        if err["code"] == 429:  # dont spam with rate limit errors
            return JSONResponse(status_code=err["code"], content=jsonable_encoder(err))

        endpoint = req.scope.get("path", "err")
        client = req.scope.get("client", ("0:0.0.0", 0))[0]
        if validate_log(client, endpoint, getattr(req.scope.get("route"), "path", None)):
            log.error(f"API error: {req.method}: {endpoint} {err}", extra={'markup': False}) # query strings can carry credentials

        if not isinstance(e, HTTPException) and err['error'] != 'TypeError': # do not print backtrace on known httpexceptions
            errors.display(e, 'HTTP API', [anyio, fastapi, uvicorn, starlette])
        elif err['code'] < 500 or err['code'] == 503: # a 4xx is a deliberate answer to the client
            pass
        else:
            log.debug(e, exc_info=True) # print stack trace
        return JSONResponse(status_code=err['code'], content=jsonable_encoder(err))

    @app.exception_handler(HTTPException)
    async def http_exception_handler(req: Request, e: HTTPException):
        return handle_exception(req, e)

    @app.exception_handler(Exception)
    async def general_exception_handler(req: Request, e: Exception):
        if isinstance(e, TypeError):
            return JSONResponse(status_code=500, content=jsonable_encoder(str(e)))
        else:
            return handle_exception(req, e)

    app.build_middleware_stack() # rebuild middleware stack on-the-fly
    log.debug(f'API middleware: {[m.cls.__name__ for m in app.user_middleware]}')

    @app.websocket("/internal/monitor")
    async def ws_monitor(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                await asyncio.sleep(1.0)
                await ws.send_json({"status": "ok"})
        except WebSocketDisconnect:
            pass # Expected when client navigates away or closes tab
        except Exception as e:
            log.error(f'WebSocket monitor: {e}')
        finally:
            try:
                await ws.close()
            except RuntimeError:
                pass  # Socket was already closed by client
