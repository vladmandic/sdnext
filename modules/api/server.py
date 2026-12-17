import hashlib
import json
import os
import time
from pathlib import Path
from fastapi import Request, Depends, BackgroundTasks, Response
from fastapi.exceptions import HTTPException
from fastapi.responses import FileResponse
import installer
from modules import paths as sd_paths, shared
from modules.logger import log
from modules.api import models, helpers


def get_js(request: Request):
    file = request.query_params.get("file", None)
    if (file is None) or (len(file) == 0):
        raise HTTPException(status_code=400, detail="file parameter is required")
    # Security: validate path is within allowed directories
    if shared.demo is None:
        raise HTTPException(status_code=503, detail="server not ready")
    file = helpers.validate_path(file, allowed_file=True)
    ext = file.split('.')[-1]
    if ext not in ['js', 'css', 'map', 'html', 'wasm', 'ttf', 'mjs', 'json']:
        raise HTTPException(status_code=400, detail=f"invalid file extension: {ext}")
    if not os.path.exists(file):
        log.error(f"API: file not found: {file}")
        raise HTTPException(status_code=404, detail=f"file not found: {file}")
    if ext in ['js', 'mjs']:
        media_type = 'application/javascript'
    elif ext in ['map', 'json']:
        media_type = 'application/json'
    elif ext in ['css']:
        media_type = 'text/css'
    elif ext in ['html']:
        media_type = 'text/html'
    elif ext in ['wasm']:
        media_type = 'application/wasm'
    elif ext in ['ttf']:
        media_type = 'font/ttf'
    else:
        media_type = 'application/octet-stream'
    return FileResponse(file, media_type=media_type)

def modernui_html_root() -> Path:
    return (Path(sd_paths.script_path) / "extensions-builtin" / "sdnext-modernui" / "html").resolve()

def etag_matches(request: Request, etag: str) -> bool:
    return any(tag.strip() in {"*", etag} for tag in request.headers.get("if-none-match", "").split(","))

def get_html_manifest(request: Request):
    started = time.perf_counter()
    html_root = modernui_html_root()
    template_root = html_root / "templates"
    if not template_root.is_dir():
        raise HTTPException(status_code=404, detail="HTML templates not found")

    manifest = {}
    templates = {}
    for file_path in sorted(template_root.rglob("*.html")):
        path = file_path.relative_to(html_root).as_posix()
        template = file_path.read_bytes()
        manifest[path] = hashlib.sha256(template).hexdigest()
        templates[path] = template.decode("utf-8")
    content = json.dumps({"manifest": manifest, "templates": templates}, separators=(",", ":"), sort_keys=True).encode("utf-8")
    etag = f'"{hashlib.sha256(content).hexdigest()}"'
    log.debug(f'UI: root="{html_root}" etag={etag} templates={len(templates)}')
    headers = {"Cache-Control": "no-cache", "ETag": etag, "Server-Timing": f"manifest;dur={(time.perf_counter() - started) * 1000:.2f}"}
    if etag_matches(request, etag):
        return Response(status_code=304, headers=headers)
    return Response(content=content, media_type="application/json", headers=headers)

def get_html(path: str, request: Request):
    started = time.perf_counter()
    html_root = modernui_html_root()
    try:
        file_path = (html_root / path).resolve(strict=True)
        file_path.relative_to(html_root)
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="HTML file not found") from exc
    if file_path.suffix.lower() != ".html" or not file_path.is_file():
        raise HTTPException(status_code=404, detail="HTML file not found")

    content = file_path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    etag = f'"{digest}"'
    version_matches = request.query_params.get("v") == digest
    cache_control = "public, max-age=31536000, immutable" if version_matches else "no-cache"
    headers = {"Cache-Control": cache_control, "ETag": etag, "Server-Timing": f"html;dur={(time.perf_counter() - started) * 1000:.2f}"}
    if not version_matches and etag_matches(request, etag):
        return Response(status_code=304, headers=headers)
    return Response(content=content, media_type="text/html", headers=headers)

def get_version():
    return installer.get_version()

def get_icon():
    icon_path = os.path.join(shared.script_path, "ui", "assets", "favicon.png")
    return FileResponse(icon_path, media_type="image/png")

def get_manifest():
    manifest_path = os.path.join(sd_paths.script_path, "ui", "manifest", "manifest.json")
    log.debug(f'API manifest="{manifest_path}"')
    return FileResponse(manifest_path, media_type="application/json")

motd_cache = {'text': '', 'time': 0.0} # caches remote motd fetches to avoid blocking every request
motd_cache_timeout = 300 # seconds

def get_motd():
    import requests
    motd = ""
    ver = get_version()
    if ver.get("updated", None) is not None:
        motd = f"version <b>{ver['commit']} {ver['updated']}</b> <span style='color: var(--primary-500)'>{ver['url'].split('/')[-1]}</span><br>"  # pylint: disable=use-maxsplit-arg
    if shared.opts.motd:
        now = time.time()
        if (now - motd_cache['time']) > motd_cache_timeout:
            try:
                res = requests.get("https://vladmandic.github.io/sdnext/motd", timeout=3)
                if res.status_code == 200:
                    msg = (res.text or "").strip()
                    log.info(f"MOTD: {msg if len(msg) > 0 else 'N/A'}")
                    motd_cache['text'] = res.text
                    motd_cache['time'] = now
                else:
                    log.error(f"MOTD: {res.status_code}")
            except Exception as err:
                log.error(f"MOTD: {err}")
        motd += motd_cache['text']
    return motd

def get_platform():
    from modules.loader import get_packages as loader_get_packages
    return { **installer.get_platform(), **loader_get_packages() }

def get_torch():
    return dict(installer.torch_info)

def get_log(req: models.ReqGetLog = Depends()):
    lines = log.buffer[:req.lines] if req.lines > 0 else log.buffer.copy()
    if req.clear:
        log.buffer.clear()
    return lines

def post_log(req: models.ReqPostLog):
    def flat(s):
        return ' '.join((s or '').split()) # collapse newlines so client text cannot forge extra log lines
    if req.data is not None:
        log.info(f'UI {flat(req.message)}: {flat(req.data)}')
    elif req.message is not None:
        log.info(f'UI: {flat(req.message)}')
    elif req.debug is not None:
        log.debug(f'UI: {flat(req.debug)}')
    elif req.error is not None:
        log.error(f'UI: {flat(req.error)}')
    return Response(status_code=204)

def post_shutdown(background_tasks: BackgroundTasks):
    log.info("Server shutdown request received")
    background_tasks.add_task(os._exit, 0)
    return Response(status_code=204)

def post_restart(background_tasks: BackgroundTasks):
    log.info("Server restart request received")
    from installer import restart
    background_tasks.add_task(restart)
    return Response(status_code=204)

def get_cmd_flags():
    from installer import mask_dict
    return mask_dict(vars(shared.cmd_opts))

def get_history(req: models.ReqHistory = Depends()):
    if req.id is not None and ((isinstance(req.id, str) and len(req.id) > 0) or isinstance(req.id, int)):
        _id = str(req.id) if isinstance(req.id, int) else req.id
        res = [item for item in shared.state.state_history if item['id'] == _id]
    else:
        res = shared.state.state_history
    res = [models.ResHistory(**item) for item in res]
    return res

def get_storage(req: models.ReqStorage = Depends()):
    from modules.storage import check_storage
    res = check_storage(folders=req.folder,
                        types=req.types.split(',') if req.types else None,
                        silent=True,
                       )
    res = [models.ResStorage(**loc.dict()) for loc in res]
    return res

def get_progress(req: models.ReqProgress = Depends()):
    if shared.state.job_count == 0 and shared.state.sampling_step == 0: # truly idle
        return models.ResProgress(id=shared.state.id, progress=0, eta_relative=0, state=shared.state.dict(), textinfo=shared.state.textinfo)
    shared.state.do_set_current_image()
    current_image = None
    if shared.state.current_image and not req.skip_current_image:
        current_image = helpers.encode_pil_to_base64(shared.state.current_image)
    batch_x = max(shared.state.job_no, 0)
    batch_y = max(shared.state.job_count, 1)
    step_x = max(shared.state.sampling_step, 0)
    prev_steps = max(shared.state.sampling_steps, 1)
    while step_x > shared.state.sampling_steps:
        shared.state.sampling_steps += prev_steps
    step_y = max(shared.state.sampling_steps, 1)
    current = step_y * batch_x + step_x
    total = step_y * batch_y
    progress = min((current / total) if current > 0 and total > 0 else 0, 1)
    time_since_start = time.time() - shared.state.time_start
    eta_relative = (time_since_start / progress) - time_since_start if progress > 0 else 0
    # log.trace(f'get_progress: batch {batch_x}/{batch_y} step {step_x}/{step_y} current {current}/{total} time={time_since_start} eta={eta_relative}')
    # log.trace(shared.state)
    res = models.ResProgress(id=shared.state.id, progress=round(progress, 2), eta_relative=round(eta_relative, 2), current_image=current_image, textinfo=shared.state.textinfo, state=shared.state.dict(), )
    return res

def get_status():
    return shared.state.status()

def post_interrupt():
    shared.state.interrupt()
    return Response(status_code=204)

def post_skip():
    shared.state.skip()
    return Response(status_code=204)

def get_memory():
    try:
        import psutil
        process = psutil.Process(os.getpid())
        res = process.memory_info() # only rss is cross-platform guaranteed so we dont rely on other values
        ram_total = 100 * res.rss / process.memory_percent() # and total memory is calculated as actual value is not cross-platform safe
        ram = { 'free': ram_total - res.rss, 'used': res.rss, 'total': ram_total }
    except Exception as err:
        ram = { 'error': f'{err}' }
    try:
        import torch
        if torch.cuda.is_available():
            s = torch.cuda.mem_get_info()
            system = { 'free': s[0], 'used': s[1] - s[0], 'total': s[1] }
            s = dict(torch.cuda.memory_stats(shared.device))
            allocated = { 'current': s['allocated_bytes.all.current'], 'peak': s['allocated_bytes.all.peak'] }
            reserved = { 'current': s['reserved_bytes.all.current'], 'peak': s['reserved_bytes.all.peak'] }
            active = { 'current': s['active_bytes.all.current'], 'peak': s['active_bytes.all.peak'] }
            inactive = { 'current': s['inactive_split_bytes.all.current'], 'peak': s['inactive_split_bytes.all.peak'] }
            warnings = { 'retries': s['num_alloc_retries'], 'oom': s['num_ooms'] }
            cuda = {
                'system': system,
                'active': active,
                'allocated': allocated,
                'reserved': reserved,
                'inactive': inactive,
                'events': warnings,
            }
        else:
            cuda = { 'error': 'unavailable' }
    except Exception as err:
        cuda = { 'error': f'{err}' }
    from modules import memstats
    return models.ResMemory(ram = ram, cuda = cuda, model = memstats.model_stats())
