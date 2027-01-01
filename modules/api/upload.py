import asyncio
import os
import sys
import tempfile
from pathlib import Path
from pydantic import BaseModel
from fastapi import Request, Header, UploadFile, Form
from fastapi.exceptions import HTTPException
from modules import paths
from modules.logger import log
from modules.images import FilenameGenerator


"""
new endpoint: `/sdapi/v1/upload`
- if path is not given, file fill be uploaded to system temp folder
- if path is given, its considered as relative to sdnext root (datadir) and must exist
- absolute paths or paths outside of sdnext root are not allowed

example using post with form-data:
> curl -X POST "http://localhost:7860/sdapi/v1/upload" -F "file=@sdnext/config.json" -F overwrite=true -F path=data

example using put with raw-bytes:
> curl -X PUT "http://localhost:7860/sdapi/v1/upload" -T sdnext/config.json -H "filename:config.json" -H "path:data" -H "overwrite:true"
"""


class ResUpload(BaseModel):
    input: str
    output: str
    mime: str
    size: int
    overwrite: bool


def is_within_path(path: Path, parent: Path) -> bool:
    path_parts = tuple(part.casefold() for part in path.parts)
    parent_parts = tuple(part.casefold() for part in parent.parts)
    return len(path_parts) >= len(parent_parts) and path_parts[:len(parent_parts)] == parent_parts


def check_file(filename, path, overwrite):
    if len(path) > 0 and os.path.isabs(path):
        raise HTTPException(status_code=400, detail="Invalid path")
    fn = os.path.basename(filename)
    if not fn or fn in {'.', '..'}:
        raise HTTPException(status_code=400, detail="Invalid filename")
    namegen = FilenameGenerator()
    fn = os.path.join(path, fn)
    fn = namegen.sanitize(fn)
    if os.path.isabs(fn):
        raise HTTPException(status_code=400, detail="Absolute paths are not allowed")
    if path and (Path(fn).anchor or Path(fn).parent != Path(path)):
        raise HTTPException(status_code=400, detail="Invalid path")
    if Path(fn).parent == Path('.'): # just filename, no path
        fn = os.path.join(tempfile.gettempdir(), fn)
    else:
        fn = os.path.join(paths.data_path, fn)
    target = Path(fn).resolve()
    protected_folders = {'venv', 'extensions', 'extensions-builtin', 'scripts', 'modules', 'pipelines'}
    protected_paths = [
        (Path(root) / folder).resolve()
        for root in (paths.script_path, paths.data_path)
        for folder in protected_folders
    ]
    protected_paths.append(Path(paths.extensions_dir).resolve())
    # protect the active python environment: .pth files in site-packages are imported at startup
    env_prefix = Path(sys.prefix).resolve()
    if len(env_prefix.parts) > 1 and env_prefix != Path(paths.data_path).resolve():
        protected_paths.append(env_prefix)
    if any(is_within_path(target, folder) for folder in protected_paths):
        raise HTTPException(status_code=400, detail="Uploads to executable folders are not allowed")
    from modules.api import helpers
    fn = helpers.validate_path(fn, allowed_file=True)
    if path and (Path(fn).parent != target.parent or not os.path.isdir(target.parent)):
        raise HTTPException(status_code=400, detail="Invalid path")
    if os.path.exists(fn) and len(overwrite) == 0:
        raise HTTPException(status_code=400, detail="File exists")
    return fn

async def put_upload(request: Request,
                     filename: str = Header(''),
                     filetype: str = Header('application/octet-stream'),
                     overwrite: str = Header(''),
                     path: str = Header('')
                    ) -> ResUpload:
    fn = await asyncio.to_thread(check_file, filename, path, overwrite)
    try:
        content = await request.body()
        await asyncio.to_thread(Path(fn).write_bytes, content)
        res = ResUpload(input=filename, output=fn, mime=filetype, size=len(content), overwrite=len(overwrite) > 0)
        log.trace(f'API upload: {res.dict()}')
        return res
    except Exception as e:
        raise HTTPException(status_code=400, detail="Upload failed") from e

def post_upload(file: UploadFile, overwrite: str = Form(''), path: str = Form('')) -> ResUpload:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    fn = check_file(file.filename, path, overwrite)
    try:
        content = file.file.read()
        with open(fn, 'wb') as f:
            f.write(content)
        res = ResUpload(input=file.filename, output=fn, mime=file.content_type, size=len(content), overwrite=len(overwrite) > 0)
        log.trace(f'API upload: {res.dict()}')
        return res
    except Exception as e:
        raise HTTPException(status_code=400, detail="Upload failed") from e

def register_api(api=None):
    if api is None: # fallback for callers relying on the shared global
        from modules.shared import api as shared_api
        api = shared_api
    api.add_api_route("/sdapi/v1/upload", post_upload, methods=["POST"], response_model=ResUpload, tags=["Upload"])
    api.add_api_route("/sdapi/v1/upload", put_upload, methods=["PUT"], response_model=ResUpload, tags=["Upload"])
