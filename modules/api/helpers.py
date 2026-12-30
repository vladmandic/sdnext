import io
import os
import base64
import binascii
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote
from PIL import Image, UnidentifiedImageError
from fastapi.exceptions import HTTPException
from modules import shared, sd_samplers
from modules.logger import log


_upload_store_getter = None
_B64_WHITESPACE = str.maketrans('', '', ' \t\r\n')
MAX_B64_BYTES = 512 * 1024 * 1024 # base64 expands ~4/3 and the response is built in memory; larger artifacts are fetched by path instead
debug = os.environ.get('SD_PATH_DEBUG', None) is not None


def register_upload_store(getter_fn):
    global _upload_store_getter # pylint: disable=global-statement
    _upload_store_getter = getter_fn


def validate_sampler_name(name):
    if sd_samplers.is_separator(name):  # dropdown divider, not a selectable sampler
        raise HTTPException(status_code=404, detail="Sampler not found")
    config = sd_samplers.all_samplers_map.get(name, None)
    if config is not None:
        return name
    # accept case-insensitive and alias variants, returning the canonical name so the
    # exact-match lookup in create_sampler resolves instead of silently using the model default
    if isinstance(name, str) and name not in ('', 'None'):
        sampler = sd_samplers.find_sampler(name)
        if sampler is not None:
            return sampler.name
    raise HTTPException(status_code=404, detail="Sampler not found")


def decode_base64_to_image(encoding, quiet=False, keep_alpha=False, preserve_mode=False, convert=True, *, preserve_transparency=False):
    if encoding is None:
        return None
    if isinstance(encoding, str) and encoding.startswith("upload:"):
        return _resolve_upload_ref(encoding, quiet)
    status_code = 500
    try:
        try:
            if isinstance(encoding, str):
                payload = encoding.strip()
                if payload.startswith("data:image/"):
                    parts = payload.split(";", 1)
                    if len(parts) == 2:
                        parts2 = parts[1].split(",", 1)
                        payload = parts2[1] if len(parts2) == 2 else parts2[0]
                payload = payload.translate(_B64_WHITESPACE)
            elif isinstance(encoding, (bytes, bytearray)):
                payload = bytes(encoding).translate(None, b' \t\r\n')
            else:
                raise TypeError(f'Expected base64 string or bytes, got {type(encoding).__name__}')
            if not payload:
                raise ValueError('Empty base64 image payload')
            decoded = base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError):
            status_code = 400 # clear input rejection: malformed or empty base64 payload
            raise
        data = io.BytesIO(decoded)
        try:
            image = Image.open(data)
            if not convert:
                image.load()
                return image # as opened: convert() and copy() drop format metadata such as TIFF tag_v2
            if preserve_mode:
                image.load()
                return image.copy()
            if keep_alpha or (preserve_transparency and image.has_transparency_data):
                return image.convert('RGBA')
            return image.convert('RGB')
        except (UnidentifiedImageError, Image.DecompressionBombError):
            status_code = 400 # clear input rejection: unidentifiable image or active pixel limit; keep ambiguous Pillow/decoder errors at 500
            raise
    except Exception as e:
        log.warning(f'API cannot decode image: {e}')
        if not quiet:
            raise HTTPException(status_code=status_code, detail="Invalid encoded image") from e
        return None


def _resolve_upload_ref(encoding: str, quiet: bool = False):
    ref_id = encoding[len("upload:"):]
    try:
        if _upload_store_getter is None:
            raise RuntimeError("Upload store not registered")
        store = _upload_store_getter()
        image = store.resolve_to_image(ref_id)
        if image is not None:
            return image
    except Exception as e:
        log.warning(f'API cannot resolve upload ref={ref_id}: {e}')
        if not quiet:
            raise HTTPException(status_code=400, detail=f"Upload reference not found: {encoding}") from e
        return None
    if not quiet:
        raise HTTPException(status_code=400, detail=f"Upload reference not found: {encoding}")
    return None


def encode_pil_to_base64(image, ext: str | None = None):
    if not isinstance(image, Image.Image):
        log.error('API cannot encode image: not a PIL image')
        return ''
    buffered = io.BytesIO()
    from modules.image.save import save_image_to_file
    extension = ext or shared.opts.samples_format
    try:
        image_format = Image.registered_extensions()[f'.{extension.lower()}']
    except Exception:
        image_format = extension.upper()
    save_image_to_file(image, buffered, image_format, exifinfo=image.info.get('parameters', ''), pnginfo=image.info)
    b64 = base64.b64encode(buffered.getvalue())
    return b64


def encode_file_to_base64(fn: str, max_bytes: int = MAX_B64_BYTES) -> str | None:
    try:
        if fn is None or not os.path.isfile(fn):
            return None
        size = os.path.getsize(fn)
        if size > max_bytes:
            log.warning(f'API cannot encode file: fn="{fn}" size={size} max={max_bytes}')
            return None
        with open(fn, 'rb') as f:
            return base64.b64encode(f.read()).decode('ascii')
    except Exception as e:
        log.warning(f'API cannot encode file: fn="{fn}" {e}')
        return None


def upscaler_to_index(name: str, names=None):
    if names is None:
        names = [x.name for x in shared.sd_upscalers]
    try:
        return [x.lower() for x in names].index(name.lower())
    except (AttributeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"Invalid upscaler, needs to be one of these: {' , '.join(names)}") from e


def validate_upscaler_name(name, names):
    if name in (None, '', 'None') or name in names:
        return name
    return names[upscaler_to_index(name, names)]


def sanitize_filename(filename):
    import unicodedata
    # starting reference: <https://learn.microsoft.com/en-us/windows/win32/fileio/naming-a-file>
    invalid_chars = (
        "#<>\"'`"                         # ASCII quote and backtick
        "’‚‛\u2018\u2019\u201B"           # smart single quotes and variants # noqa: RUF001
        "\u02BB"                          # modifier letter turned comma
        "\u201C\u201D\u201F"              # smart double quotes and variants
        "|?*^%$\u00A0\u2013\u2014\n\t\r"  # pipes, wildcards, percent, currency, NBSP, dashes, control chars
    )
    invalid_folder = ':'
    invalid_files = ['CON', 'PRN', 'AUX', 'NUL', 'NULL', 'COM0', 'COM1', 'LPT0', 'LPT1']
    invalid_prefix = ', '
    invalid_suffix = '.,_ '
    fn, ext = os.path.splitext(unicodedata.normalize('NFKC', filename))
    fn = fn.strip()
    ext = ext.strip()
    parts = Path(fn).parts
    newparts = []
    for i, part in enumerate(parts):
        part = part.translate({ ord(x): '_' for x in invalid_chars })
        if i > 0 or (len(part) >= 2 and part[1] != invalid_folder): # skip drive, otherwise remove
            part = part.translate({ ord(x): '_' for x in invalid_folder })
        part = part.lstrip(invalid_prefix).rstrip(invalid_suffix)
        if part in invalid_files: # reserved names
            [part := part.replace(word, '_') for word in invalid_files] # pylint: disable=expression-not-assigned
        newparts.append(part)
    fn = str(Path(*newparts))
    fn = fn.replace('  ', ' ').strip()
    max_length = max(256 - len(ext), os.statvfs(__file__).f_namemax - 32 if hasattr(os, 'statvfs') else 256 - len(ext))
    while len(os.path.abspath(fn)) > max_length:
        fn = fn[:-1]
    fn += ext
    return fn


@lru_cache(maxsize=16)
def allowed_folders(folders: tuple[str, ...]) -> tuple[Path, ...]:
    return tuple({Path(folder).absolute() for folder in folders} | {Path(folder).resolve() for folder in folders}) # resolved forms match files reached through symlinks


def validate_path(fn: str, allowed_dirs: list[str] | None = None, allowed_folder: bool = False, allowed_file: bool = False):
    if shared.demo is None:
        raise HTTPException(status_code=503, detail="server not ready")
    if not fn.strip():
        raise HTTPException(status_code=400, detail="file path is required")

    allowed = allowed_folders(tuple(shared.demo.allowed_paths))
    if allowed_dirs is not None:
        allowed += allowed_folders(tuple(allowed_dirs))
    decoded = unquote(fn).replace('%3A', ':')
    sanitized = sanitize_filename(decoded)
    resolved = Path(sanitized).resolve()
    logical = Path(os.path.abspath(sanitized)) # lexically normalized form that preserves symlinks
    # a path may reach an allowed folder through a symlink, or be the allowed folder itself; accept either form
    if not any(folder == path or folder in path.parents for path in (logical, resolved) for folder in allowed):
        if debug:
            log.error(f'API validate allowed: fn="{fn}" sanitized="{sanitized}" logical="{logical}" resolved="{resolved}" allowed={allowed}')
        raise HTTPException(status_code=403, detail=f"file not allowed: {resolved}")
    if resolved.is_dir():
        if allowed_folder:
            return str(resolved)
        if debug:
            log.error(f'API validate folder: fn="{fn}" sanitized="{sanitized}" resolved="{resolved}" parents={resolved.parents} allowed={allowed}')
        raise HTTPException(status_code=403, detail=f"directory not allowed: {resolved}")
    if not resolved.is_file():
        if allowed_file:
            return str(resolved)
        if debug:
            log.error(f'API validate file:: fn="{fn}" sanitized="{sanitized}" resolved="{resolved}" parents={resolved.parents} allowed={allowed}')
        raise HTTPException(status_code=404, detail=f"file not found: {resolved}")
    return str(resolved)
