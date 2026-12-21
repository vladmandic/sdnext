import os
import sys
import json
import time
import queue
import datetime as dt
import threading
import unicodedata
from functools import lru_cache
from pathlib import Path
from PIL import Image
from modules import shared, script_callbacks, errors, paths
from modules.logger import log
from modules.image.grid import check_grid_size
from modules.image.namegen import FilenameGenerator


debug = log.trace if os.environ.get('SD_PATH_DEBUG', None) is not None else lambda *args, **kwargs: None
debug_enabled = os.environ.get('SD_SAVE_DEBUG', None) is not None
debug_save = log.trace if os.environ.get('SD_SAVE_DEBUG', None) is not None else lambda *args, **kwargs: None


# monkey-patch pil so it works with lru_cache
if getattr(Image.Image, "__hash__", None) is None:
    Image.Image.__hash__ = lambda self: id(self)


def sanitize_filename_part(text, replace_spaces=True):
    if text is None:
        return None
    if replace_spaces:
        text = text.replace(' ', '_')
    invalid_filename_chars = '#<>:"/\\|?*\n\r\t'
    invalid_filename_prefix = ' '
    invalid_filename_postfix = ' .'
    max_filename_part_length = 64
    text = text.translate({ord(x): '_' for x in invalid_filename_chars})
    text = text.lstrip(invalid_filename_prefix)[:max_filename_part_length]
    text = text.rstrip(invalid_filename_postfix)
    return text


save_log_state: dict[str, tuple[int, int]] = {} # log path: next id, file size after the last append


def append_save_log(filename: str, exifinfo: str):
    """One JSON object per line; ids are line numbers, recounted when the file changed outside this process."""
    fn = os.path.join(paths.data_path, shared.opts.save_log_fn)
    root, ext = os.path.splitext(fn)
    fn = (root if ext.lower() in ('.json', '.jsonl') else fn) + '.jsonl'
    size = os.path.getsize(fn) if os.path.isfile(fn) else 0
    idx, known = save_log_state.get(fn, (0, -1))
    prefix = b''
    if size != known:
        idx, last = 0, b'\n'
        if size > 0:
            with open(fn, 'rb') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    idx += chunk.count(b'\n')
                    last = chunk[-1:]
        if last != b'\n': # a torn last line stays a line of its own
            prefix = b'\n'
            idx += 1
    entry = { 'id': idx, 'filename': filename, 'time': dt.datetime.now().isoformat(), 'info': exifinfo }
    line = prefix + json.dumps(entry).encode('utf8') + b'\n'
    with open(fn, 'ab') as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())
    save_log_state[fn] = (idx + 1, size + len(line))
    log.info(f'Save: json="{fn}" records={idx + 1}')


@lru_cache(maxsize=64)
def _warn_save_fallback(fmt, reason):
    log.warning(f'Save: fmt={fmt} using standard encoder ({reason}), HDR and maximum bit depth are not guaranteed')


def save_image_to_file(image, fn, image_format, exifinfo='', pnginfo=None, metadata=True, raw=None, lossless:bool|None=None):
    fmt = (image_format or 'PNG').upper()
    if fmt == 'JPG':
        fmt = 'JPEG'
    elif fmt == 'JPEG2000':
        fmt = 'JP2'
    lossless = shared.opts.image_lossless if lossless is None else lossless

    if shared.opts.image_advanced and isinstance(fn, (str, bytes, os.PathLike)):
        try:
            from modules.image.save_max import check_imagecodecs_capabilities, encode_image_max, write_encoded_file
            _, capabilities = check_imagecodecs_capabilities()
            if not capabilities.get(fmt) and not (fmt == 'JPEG' and shared.opts.image_max_hdr and capabilities.get('UltraHDR')):
                raise RuntimeError('advanced encoder unavailable')
            encoded, exif_bytes = encode_image_max(image, fmt, exifinfo=exifinfo, pnginfo=pnginfo, metadata=metadata, raw=raw, lossless=lossless)
        except Exception as e:
            _warn_save_fallback(fmt, f'{type(e).__name__}: {e}')
        else:
            write_encoded_file(fn, encoded, exif_bytes, fmt)
            return image
    elif shared.opts.image_advanced:
        _warn_save_fallback(fmt, 'advanced encoder requires a file path')
    from modules.image.save_std import save_image_std
    save_image_std(image, fn, fmt, exifinfo=exifinfo, pnginfo=pnginfo, metadata=metadata, raw=raw, lossless=lossless)
    return image


def atomically_save_image():
    Image.MAX_IMAGE_PIXELS = None # disable check in Pillow and rely on check below to allow large custom image sizes
    while True:
        params, filename, extension, exifinfo, filename_txt, is_grid = save_queue.get()
        savejob = shared.state.record('Save image')
        try:
            shared.state.image_history += 1
            if len(exifinfo) > 2:
                with open(paths.params_path, "w", encoding="utf8") as file:
                    file.write(exifinfo)
            fn = filename + extension
            filename = filename.strip()
            if extension[0] != '.': # add dot if missing
                extension = '.' + extension
            try:
                image_format = 'EXR' if extension.lower() == '.exr' else Image.registered_extensions()[extension.lower()]
            except Exception:
                log.warning(f'Save: unknown image format: {extension}')
                image_format = 'JPEG'
            exifinfo = (exifinfo or "") if shared.opts.image_metadata else ""
            # additional metadata saved in files
            if shared.opts.save_txt and len(exifinfo) > 0:
                try:
                    with open(filename_txt, "x", encoding="utf8") as file:
                        file.write(f"{exifinfo}\n")
                    log.info(f'Save: text="{filename_txt}" len={len(exifinfo)}')
                except FileExistsError:
                    log.warning(f'Save: text="{filename_txt}" already exists, skipping write')
                except Exception as e:
                    log.warning(f'Save failed: description={filename_txt} {e}')

            # actual save
            image = None
            t = time.time()
            try:
                image = save_image_to_file(params.image, fn, image_format, exifinfo=exifinfo, pnginfo=params.pnginfo, metadata=shared.opts.image_metadata, raw=params.raw)
            except Exception as e:
                log.error(f'Save failed: file="{fn}" format={image_format} {e}')
                errors.display(e, 'Image save')
            if image is None:
                log.error(f'Save failed: file="{fn}" format={image_format} image is None')
            else:
                t = time.time() - t
                size = os.path.getsize(fn) if os.path.exists(fn) else 0
                what = 'grid' if is_grid else 'image'
                method = 'imagecodecs' if shared.opts.image_advanced else 'pil'
                log.info(f'Save: {what}="{fn}" type={image_format} width={image.width} height={image.height} size={size} requested_depth={shared.opts.image_max_depth} requested_hdr={shared.opts.image_max_hdr} lossless={shared.opts.image_lossless} quality={shared.opts.image_quality} compression={shared.opts.image_compression} requested_method={method} time={t:.3f}')
                savejob.outputs.append(fn)

                if shared.opts.save_log_fn != '' and len(exifinfo) > 0:
                    try:
                        append_save_log(filename, exifinfo)
                    except Exception as e:
                        log.error(f'Save failed: json="{shared.opts.save_log_fn}" {e}')
        except Exception as e: # one failed save must not stop the thread every later save waits on
            log.error(f'Save failed: file="{filename}{extension}" {e}')
            errors.display(e, 'Image save')
        finally:
            savejob.end()
            save_queue.task_done()


save_queue: queue.Queue[tuple[script_callbacks.ImageSaveParams, str, str, str, str | None, bool]] = queue.Queue()
save_thread = threading.Thread(target=atomically_save_image, daemon=True)
save_thread.start()


def save_image(image,
               path=None,
               basename='',
               seed=None,
               prompt=None,
               extension=None,
               info=None,
               grid=False,
               pnginfo_section_name='parameters',
               p=None,
               existing_info=None,
               forced_filename=None,
               suffix='',
               save_to_dirs=None,
               raw=None,
            ):
    fn = f'{sys._getframe(2).f_code.co_name}:{sys._getframe(1).f_code.co_name}' # pylint: disable=protected-access
    debug_save(f'Save: fn={fn}') # pylint: disable=protected-access
    if image is None:
        log.warning('Image is none')
        return None, None, None
    if isinstance(image, list):
        if len(image) > 1:
            log.warning(f'Save: images={image} multiple images provided only the first one will be saved')
        image = image[0]
    if not check_grid_size([image]):
        return None, None, None
    if path is None or path == '': # set default path to avoid errors when functions are triggered manually or via api and param is not set
        path = paths.resolve_output_path(shared.opts.outdir_samples, shared.opts.outdir_save)
    base = path
    namegen = FilenameGenerator(p, seed, prompt, image, grid=grid)
    suffix = suffix if suffix is not None else ''
    basename = '' if basename is None else basename
    dirname = ''
    if save_to_dirs is not None and isinstance(save_to_dirs, str) and len(save_to_dirs) > 0:
        dirname = save_to_dirs
    elif shared.opts.save_to_dirs:
        dirname = namegen.apply(shared.opts.directories_filename_pattern or "[prompt_words]")
    if forced_filename is None:
        pattern = shared.opts.samples_filename_pattern or "[seq]-[prompt_words]"
        forced_filename = namegen.apply(pattern)
    decoration = forced_filename + suffix
    if basename and not decoration.startswith(basename):
        decoration = f"{basename}-{decoration}"
    subdir, stem = os.path.split(unicodedata.normalize('NFKC', decoration))
    folders = (Path(unicodedata.normalize('NFKC', dirname)), Path(subdir))
    directories = tuple(part for folder in folders for part in folder.parts[bool(folder.anchor):])
    extension = shared.opts.samples_format if extension is None else extension
    extension = unicodedata.normalize('NFKC', f'.{extension}').strip()
    filename = namegen.image_path(base, directories, stem, extension)
    pnginfo = existing_info or {}
    if info is None:
        info = image.info.get(pnginfo_section_name, '')
    if info is not None:
        pnginfo[pnginfo_section_name] = info

    params = script_callbacks.ImageSaveParams(image, p, filename, pnginfo, raw=raw)
    dirname = os.path.dirname(params.filename)
    if dirname is not None and len(dirname) > 0:
        os.makedirs(dirname, exist_ok=True)
    # callbacks
    script_callbacks.before_image_saved_callback(params)
    exifinfo = params.pnginfo.get('UserComment', '')
    exifinfo = exifinfo + ', ' if len(exifinfo) > 0 else ''
    exifinfo += params.pnginfo.get(pnginfo_section_name, '')
    _, file_ext = os.path.splitext(os.path.basename(params.filename))
    extension = extension if os.fspath(params.filename) == filename and filename.endswith(extension) else file_ext
    filename_txt = f"{os.fspath(params.filename).removesuffix(file_ext)}.txt" if shared.opts.save_txt and len(exifinfo) > 0 else None
    save_queue.put((params, os.fspath(params.filename).removesuffix(extension), extension, exifinfo, filename_txt, grid)) # actual save is executed in a thread that polls data from queue
    save_queue.join()
    if not hasattr(params.image, 'already_saved_as'):
        debug(f'Image marked: "{params.filename}"')
        params.image.already_saved_as = params.filename
    script_callbacks.image_saved_callback(params)
    filename = params.filename
    del params
    return filename, filename_txt, exifinfo
