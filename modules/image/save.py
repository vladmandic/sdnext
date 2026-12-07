import os
import sys
import json
import queue
import datetime as dt
import threading
import numpy as np
import piexif.helper
from PIL import Image, PngImagePlugin, ImageCms
from modules import shared, script_callbacks, errors, paths
from modules.logger import log
from modules.image.grid import check_grid_size
from modules.image.namegen import FilenameGenerator


debug = log.trace if os.environ.get('SD_PATH_DEBUG', None) is not None else lambda *args, **kwargs: None
debug_enabled = os.environ.get('SD_SAVE_DEBUG', None) is not None
debug_save = log.trace if os.environ.get('SD_SAVE_DEBUG', None) is not None else lambda *args, **kwargs: None
capabilities = {}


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


def save_image_to_file(image, fn, image_format, exifinfo='', pnginfo=None, metadata=True, raw=None):
    fmt = (image_format or 'PNG').upper()
    if fmt == 'JPG':
        fmt = 'JPEG'
    elif fmt == 'JPEG2000':
        fmt = 'JP2'

    exifinfo_dump = piexif.helper.UserComment.dump(exifinfo or '', encoding="unicode")
    exif_bytes = piexif.dump({"Exif": {piexif.ExifIFD.UserComment: exifinfo_dump}}) if metadata else None
    save_args = {}
    saved = False

    if shared.opts.image_max_depth or shared.opts.image_max_hdr:
        global capabilities # pylint: disable=global-statement
        if not capabilities:
            try:
                from modules.image.save_max import check_imagecodecs_capabilities
                ver, capabilities = check_imagecodecs_capabilities()
                log.debug(f"Save: imagecodecs={ver} capabilities={capabilities}")
            except Exception as e:
                log.warning(f"Save: {e}")
                if debug_enabled:
                    errors.display(e, 'save')
        if debug_enabled:
            log.debug(f"Save: fmt={fmt} capabilities={capabilities.get(fmt, False)}")
        if capabilities.get(fmt, False):
            try:
                from modules.image.save_max import save_image_max
                save_image_max(image, fn, fmt, exifinfo=exifinfo, pnginfo=pnginfo, metadata=metadata, raw=raw, hdr=shared.opts.image_max_hdr)
                saved = True
            except Exception as e:
                capabilities[fmt] = False
                log.warning(f"Save: {e}")
                if debug_enabled:
                    if raw is not None:
                        log.warning(f'Save: shape={raw.shape} dtype={raw.dtype} fmt={fmt}')
                    errors.display(e, 'save')

    if fmt == 'PNG':
        pnginfo_data = PngImagePlugin.PngInfo()
        for key, value in (pnginfo or {}).items():
            if key not in {'icc_profile', 'exif'}:
                pnginfo_data.add_text(key, str(value))
        save_args = {
            'compress_level': 6,
            'pnginfo': pnginfo_data if metadata else None,
        }
    elif fmt == 'JPEG':
        if image.mode == 'RGBA':
            log.warning('Save: removing alpha channel')
            image = image.convert("RGB")
        elif image.mode == 'I;16':
            image = image.point(lambda p: p * 0.0038910505836576).convert("L")
        elif image.mode not in {'RGB', 'L'}:
            image = image.convert("RGB")
        save_args = {
            'optimize': True,
            'quality': shared.opts.jpeg_quality,
        }
        if exif_bytes:
            save_args['exif'] = exif_bytes
    elif fmt == 'WEBP':
        if image.mode == 'I;16':
            image = image.point(lambda p: p * 0.0038910505836576).convert("RGB")
        elif image.mode not in {'RGB', 'RGBA', 'L', 'LA'}:
            image = image.convert("RGB")
        save_args = {
            'optimize': True,
            'quality': shared.opts.jpeg_quality,
            'lossless': shared.opts.webp_lossless,
        }
        if exif_bytes:
            save_args['exif'] = exif_bytes
    elif fmt == 'TIFF':
        if image.mode == 'P':
            image = image.convert("RGB")
        save_args = {
            'compression': 'tiff_adobe_deflate',
        }
        if metadata and exifinfo:
            from PIL.TiffImagePlugin import ImageFileDirectory_v2
            tiffinfo = ImageFileDirectory_v2()
            tiffinfo[270] = str(exifinfo)
            save_args['tiffinfo'] = tiffinfo
    elif fmt == 'JP2':
        fmt = 'JPEG2000'
        if image.mode == 'I;16':
            image = image.point(lambda p: p * 0.0038910505836576).convert("RGB")
        elif image.mode not in {'RGB', 'RGBA', 'L'}:
            image = image.convert("RGB")
        if shared.opts.webp_lossless or shared.opts.jpeg_quality >= 100:
            save_args = {
                'irreversible': False,
            }
        else:
            # Map quality 1..99 to compression ratio ~100..1
            rate = max(1.0, (100 - shared.opts.jpeg_quality) * 0.5)
            save_args = {
                'irreversible': True,
                'quality_mode': 'rates',
                'quality_layers': [rate],
            }
    elif fmt == 'JXL':
        if image.mode == 'I;16':
            image = image.point(lambda p: p * 0.0038910505836576).convert("RGB")
        if image.mode not in {'RGB', 'RGBA'}:
            image = image.convert("RGBA")
        save_args = {
            'quality': shared.opts.jpeg_quality,
            'lossless': shared.opts.webp_lossless,
        }
        if exif_bytes:
            save_args['exif'] = exif_bytes
    elif fmt == 'HEIF':
        if image.mode == 'I;16':
            image = image.point(lambda p: p * 0.0038910505836576).convert("RGB")
        if image.mode not in {'RGB', 'RGBA'}:
            image = image.convert("RGB")
        save_args = {
            'quality': -1 if shared.opts.webp_lossless else shared.opts.jpeg_quality,
        }
        if exif_bytes:
            save_args['exif'] = exif_bytes
    elif fmt == 'AVIF':
        if image.mode == 'I;16':
            image = image.point(lambda p: p * 0.0038910505836576).convert("RGB")
        if image.mode not in {'RGB', 'RGBA'}:
            image = image.convert("RGB")
        srgb_profile = ImageCms.createProfile("sRGB")
        icc_profile = ImageCms.ImageCmsProfile(srgb_profile).tobytes()
        save_args = {
            'quality': shared.opts.jpeg_quality,
            'range': 'full',
            'subsampling': '4:2:0',
            'speed': 4,
            'icc_profile': icc_profile,
        }
        if exif_bytes:
            save_args['exif'] = exif_bytes
    elif fmt == 'EXR':
        from modules.image.exr import save_exr
        if isinstance(raw, Image.Image):
            rgb = np.asarray(raw.convert('RGB'), dtype=np.float32) / 255.0
        elif raw is not None:
            rgb = np.asarray(raw, dtype=np.float32)
        else:
            rgb = np.asarray(image.convert('RGB'), dtype=np.float32) / 255.0
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        save_exr(fn, linear, 'rec.709')
        saved = True
    else:
        save_args = {'quality': shared.opts.jpeg_quality}

    if not saved:
        debug_save(f'Save args: {save_args}')
        image.save(fn, format=fmt, **save_args)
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
                image_format = 'EXR' if extension.lower() == '.exr' else Image.registered_extensions()[extension]
            except Exception:
                log.warning(f'Save: unknown image format: {extension}')
                image_format = 'JPEG'
            exifinfo = (exifinfo or "") if shared.opts.image_metadata else ""
            # additional metadata saved in files
            if shared.opts.save_txt and len(exifinfo) > 0:
                try:
                    with open(filename_txt, "w", encoding="utf8") as file:
                        file.write(f"{exifinfo}\n")
                    log.info(f'Save: text="{filename_txt}" len={len(exifinfo)}')
                except Exception as e:
                    log.warning(f'Save failed: description={filename_txt} {e}')

            # actual save
            image = None
            try:
                image = save_image_to_file(params.image, fn, image_format, exifinfo=exifinfo, pnginfo=params.pnginfo, metadata=shared.opts.image_metadata, raw=params.raw)
            except Exception as e:
                log.error(f'Save failed: file="{fn}" format={image_format} {e}')
                errors.display(e, 'Image save')
            if image is None:
                log.error(f'Save failed: file="{fn}" format={image_format} image is None')
            else:
                size = os.path.getsize(fn) if os.path.exists(fn) else 0
                what = 'grid' if is_grid else 'image'
                log.info(f'Save: {what}="{fn}" type={image_format} width={image.width} height={image.height} size={size} max={shared.opts.image_max_depth} hdr={shared.opts.image_max_hdr} quality={shared.opts.jpeg_quality}')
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
               extension=shared.opts.samples_format,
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
    if save_to_dirs is not None and isinstance(save_to_dirs, str) and len(save_to_dirs) > 0:
        dirname = save_to_dirs
        path = os.path.join(path, dirname)
    elif shared.opts.save_to_dirs:
        dirname = namegen.apply(shared.opts.directories_filename_pattern or "[prompt_words]")
        path = os.path.join(path, dirname)
    if forced_filename is None:
        if shared.opts.samples_filename_pattern and len(shared.opts.samples_filename_pattern) > 0:
            file_decoration = shared.opts.samples_filename_pattern
        else:
            file_decoration = "[seq]-[prompt_words]"
        file_decoration = namegen.apply(file_decoration)
        file_decoration += suffix
        if file_decoration.startswith(basename):
            basename = ''
        filename = os.path.join(path, f"{file_decoration}.{extension}") if basename == '' else os.path.join(path, f"{basename}-{file_decoration}.{extension}")
    else:
        forced_filename += suffix
        if forced_filename.startswith(basename):
            basename = ''
        filename = os.path.join(path, f"{forced_filename}.{extension}") if basename == '' else os.path.join(path, f"{basename}-{forced_filename}.{extension}")
    pnginfo = existing_info or {}
    if info is None:
        info = image.info.get(pnginfo_section_name, '')
    if info is not None:
        pnginfo[pnginfo_section_name] = info

    params = script_callbacks.ImageSaveParams(image, p, filename, pnginfo, raw=raw)
    params.filename = namegen.sanitize(filename, base=base)
    dirname = os.path.dirname(params.filename)
    if dirname is not None and len(dirname) > 0:
        os.makedirs(dirname, exist_ok=True)
    params.filename = namegen.sequence(params.filename)
    params.filename = namegen.sanitize(params.filename, base=base)
    # callbacks
    script_callbacks.before_image_saved_callback(params)
    exifinfo = params.pnginfo.get('UserComment', '')
    exifinfo = exifinfo + ', ' if len(exifinfo) > 0 else ''
    exifinfo += params.pnginfo.get(pnginfo_section_name, '')
    filename, extension = os.path.splitext(params.filename)
    filename_txt = f"{filename}.txt" if shared.opts.save_txt and len(exifinfo) > 0 else None
    save_queue.put((params, filename, extension, exifinfo, filename_txt, grid)) # actual save is executed in a thread that polls data from queue
    save_queue.join()
    if not hasattr(params.image, 'already_saved_as'):
        debug(f'Image marked: "{params.filename}"')
        params.image.already_saved_as = params.filename
    script_callbacks.image_saved_callback(params)
    filename = params.filename
    del params
    return filename, filename_txt, exifinfo
