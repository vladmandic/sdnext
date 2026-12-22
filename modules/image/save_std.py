import os
import numpy as np
import piexif
import piexif.helper
from PIL import Image, PngImagePlugin, ImageCms
from modules.shared import opts
from modules.logger import log
from modules.image.save_helpers import codec_effort


debug_enabled = os.environ.get('SD_SAVE_DEBUG', None) is not None


def save_image_std(image, fn, fmt, exifinfo='', pnginfo=None, metadata=True, raw=None, lossless=False) -> None:
    saved = False
    exifinfo_dump = piexif.helper.UserComment.dump(exifinfo or '', encoding="unicode")
    exif_bytes = piexif.dump({"Exif": {piexif.ExifIFD.UserComment: exifinfo_dump}}) if metadata else None
    effort = codec_effort(fmt, opts.image_compression)
    if fmt == 'PNG':
        pnginfo_data = PngImagePlugin.PngInfo()
        for key, value in (pnginfo or {}).items():
            if key not in {'icc_profile', 'exif'}:
                pnginfo_data.add_text(key, str(value))
        save_args = {
            'compress_level': effort,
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
            'quality': opts.image_quality,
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
            'quality': opts.image_quality,
            'lossless': lossless,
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
        if lossless or opts.image_quality >= 100:
            save_args = { 'irreversible': False }
        else:
            # Map quality 1..99 to compression ratio ~100..1
            rate = max(1.0, (100 - opts.image_quality) * 0.5)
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
            'quality': opts.image_quality,
            'lossless': lossless or opts.image_quality == 100,
            'effort': effort,
        }
        if exif_bytes:
            save_args['exif'] = exif_bytes
    elif fmt == 'HEIF':
        if image.mode == 'I;16':
            image = image.point(lambda p: p * 0.0038910505836576).convert("RGB")
        if image.mode not in {'RGB', 'RGBA'}:
            image = image.convert("RGB")
        save_args = { 'quality': -1 if lossless else opts.image_quality }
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
            'quality': opts.image_quality,
            'range': 'full',
            'subsampling': '4:2:0',
            'speed': effort,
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
        save_exr(fn, linear, 'rec.709', exifinfo=exifinfo or '')
        saved = True
    else:
        save_args = {'quality': opts.image_quality}

    if not saved:
        if debug_enabled:
            log.trace(f'Save args: {save_args}')
        image.save(fn, format=fmt, **save_args)
