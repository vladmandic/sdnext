import io
import os
from functools import lru_cache
import numpy as np
from modules.shared import opts
from modules.logger import log
from modules.image.save_max_meta import build_exif_bytes, png_inject_metadata, jxl_build_container, avif_build_container
from modules.image.save_helpers import image_to_float, scale_uint, sdr_to_hdr_linear, linear_srgb_to_bt2020_pq, analyze_sdr_quality, auto_tune_hdr_params, auto_tune_sdr_image, codec_effort


warned = False
debug_enabled = os.environ.get('SD_SAVE_DEBUG', None) is not None
imagecodecs_version = None
imagecodecs_capabilities = {}
FORMAT_CODEC_MAP = {
    'JPEG': ('jpeg_encode', 'JPEG'),
    'JPEGLI': ('jpegli_encode', 'JPEGLI'),
    'UltraHDR': ('ultrahdr_encode', 'ULTRAHDR'),
    'PNG': ('png_encode', 'PNG'),
    'WEBP': ('webp_encode', 'WEBP'),
    'TIFF': ('tiff_encode', 'TIFF'),
    'JP2': ('jpeg2k_encode', 'JPEG2K'),
    'JXL': ('jpegxl_encode', 'JPEGXL'),
    'HEIF': ('heif_encode', 'HEIF'),
    'AVIF': ('avif_encode', 'AVIF'),
    'EXR': ('exr_encode', 'EXR'),
}


def rgba(pixels):
    array = np.asarray(pixels, dtype=np.float32)
    if array.ndim == 2:
        array = array[:, :, None]
    if array.ndim != 3:
        raise ValueError(f'Unsupported image shape: {array.shape}')
    channels = array.shape[-1]
    if channels == 1:
        array = np.repeat(array, 3, axis=-1)
    elif channels == 2:
        array = np.concatenate((np.repeat(array[:, :, :1], 3, axis=-1), array[:, :, 1:2]), axis=-1)
    elif channels == 3:
        array = np.concatenate((array, np.ones((*array.shape[:2], 1), dtype=array.dtype)), axis=-1)
    elif channels != 4:
        raise ValueError(f'Unsupported image channels: {channels}')
    return np.ascontiguousarray(array)


def warn_once(message: str) -> None:
    global warned # pylint: disable=global-statement
    if not warned:
        log.warning(message)
        warned = True


@lru_cache(maxsize=1)
def check_imagecodecs_capabilities() -> tuple[str, dict[str, bool]]:
    from installer import install
    install('imagecodecs==2026.11.11', ignore=True)
    import imagecodecs
    version = getattr(imagecodecs, '__version__', 'unknown')
    requested = {
        flag_name.lower(): (fmt, fn_name)
        for fmt, (fn_name, flag_name) in FORMAT_CODEC_MAP.items()
    }
    capabilities: dict[str, bool] = {fmt: False for fmt in FORMAT_CODEC_MAP}
    registered = imagecodecs._codecs() # pylint: disable=protected-access
    if debug_enabled:
        stubs: list[str] = []
        available: list[str] = []
        unavailable: list[str] = []
    for name in registered:
        codec = getattr(imagecodecs, name.upper(), None)
        has_flag = bool(getattr(codec, 'available', codec))
        requested_codec = requested.get(name)
        encoder_name = requested_codec[1] if requested_codec else f'{name}_encode'
        encoder = getattr(imagecodecs, encoder_name, None)
        decoder = getattr(imagecodecs, f'{name}_decode', None)
        is_stub = any(
            callable(function) and (getattr(function, '__doc__', '') or '').startswith('Stub for imagecodecs.')
            for function in (encoder, decoder)
        )
        if requested_codec:
            fmt, _ = requested_codec
            capabilities[fmt] = callable(encoder) and has_flag and not is_stub
        if debug_enabled:
            if bool(getattr(codec, 'available', False)):
                available.append(name)
            elif is_stub:
                stubs.append(name)
            else:
                unavailable.append(name)
    if debug_enabled:
        log.debug(f'Imagecodecs: version={version}')
        log.debug(f'Imagecodecs: registered={registered}')
        log.debug(f'Imagecodecs: stubs={stubs}')
        log.debug(f'Imagecodecs: unavailable={unavailable}')
        log.debug(f'Imagecodecs: available={available}')
        log.debug(f'Imagecodecs: requested={capabilities}')
    log.debug(f"Save: imagecodecs={version} capabilities={capabilities}")
    return version, capabilities


def write_encoded_file(fn, encoded: bytes, exif_bytes: bytes | None, fmt: str) -> None:
    if not encoded:
        raise RuntimeError(f"fmt={fmt} empty encoded buffer")
    if fmt == 'JXL':
        encoded = jxl_build_container(encoded, exif_bytes)
    elif fmt == 'AVIF':
        encoded = avif_build_container(encoded, exif_bytes)
    if exif_bytes and fmt in {'JPEG', 'WEBP'}:
        import piexif
        inserted = io.BytesIO()
        piexif.insert(exif_bytes, encoded, inserted) # insert operates on encoded bytes so the target is left untouched
        encoded = inserted.getvalue()
    if hasattr(fn, 'write'): # a file-like target receives the bytes directly or rewrites a path in place
        fn.seek(0)
        fn.truncate()
        fn.write(encoded)
    else:
        with open(fn, 'wb') as f:
            f.write(encoded)


def save_image_max(image, fn, fmt, exifinfo='', pnginfo=None, metadata=True, raw=None, lossless=False) -> None:
    _, capabilities = check_imagecodecs_capabilities()
    import imagecodecs
    fmt = (fmt or 'PNG').upper()
    if fmt == 'JPG':
        fmt = 'JPEG'
    elif fmt == 'JPEG2000':
        fmt = 'JP2'

    pixels = image_to_float(image, raw=raw)
    stats = analyze_sdr_quality(pixels)
    log.debug(f'Image analysis: {stats}')
    if opts.image_optimize:
        pixels = auto_tune_sdr_image(pixels, stats)
        stats = analyze_sdr_quality(pixels)

    effort = codec_effort(fmt, opts.image_compression)
    if fmt == 'JPEG':
        if opts.image_max_hdr and capabilities.get('UltraHDR', False):
            hdr_params = auto_tune_hdr_params(stats)
            hdr_pixels = rgba(sdr_to_hdr_linear(image, raw=raw, **hdr_params)).astype(np.float16)
            sdr_pixels = scale_uint(rgba(image_to_float(image)), 8)
            encoded = imagecodecs.ultrahdr_encode(hdr_pixels, level=opts.image_quality, sdr=sdr_pixels, gamut=imagecodecs.ULTRAHDR.CG.BT_709, transfer=imagecodecs.ULTRAHDR.CT.LINEAR)
        elif lossless:
            encoded = imagecodecs.jpeg_encode(scale_uint(pixels, 8, drop_alpha=True), level=opts.image_quality, lossless=True, bitspersample=8, optimize=True, smoothing=False, subsampling='444')
        else:
            encoded = imagecodecs.jpeg_encode(scale_uint(pixels, 8, drop_alpha=True), level=opts.image_quality, lossless=False, bitspersample=8, optimize=True, smoothing=False)
    elif fmt == 'PNG':
        if opts.image_max_depth:
            encoded = imagecodecs.png_encode(scale_uint(pixels, 16), level=effort)
        else:
            encoded = imagecodecs.png_encode(scale_uint(pixels, 8), level=effort)
        encoded = png_inject_metadata(encoded, pnginfo=pnginfo, exifinfo=exifinfo, metadata=metadata)
    elif fmt == 'WEBP':
        encoded = imagecodecs.webp_encode(scale_uint(pixels, 8), level=float(effort if lossless else opts.image_quality), lossless=lossless)
    elif fmt == 'TIFF':
        description = exifinfo if exifinfo.isascii() else exifinfo.encode('latin-1', errors='replace') # imagecodecs encodes the description as ASCII; latin-1 bytes keep accents readable back
        if opts.image_max_depth:
            encoded = imagecodecs.tiff_encode(scale_uint(pixels, 16), compression='adobe_deflate', description=description)
        else:
            encoded = imagecodecs.tiff_encode(scale_uint(pixels, 8), compression='adobe_deflate', description=description)
    elif fmt == 'JP2':
        if opts.image_max_depth:
            encoded = imagecodecs.jpeg2k_encode(scale_uint(pixels, 16), level=0 if lossless else opts.image_quality, reversible=lossless)
        else:
            encoded = imagecodecs.jpeg2k_encode(scale_uint(pixels, 8), level=0 if lossless else opts.image_quality, reversible=lossless)
    elif fmt == 'HEIF':
        if opts.image_max_depth:
            encoded = imagecodecs.heif_encode(scale_uint(pixels, 16), level=None if lossless else opts.image_quality, bitspersample=16)
        else:
            encoded = imagecodecs.heif_encode(scale_uint(pixels, 12), level=None if lossless else opts.image_quality, bitspersample=12)
    elif fmt == 'JXL':
        if opts.image_max_hdr:
            pixels = sdr_to_hdr_linear(image, raw=raw)
            encoded = imagecodecs.jpegxl_encode(pixels, level=float(opts.image_quality), lossless=lossless, bitspersample=32, primaries='SRGB', transfer='LINEAR', whitepoint='D65', perceptualheuristics=False, effort=effort)
        elif opts.image_max_depth:
            encoded = imagecodecs.jpegxl_encode(scale_uint(pixels, 16), level=float(opts.image_quality), lossless=lossless, primaries='SRGB', transfer='SRGB', effort=effort)
        else:
            encoded = imagecodecs.jpegxl_encode(scale_uint(pixels, 8), level=float(opts.image_quality), lossless=lossless, primaries='SRGB', transfer='SRGB', effort=effort)
    elif fmt == 'AVIF':
        level = 100 if lossless else opts.image_quality
        pixelformat = 'YUV444' if lossless else 'YUV420'
        if opts.image_max_hdr:
            pixels = linear_srgb_to_bt2020_pq(sdr_to_hdr_linear(image, raw=raw))
            matrix = 'IDENTITY' if lossless else 'BT2020_NCL'
            encoded = imagecodecs.avif_encode(scale_uint(pixels, 10), level=level, bitspersample=10, speed=effort, pixelformat=pixelformat, primaries='BT2020', transfer='PQ', matrix=matrix, numthreads=8)
        elif opts.image_max_depth:
            from PIL import ImageCms
            icc_profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
            matrix = 'IDENTITY' if lossless else None
            encoded = imagecodecs.avif_encode(scale_uint(pixels, 12), level=level, bitspersample=12, speed=effort, pixelformat=pixelformat, matrix=matrix, iccprofile=icc_profile, numthreads=8)
        else:
            encoded = imagecodecs.avif_encode(scale_uint(pixels, 8), level=level, bitspersample=8, speed=effort, pixelformat=pixelformat, numthreads=8)
    elif fmt == 'EXR':
        if raw is not None:
            pixels = np.asarray(raw, dtype=np.float32)
        else:
            rgb = np.asarray(image.convert('RGB'), dtype=np.float32) / 255.0
            pixels = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        if exifinfo and metadata:
            warn_once('Save: EXR via imagecodecs drops metadata; generation text kept in .txt sidecar only')
        encoded = imagecodecs.exr_encode(pixels, compression='ZIP', colorinteropid='lin_rec709_scene')
    else:
        raise ValueError(f"Image: fmt={fmt} unsupported format")

    exif_bytes = build_exif_bytes(exifinfo=exifinfo, metadata=metadata)
    write_encoded_file(fn, encoded, exif_bytes, fmt)
    if debug_enabled:
        log.trace(f'Save: fmt={fmt} bytes={len(encoded)}')
