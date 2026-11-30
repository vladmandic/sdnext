import os
import numpy as np
from modules.shared import opts
from modules.logger import log
from modules.image.save_max_meta import build_exif_bytes, png_inject_metadata, jxl_build_container, avif_build_container
from modules.image.save_max_hdr import image_to_float, scale_uint, sdr_to_hdr_linear, linear_srgb_to_bt2020_pq


warned = False
debug_enabled = os.environ.get('SD_SAVE_DEBUG', None) is not None
FORMAT_CODEC_MAP = {
    'JPEG': ('jpeg_encode', 'JPEG'),
    'PNG': ('png_encode', 'PNG'),
    'WEBP': ('webp_encode', 'WEBP'),
    'TIFF': ('tiff_encode', 'TIFF'),
    'JP2': ('jpeg2k_encode', 'JPEG2K'),
    'JXL': ('jpegxl_encode', 'JPEGXL'),
    'HEIF': ('heif_encode', 'HEIF'),
    'AVIF': ('avif_encode', 'AVIF'),
}


def warn_once(message: str) -> None:
    global warned # pylint: disable=global-statement
    if not warned:
        log.warning(message)
        warned = True


def check_imagecodecs_capabilities() -> tuple[str, dict[str, bool]]:
    from installer import install
    install('imagecodecs', ignore=True)
    import imagecodecs
    version = getattr(imagecodecs, '__version__', 'unknown')
    capabilities: dict[str, bool] = {}
    for fmt, (fn_name, flag_name) in FORMAT_CODEC_MAP.items():
        has_fn = callable(getattr(imagecodecs, fn_name, None))
        codec = getattr(imagecodecs, flag_name, False)
        has_flag = bool(getattr(codec, 'available', codec))
        capabilities[fmt] = has_fn and has_flag
    return version, capabilities


def write_encoded_file(fn: str, encoded: bytes, exif_bytes: bytes | None, fmt: str) -> None:
    if not encoded:
        raise RuntimeError(f"fmt={fmt} empty encoded buffer")
    if fmt == 'JXL':
        encoded = jxl_build_container(encoded, exif_bytes)
    elif fmt == 'AVIF':
        encoded = avif_build_container(encoded, exif_bytes)
    with open(fn, 'wb') as f:
        f.write(encoded)
    if exif_bytes and fmt in {'JPEG', 'WEBP'}:
        import piexif
        piexif.insert(exif_bytes, fn)


def save_image_max(image, fn, image_format, exifinfo='', pnginfo=None, metadata=True, raw=None, hdr: bool = False) -> None:
    import imagecodecs
    fmt = (image_format or 'PNG').upper()
    if fmt == 'JPG':
        fmt = 'JPEG'
    elif fmt == 'JPEG2000':
        fmt = 'JP2'
    if hdr and fmt not in {'JXL', 'AVIF'}:
        warn_once(f'Save: fmt={fmt} available="JXL, AVIF" HDR output not supported')

    pixels = image_to_float(image, raw=raw)

    if fmt == 'JPEG':
        encoded = imagecodecs.jpeg_encode(scale_uint(pixels, 12, drop_alpha=True), level=opts.jpeg_quality, bitspersample=12)
    elif fmt == 'PNG':
        encoded = imagecodecs.png_encode(scale_uint(pixels, 16), level=6)
        encoded = png_inject_metadata(encoded, pnginfo=pnginfo, exifinfo=exifinfo, metadata=metadata)
    elif fmt == 'WEBP':
        encoded = imagecodecs.webp_encode(scale_uint(pixels, 8), level=float(opts.jpeg_quality), lossless=opts.webp_lossless)
    elif fmt == 'TIFF':
        encoded = imagecodecs.tiff_encode(scale_uint(pixels, 16), compression='adobe_deflate', description=exifinfo)
    elif fmt == 'JP2':
        encoded = imagecodecs.jpeg2k_encode(scale_uint(pixels, 16), level=opts.jpeg_quality)
    elif fmt == 'HEIF':
        encoded = imagecodecs.heif_encode(scale_uint(pixels, 16), level=opts.jpeg_quality)
    elif fmt == 'JXL':
        if hdr:
            pixels = sdr_to_hdr_linear(image, raw=raw)
            encoded = imagecodecs.jpegxl_encode(pixels, level=float(opts.jpeg_quality), lossless=opts.webp_lossless, bitspersample=32, primaries='SRGB', transfer='LINEAR', whitepoint='D65', perceptualheuristics=False)
        else:
            pixels = scale_uint(pixels, 16)
            encoded = imagecodecs.jpegxl_encode(pixels, level=float(opts.jpeg_quality), lossless=opts.webp_lossless, primaries='SRGB', transfer='SRGB')
    elif fmt == 'AVIF':
        if hdr:
            pixels = linear_srgb_to_bt2020_pq(sdr_to_hdr_linear(image, raw=raw))
            encoded = imagecodecs.avif_encode(scale_uint(pixels, 10), level=opts.jpeg_quality, bitspersample=10, speed=4, pixelformat='YUV420', primaries='BT2020', transfer='PQ', matrix='BT2020_NCL')
        else:
            from PIL import ImageCms
            icc_profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
            encoded = imagecodecs.avif_encode(scale_uint(pixels, 12), level=opts.jpeg_quality, bitspersample=12, speed=4, pixelformat='YUV420', iccprofile=icc_profile)
    elif fmt == 'EXR':
        from modules.image.exr import save_exr
        if raw is not None:
            linear = np.asarray(raw, dtype=np.float32)
        else:
            rgb = np.asarray(image.convert('RGB'), dtype=np.float32) / 255.0
            linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        save_exr(fn, linear, 'rec.709')
        return
    else:
        raise ValueError(f"fmt={fmt} unsupported max-depth")

    exif_bytes = build_exif_bytes(exifinfo=exifinfo, metadata=metadata)
    write_encoded_file(fn, encoded, exif_bytes, fmt)
    if debug_enabled:
        log.debug(f'Save: fmt={fmt} bytes={len(encoded)}')
