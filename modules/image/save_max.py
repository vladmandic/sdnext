import os
import numpy as np
from modules.shared import opts
from modules.logger import log
from modules.image.save_max_meta import build_exif_bytes, png_inject_metadata, jxl_build_container, avif_build_container


debug_enabled = os.environ.get('SD_SAVE_DEBUG', None) is not None
FORMAT_CODEC_MAP = {
    'JPEG': ('jpeg_encode', 'JPEG12'),
    'PNG': ('png_encode', 'PNG'),
    'WEBP': ('webp_encode', 'WEBP'),
    'TIFF': ('tiff_encode', 'TIFF'),
    'JP2': ('jpeg2k_encode', 'JP2'),
    'JXL': ('jpegxl_encode', 'JXL'),
    'HEIF': ('heif_encode', 'HEIF'),
    'AVIF': ('avif_encode', 'AVIF'),
}


def check_imagecodecs_capabilities() -> tuple[str, dict[str, bool]]:
    import imagecodecs
    version = getattr(imagecodecs, '__version__', 'unknown')
    capabilities: dict[str, bool] = {}
    for fmt, (fn_name, flag_name) in FORMAT_CODEC_MAP.items():
        has_fn = callable(getattr(imagecodecs, fn_name, None))
        has_flag = bool(getattr(imagecodecs, flag_name, False))
        capabilities[fmt] = has_fn and has_flag
    return version, capabilities


def image_to_float(image, raw=None) -> np.ndarray:
    if raw is not None:
        arr = np.asarray(raw, dtype=np.float32)
        return np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    if image.mode == 'I;16':
        arr = np.asarray(image, dtype=np.float32) / 65535.0
    elif image.mode == 'F':
        arr = np.asarray(image, dtype=np.float32)
    else:
        target_mode = 'RGBA' if 'A' in image.getbands() else 'RGB'
        if image.mode != target_mode:
            image = image.convert(target_mode)
        arr = np.asarray(image, dtype=np.float32) / 255.0
    return np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)


def scale_uint(values: np.ndarray, bits: int, drop_alpha: bool = False) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if drop_alpha and arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]
    max_val = (1 << bits) - 1
    clipped = np.clip(arr, 0.0, 1.0)
    dtype = np.uint8 if bits <= 8 else np.uint16
    scaled = np.clip(np.round(clipped * max_val), 0, max_val).astype(dtype)
    return np.ascontiguousarray(scaled, dtype=dtype)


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


def save_image_max(image, fn, image_format, exifinfo='', pnginfo=None, metadata=True, raw=None) -> None:
    import imagecodecs
    fmt = (image_format or 'PNG').upper()
    if fmt == 'JPG':
        fmt = 'JPEG'
    elif fmt == 'JPEG2000':
        fmt = 'JP2'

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
    elif fmt == 'JXL':
        encoded = imagecodecs.jpegxl_encode(scale_uint(pixels, 16), level=float(opts.jpeg_quality), lossless=opts.webp_lossless)
    elif fmt == 'HEIF':
        encoded = imagecodecs.heif_encode(scale_uint(pixels, 16), level=opts.jpeg_quality)
    elif fmt == 'AVIF':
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
