import numpy as np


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


def sdr_to_hdr_linear(image, raw=None) -> np.ndarray:
    """Expand normalized sRGB SDR values into linear HDR RGB samples."""
    if raw is None:
        source = image_to_float(image)
    else:
        source = np.asarray(raw)
        if np.issubdtype(source.dtype, np.integer):
            source = source.astype(np.float32) / np.iinfo(source.dtype).max
        else:
            source = image_to_float(image, raw=source)
    source = np.asarray(source, dtype=np.float32)
    if not np.isfinite(source).all():
        raise ValueError('HDR expansion expects finite sRGB samples')
    source = np.clip(source, 0.0, 1.0)
    if source.ndim == 2:
        color = source[..., None]
        alpha = None
        grayscale = True
        squeeze = True
    elif source.ndim == 3 and source.shape[-1] in (1, 2, 3, 4):
        grayscale = source.shape[-1] in (1, 2)
        color = source[..., :1] if grayscale else source[..., :3]
        alpha = source[..., 1:2] if source.shape[-1] == 2 else source[..., 3:4] if source.shape[-1] == 4 else None
        squeeze = False
    else:
        raise ValueError(f'HDR expansion requires grayscale or RGB samples: shape={source.shape}')

    color = np.where(color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4)
    if grayscale:
        luminance = color[..., :1]
    else:
        luminance = np.sum(color * np.array([0.2126, 0.7152, 0.0722], dtype=np.float32), axis=-1, keepdims=True)
    lift = np.maximum((luminance - 0.8) / 0.2, 0.0)
    expanded_luminance = luminance + 3.9 * lift**2
    scale = np.divide(expanded_luminance, luminance, out=np.ones_like(luminance), where=luminance > 0)
    color *= scale
    if grayscale:
        expanded = color[..., 0] if squeeze else color
    else:
        expanded = color
    if alpha is not None:
        expanded = np.concatenate((expanded, alpha), axis=-1)
    return np.ascontiguousarray(expanded, dtype=np.float32)


def linear_srgb_to_bt2020_pq(values: np.ndarray) -> np.ndarray:
    """Convert linear sRGB HDR samples to PQ-coded BT.2020 at 203 nits reference white."""
    source = np.asarray(values, dtype=np.float32)
    alpha = None
    if source.ndim == 2:
        color = np.repeat(source[..., None], 3, axis=-1)
    elif source.ndim == 3 and source.shape[-1] in (1, 2, 3, 4):
        channels = source.shape[-1]
        if channels <= 2:
            color = np.repeat(source[..., :1], 3, axis=-1)
            alpha = source[..., 1:2] if channels == 2 else None
        else:
            color = source[..., :3]
            alpha = source[..., 3:4] if channels == 4 else None
    else:
        raise ValueError(f'HDR AVIF conversion requires grayscale or RGB samples: shape={source.shape}')

    srgb_to_bt2020 = np.array([
        [0.6274039, 0.3292830, 0.0433131],
        [0.0690973, 0.9195404, 0.0113623],
        [0.0163914, 0.0880133, 0.8955953],
    ], dtype=np.float32)
    color = color @ srgb_to_bt2020.T
    luminance = color * np.float32(203.0 / 10000.0)
    m1, m2 = np.float32(2610 / 16384), np.float32(2523 / 32)
    c1, c2, c3 = np.float32(3424 / 4096), np.float32(2413 / 128), np.float32(2392 / 128)
    power = luminance**m1
    pq = ((c1 + c2 * power) / (1 + c3 * power))**m2
    if alpha is not None:
        pq = np.concatenate((pq, alpha), axis=-1)
    return np.ascontiguousarray(pq, dtype=np.float32)
