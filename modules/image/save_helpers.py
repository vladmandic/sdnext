import numpy as np
from modules.logger import log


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


def sdr_to_hdr_linear(image, raw=None, *, threshold: float = 0.45, headroom: float = 5.8, desaturate: float = 0.20, black_depth: float = 0.75) -> np.ndarray:
    log.debug(f'Image HDR: threshold={threshold} headroom={headroom} desaturate={desaturate} depth={black_depth}')
    """Expand normalized sRGB SDR values into punchy linear HDR samples with balanced deep blacks."""
    if not 0.0 <= threshold < 1.0:
        raise ValueError(f"HDR threshold must be in [0.0, 1.0), got {threshold}")
    if headroom < 0.0:
        raise ValueError(f"HDR headroom must be non-negative, got {headroom}")
    if not 0.0 <= desaturate <= 1.0:
        raise ValueError(f"HDR desaturate must be in [0.0, 1.0], got {desaturate}")
    if not 0.0 <= black_depth <= 1.0:
        raise ValueError(f"HDR black_depth must be in [0.0, 1.0], got {black_depth}")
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
        raise ValueError("HDR expansion expects finite sRGB samples")
    source = np.clip(source, 0.0, 1.0)
    if source.ndim == 2:
        color = source[..., None]
        alpha = None
        grayscale = True
        squeeze = True
    elif source.ndim == 3 and source.shape[-1] in (1, 2, 3, 4):
        channels = source.shape[-1]
        grayscale = channels in (1, 2)
        if channels == 1:
            color, alpha = source, None
        elif channels == 2:
            color, alpha = source[..., :1], source[..., 1:2]
        elif channels == 3:
            color, alpha = source, None
        else:
            color, alpha = source[..., :3], source[..., 3:4]
        squeeze = False
    else:
        raise ValueError(f"HDR expansion requires grayscale or RGB samples: shape={source.shape}")
    linear_color = np.where(color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4).astype(np.float32, copy=False)
    if grayscale:
        luminance = linear_color
    else:
        weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        luminance = np.sum(linear_color * weights, axis=-1, keepdims=True)
    span = 1.0 - threshold
    u = np.clip((luminance - threshold) / span, 0.0, 1.0)
    smooth = u * u * (3.0 - 2.0 * u)
    punch = smooth ** 1.08
    expanded_luminance = luminance + headroom * punch
    if black_depth > 0.0:
        shadow_zone = 0.07
        s = np.clip(1.0 - luminance / shadow_zone, 0.0, 1.0)
        s_smooth = s * s * (3.0 - 2.0 * s)
        toe_gain = np.clip(1.0 - black_depth * 0.85 * s_smooth, 0.04, 1.0)
        deep_pull = black_depth * 0.008 * (s_smooth ** 1.5)
        expanded_luminance = np.maximum(expanded_luminance * toe_gain - deep_pull, 0.0)
    scale = np.divide(expanded_luminance, luminance, out=np.ones_like(luminance), where=luminance > 0.0)
    scaled_color = linear_color * scale
    if not grayscale and desaturate > 0.0:
        blend = (desaturate * (u ** 2)).astype(np.float32, copy=False)
        scaled_color = (1.0 - blend) * scaled_color + blend * expanded_luminance
    if grayscale and squeeze:
        result = scaled_color[..., 0]
    elif alpha is not None:
        result = np.concatenate((scaled_color, alpha), axis=-1)
    else:
        result = scaled_color
    return np.ascontiguousarray(result, dtype=np.float32)


def analyze_sdr_quality(source: np.ndarray) -> dict:
    """Quickly analyze SDR input stats and potential HDR expansion watch-outs."""
    finite = np.isfinite(source)
    non_finite_count = int(np.size(source) - np.count_nonzero(finite))
    srgb = np.clip(np.where(finite, source, 0.0), 0.0, 1.0)
    if srgb.ndim == 2:
        color = srgb[..., None]
    elif srgb.ndim == 3 and srgb.shape[-1] in (1, 2, 3, 4):
        channels = srgb.shape[-1]
        color = srgb[..., :1] if channels in (1, 2) else srgb[..., :3]
    else:
        raise ValueError(f"Expected grayscale or RGB/RGBA image, got shape={srgb.shape}")
    h, w = color.shape[:2]
    step = max(1, int(np.sqrt((h * w) / 262144)))
    c = color[::step, ::step, :]
    if c.shape[-1] == 1:
        luma_srgb = c[..., 0]
    else:
        luma_srgb = 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]
    luma_linear = np.where(luma_srgb <= 0.04045, luma_srgb / 12.92, ((luma_srgb + 0.055) / 1.055) ** 2.4).astype(np.float32)
    p1, p5, p50, p95, p99 = np.percentile(luma_srgb, [1, 5, 50, 95, 99]).tolist()
    clipped_white_pct = float(np.mean(luma_srgb >= 0.996) * 100.0)
    crushed_black_pct = float(np.mean(luma_srgb <= 0.004) * 100.0)
    highlight_share_pct = float(np.mean(luma_linear >= 0.45) * 100.0)
    shadow_share_pct = float(np.mean(luma_linear <= 0.07) * 100.0)
    contrast_std = float(np.std(luma_srgb))
    mean_srgb = float(np.mean(luma_srgb))
    notes = []
    if non_finite_count > 0:
        notes.append("non finite values")
    if clipped_white_pct > 2.0:
        notes.append("clipped highlights")
    if crushed_black_pct > 5.0:
        notes.append("crushed shadows")
    if p5 > 0.08:
        notes.append("lifted blacks")
    if contrast_std < 0.14 or (p95 - p5) < 0.35:
        notes.append("low contrast")
    if highlight_share_pct < 1.0:
        notes.append("few highlights")
    return {
        "mean": round(mean_srgb, 2),
        "contrast": round(contrast_std, 2),
        "srgb": {"p1": round(p1, 2), "p5": round(p5, 2), "p50": round(p50, 2), "p95": round(p95, 2), "p99": round(p99, 2)},
        "shadows": round(shadow_share_pct, 1),
        "highlights": round(highlight_share_pct, 1),
        "clipped": round(clipped_white_pct, 1),
        "crushed": round(crushed_black_pct, 1),
        "note": notes,
    }


def auto_tune_hdr_params(stats: dict, *, threshold: float = 0.45, headroom: float = 5.8, desaturate: float = 0.20, black_depth: float = 0.75) -> dict:
    """Safely nudge HDR expansion parameters based on SDR quality stats."""
    notes = set(stats.get("note", []))
    srgb = stats.get("srgb", {})
    p5 = float(srgb.get("p5", 0.0))
    clipped = float(stats.get("clipped", 0.0))
    highlights = float(stats.get("highlights", 0.0))
    t = float(threshold)
    h = float(headroom)
    d = float(desaturate)
    b = float(black_depth)
    if "lifted blacks" in notes or p5 > 0.08:
        b += 0.12 if p5 <= 0.14 else 0.20
    if "crushed shadows" in notes:
        b -= 0.20
    if "low contrast" in notes:
        b += 0.08
        h += 0.40
        t -= 0.03
    if "few highlights" in notes or highlights < 1.0:
        t -= 0.05
        h += 0.50
    if "clipped highlights" in notes or clipped > 2.0:
        h -= 0.80
        d += 0.08
    return {
        "threshold": round(float(np.clip(t, 0.25, 0.75)), 4),
        "headroom": round(float(np.clip(h, 2.0, 8.0)), 4),
        "desaturate": round(float(np.clip(d, 0.0, 0.60)), 4),
        "black_depth": round(float(np.clip(b, 0.0, 0.90)), 4),
    }


def auto_tune_sdr_image(source: np.ndarray, stats: dict, *, strength: float = 0.75) -> np.ndarray:
    """Apply stronger SDR contrast and black-anchor polish based on quality stats."""
    srgb = np.clip(source.astype(np.float32, copy=False), 0.0, 1.0)
    if strength == 0.0:
        return np.ascontiguousarray(srgb, dtype=np.float32)
    notes = set(stats.get("note", []))
    p5 = float(stats.get("srgb", {}).get("p5", 0.0))
    crushed = float(stats.get("crushed", 0.0))
    black_lift = 0.0
    contrast_gain = 0.0
    if ("lifted blacks" in notes or p5 > 0.08) and (crushed < 3.0):
        black_lift = min(0.065, max(0.02, (p5 - 0.05) * 0.45)) * strength
    if "low contrast" in notes:
        contrast_gain = 0.14 * strength
    if "crushed shadows" in notes:
        black_lift *= 0.25
        contrast_gain *= 0.4
    out = srgb
    if contrast_gain > 0.0:
        out = np.clip(0.48 + (out - 0.48) * (1.0 + contrast_gain), 0.0, 1.0)
    if black_lift > 0.0:
        toe = np.clip(1.0 - out / 0.30, 0.0, 1.0)
        out = np.clip(out - black_lift * (toe * toe * (3.0 - 2.0 * toe)), 0.0, 1.0)
    return np.ascontiguousarray(out, dtype=np.float32)


def codec_effort(fmt: str, effort: int) -> int:
    """Map global opts.image_compression (1..9, default=5) to codec effort/speed.
    At default e=5:
      - PNG level -> 6 (clamped 0..9)
      - AVIF speed -> 6 (clamped 0..10; lower e -> faster/higher speed, higher e -> slower/lower speed)
      - JXL effort -> 7 (clamped 1..10)
      - WebP method -> 4 (clamped 0..6)
    """
    e = max(1, min(9, int(effort)))
    key = fmt.strip().upper()
    if key == "PNG": # e=5 -> 6; e=1 -> 2; e=9 -> 9 (clamped)
        return max(0, min(9, e + 1))
    if key == "AVIF": # e=5 -> 6; e=1 -> 10 (fastest); e=9 -> 2 (slow/thorough, avoiding speed=0..1 stall)
        return max(0, min(10, 11 - e))
    if key in {"JXL", "JPEGXL"}: # e=5 -> 7; e=1 -> 3; e=9 -> 10 (clamped)
        return max(1, min(10, e + 2))
    if key == "WEBP": # e=5 -> 4; e=1 -> 1; e=9 -> 6 (clamped)
        return max(0, min(6, round((e + 3) * 6 / 12)))
    return effort
