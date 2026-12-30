import sys
import numpy as np
from PIL import Image, ImageFile


# 3.5.x is the first release that accepts file objects (used by the PIL reader/writer below)
# 3.5.3+ ships wheels for python 3.11-3.15 but requires python>=3.11; 3.5.2 is the last release with python 3.10 wheels
OPENEXR_VERSION = '3.5.5' if sys.version_info >= (3, 11) else '3.5.2'

_CHROMATICITIES = {
    'rec.709': ((0.640, 0.330), (0.300, 0.600), (0.150, 0.060), (0.3127, 0.3290)),
    'rec.2020': ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046), (0.3127, 0.3290)),
    'dci-p3': ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060), (0.3127, 0.3290)),
}


def install_exr():
    from installer import install
    install(f'OpenEXR=={OPENEXR_VERSION}', 'OpenEXR', quiet=True)


def ascii_metadata(text: str) -> str:
    """EXR string attributes are ASCII by spec; cast unicode to visible \\x and \\u escapes so it survives every reader."""
    return text.encode('ascii', 'backslashreplace').decode('ascii')


def save_exr(path: str, rgb: np.ndarray, gamut: str = 'Rec.2020', exifinfo: str = '') -> None:
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f'expected HxWx3 RGB image, got {rgb.shape}')
    install_exr()
    import OpenEXR
    primaries = _CHROMATICITIES[gamut.lower()]
    header = {
        'compression': OpenEXR.ZIP_COMPRESSION, # pylint: disable=c-extension-no-member
        'type': OpenEXR.scanlineimage, # pylint: disable=c-extension-no-member
        'chromaticities': tuple(value for point in primaries for value in point),
    }
    if exifinfo:
        header['description'] = ascii_metadata(str(exifinfo))
    channels = {name: np.ascontiguousarray(rgb[:, :, index], dtype=np.float32) for index, name in enumerate(('R', 'G', 'B'))}
    with OpenEXR.File(header, channels) as output: # pylint: disable=c-extension-no-member
        output.write(path)


class EXRImageFile(ImageFile.ImageFile):
    format = "EXR"
    format_description = "OpenEXR HDR image"

    def _open(self) -> None:
        # pylint: disable=access-member-before-definition, attribute-defined-outside-init
        install_exr()
        import OpenEXR
        with OpenEXR.File(self.fp, separate_channels=True) as exr: # pylint: disable=c-extension-no-member
            part = exr.parts[0]
            dw_min, dw_max = part.header["dataWindow"]
            width = int(dw_max[0] - dw_min[0] + 1)
            height = int(dw_max[1] - dw_min[1] + 1)
            channels = part.channels
            has_alpha = "A" in channels
            names = ("R", "G", "B", "A") if has_alpha else ("R", "G", "B")
            planes = [
                np.asarray(channels[name].pixels, dtype=np.float32) if name in channels
                else np.ones((height, width), dtype=np.float32)
                for name in names
            ]
        with OpenEXR.File(self.fp) as exr_file: # pylint: disable=c-extension-no-member
            description = exr_file.header().get('description', '') # metadata written by save_exr lands in image.info
        rgba_f32 = np.stack(planes, axis=-1)
        u8 = (np.clip(rgba_f32, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

        self._size = (width, height)
        self._mode = "RGBA" if has_alpha else "RGB"
        self.tile = []
        if description:
            from modules.image.metadata import unescape_ascii_metadata as _unescape # keep modules lazy-free at import time
            self.info['parameters'] = _unescape(description)
        self._decoded_bytes = u8.tobytes()

    def load(self):
        # pylint: disable=access-member-before-definition, attribute-defined-outside-init
        if self._im is None and hasattr(self, "_decoded_bytes"):
            self.im = Image.frombytes(self._mode, self.size, self._decoded_bytes).im
            del self._decoded_bytes
        image = super().load()
        if self._exclusive_fp and self.fp is not None:
            self.fp.close()
            self.fp = None
        return image


def save_pil(im, fp, filename: str) -> None: # pylint: disable=unused-argument
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    save_exr(fp, arr)


def register_openexr() -> None:
    Image.register_open(EXRImageFile.format, EXRImageFile, lambda p: p[:4] == b"\x76\x2f\x31\x01")
    Image.register_save(EXRImageFile.format, save_pil)
    Image.register_extension(EXRImageFile.format, ".exr")
