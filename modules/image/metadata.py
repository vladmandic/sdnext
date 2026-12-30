import io
import re
import json
from PIL import Image, ExifTags, TiffTags
from PIL.TiffImagePlugin import IFDRational


_UNESCAPE_RE = re.compile(r'\\x([0-9a-fA-F]{1,2})|\\u([0-9a-fA-F]{4})')


def unescape_ascii_metadata(text: str) -> str:
    """Reverses the backslashreplace cast from the EXR writer; plain text passes through untouched."""
    def convert(match: re.Match) -> str:
        if match.group(1) is not None:
            return chr(int(match.group(1), 16))
        return chr(int(match.group(2), 16))
    return _UNESCAPE_RE.sub(convert, text)


def safe_decode_string(s: bytes, *, ascii_tag: bool = False, exif_tag: bool = True):
    preferred = {
        b'ASCII\x00\x00\x00': ('ascii',),
        b'UNICODE\x00': (), # use the BOM or the existing UTF-16 byte-order checks below
        b'JIS\x00\x00\x00\x00\x00': ('iso2022_jp', 'shift_jis'), # escaped JIS and the piexif encoding
        b'\x00' * 8: (), # undefined charset, use the fallback order
    }.get(s[:8]) if exif_tag else None
    if ascii_tag and s.isascii():
        preferred = ('ascii',)
    elif preferred is not None:
        s = s[8:]
    else:
        preferred = ()
        s = s.removeprefix(b'UNICODE').removeprefix(b'ASCII').removeprefix(b'\x00') # legacy prefixes
    if s.startswith((b'\xff\xfe', b'\xfe\xff')):
        preferred += ('utf-16',)
    for encoding in (*preferred, "utf-16-le", "utf-16-be", "utf-8", "utf-16", "ascii", "latin_1", "cp1252", "cp437"):
        try:
            if encoding == "utf-16-le":
                if not (len(s) >= 2 and len(s) % 2 == 0 and all(b == 0 for b in s[1 : min(len(s), 20) : 2])): # not utf-16-le
                    continue
            val = s.decode(encoding, errors="strict")
            val = re.sub(r'[\x00-\x08]', '', val).strip() # remove padding while preserving internal tabs
            if len(val) == 0: # remove empty strings
                val = None
            # debug(f'Metadata: decode="{val}" encoding="{encoding}"')
            return val
        except Exception:
            pass
    return None


def parse_comfy_metadata(data: dict):
    def parse_workflow():
        res = ''
        try:
            txt = data.get('workflow', {})
            dct = json.loads(txt)
            nodes = len(dct.get('nodes', []))
            version = dct.get('extra', {}).get('frontendVersion', 'unknown')
            if version is not None:
                res = f" | Version: {version} | Nodes: {nodes}"
        except Exception:
            pass
        return res

    def parse_prompt():
        res = ''
        try:
            txt = data.get('prompt', {})
            dct = json.loads(txt)
            for val in dct.values():
                inp = val.get('inputs', {})
                if 'model' in inp:
                    model = inp.get('model', None)
                    if isinstance(model, str) and len(model) > 0:
                        res += f" | Model: {model} | Class: {val.get('class_type', '')}"
        except Exception:
            pass
        return res

    workflow = parse_workflow()
    prompt = parse_prompt()
    if len(workflow) > 0 or len(prompt) > 0:
        parsed = f'App: ComfyUI{workflow}{prompt}'
        # log.info(f'Image metadata: {parsed}')
        # debug(f'Metadata: comfy="{parsed}"')
        return parsed
    return ''


def parse_invoke_metadata(data: dict):
    def parse_metadata():
        res = ''
        try:
            txt = data.get('invokeai_metadata', {})
            dct = json.loads(txt)
            if 'app_version' in dct:
                version = dct['app_version']
                if isinstance(version, str) and len(version) > 0:
                    res += f" | Version: {version}"
        except Exception:
            pass
        return res

    metadata = parse_metadata()
    if len(metadata) > 0:
        parsed = f'App: InvokeAI{metadata}'
        # log.info(f'Image metadata: {parsed}')
        # debug(f'Metadata: invoke="{parsed}"')
        return parsed
    return ''


def parse_novelai_metadata(data: dict):
    geninfo = ''
    if data.get("Software", None) == "NovelAI":
        try:
            dct = json.loads(data["Comment"])
            from modules import sd_samplers
            sampler = sd_samplers.samplers_map.get(dct["sampler"], "Euler a")
            geninfo = f'{data["Description"]} Negative prompt: {dct["uc"]} Steps: {dct["steps"]}, Sampler: {sampler}, CFG scale: {dct["scale"]}, Seed: {dct["seed"]}, CLiP-skip: 2, ENSD: 31337'
            # debug(f'Metadata: novelai="{geninfo}"')
            return geninfo
        except Exception:
            pass
    return ''


def parse_xmp_metadata(data: dict):
    # Extract XMP dc:subject tags into a readable field
    geninfo = ''
    xmp_raw = data.get("xmp")
    if xmp_raw and isinstance(xmp_raw, (str, bytes)):
        xmp_str = xmp_raw if isinstance(xmp_raw, str) else xmp_raw.decode("utf-8", errors="replace")
        xmp_tags = re.findall(r"<rdf:li>([^<]+)</rdf:li>", xmp_str)
        if xmp_tags:
            geninfo = f"XMP Tags: {', '.join(xmp_tags)}"
            # debug(f'Metadata: xmp="{geninfo}"')
            return geninfo
    return ''


def _decode_tiff_value(key, value):
    if isinstance(value, IFDRational):
        return float(value) if value.denominator else None
    if isinstance(value, tuple):
        return tuple(_decode_tiff_value(key, item) for item in value)
    if key == 'UserComment' and isinstance(value, bytes):
        from piexif.helper import UserComment
        try:
            return UserComment.load(value)
        except ValueError:
            return safe_decode_string(value)
    return value


def read_info_from_image(image: Image.Image | str, watermark: bool = False) -> tuple[str, dict]:
    if image is None:
        return '', {}
    if isinstance(image, str):
        try:
            image = Image.open(image)
            image.load()
        except Exception:
            return '', {}
    try:
        image.load() # metadata such as png text chunks is only populated into image.info after load
    except Exception:
        pass

    tags = {TiffTags.TAGS.get(tag): image.tag_v2[tag] for tag in image.tag_v2} if hasattr(image, 'tag_v2') else {} # ty: ignore[not-iterable]
    items = dict(image.info) if image.info else {}  # copy so popping doesn't mutate the source image's info dict
    # extend items with tags
    items.update(tags)
    if hasattr(image, 'tag_v2'): # Pillow can also put rationals in image.info['resolution']
        items = {key: _decode_tiff_value(key, value) for key, value in items.items()}

    geninfo = items.pop('parameters', None) or items.pop('UserComment', None) or items.pop('ImageDescription', None) or ''
    if isinstance(geninfo, dict):
        if 'UserComment' in geninfo:
            geninfo = geninfo['UserComment'] # Info was nested
        else:
            geninfo = '' # Unknown format. Ignore contents
        items['UserComment'] = geninfo

    if "exif" in items:
        try:
            import piexif
            exif = piexif.load(items["exif"])
        except Exception:
            exif = {}
        for ifd, subkey in exif.items():
            # debug(f'Metadata EXIF: key="{ifd}" subkey="{subkey}" type="{type(subkey)}"')
            if isinstance(subkey, dict):
                exif_tags = piexif.TAGS.get(ifd, {})
                for key, val in subkey.items():
                    if isinstance(val, bytes): # decode bytestring
                        ascii_tag = exif_tags.get(key, {}).get('type') == piexif.TYPES.Ascii
                        val = safe_decode_string(val, ascii_tag=ascii_tag)
                    if isinstance(val, tuple) and isinstance(val[0], int) and isinstance(val[1], int) and val[1] > 0: # convert camera ratios
                        val = round(val[0] / val[1], 2)
                    if val is not None and key in ExifTags.TAGS: # add known tags
                        if ExifTags.TAGS[key] == 'UserComment': # add geninfo from UserComment
                            geninfo = str(val)
                            items['parameters'] = val
                        else:
                            items[ExifTags.TAGS[key]] = val
                    elif val is not None and key in ExifTags.GPSTAGS:
                        items[ExifTags.GPSTAGS[key]] = val

    if watermark:
        from modules.image.watermark import get_watermark
        wm = get_watermark(image)
        if wm != '':
            # debug(f'Metadata: watermark="{wm}"')
            # geninfo += f' Watermark: {wm}'
            items['watermark'] = wm

    for key, val in items.items():
        if isinstance(val, bytes): # decode bytestring
            items[key] = safe_decode_string(val, exif_tag=key in tags)
            # debug(f'Metadata: key="{key}" value="{items[key]}"')

    geninfo += parse_comfy_metadata(items)
    geninfo += parse_invoke_metadata(items)
    geninfo += parse_novelai_metadata(items)
    geninfo += parse_xmp_metadata(items)

    for key in ['exif', 'ExifOffset', 'JpegIFOffset', 'JpegIFByteCount', 'ExifVersion', 'icc_profile', 'jfif', 'jfif_version', 'jfif_unit', 'jfif_density', 'adobe', 'photoshop', 'loop', 'duration', 'dpi', 'xmp']: # remove unwanted tags
        items.pop(key, None)

    if geninfo and 'parameters' not in items: # restore so callers re-stamping items preserve original generation params
        items['parameters'] = geninfo

    # debug(f'Metadata geninfoi: "{geninfo}"')
    # debug(f'Metadata items: "{items}"')
    return geninfo, items


def image_data(data):
    from modules.logger import log
    import gradio as gr
    if data is None:
        return gr.update(), None
    err1 = None
    err2 = None
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
        info, _ = read_info_from_image(image)
        log.debug(f'Decoded object: image={image} metadata={info}')
        return info, None
    except Exception as e:
        err1 = e
    try:
        if len(data) > 1024 * 10:
            log.warning(f'Error decoding object: data too long: {len(data)}')
            return gr.update(), None
        info = data.decode('utf8')
        log.debug(f'Decoded object: data={len(data)} metadata={info}')
        return info, None
    except Exception as e:
        err2 = e
    log.error(f'Error decoding object: {err1 or err2}')
    return gr.update(), None
