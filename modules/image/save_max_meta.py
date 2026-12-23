import struct
import zlib


def build_exif_bytes(exifinfo='', metadata=True) -> bytes | None:
    if not metadata:
        return None
    import piexif
    import piexif.helper
    text = str(exifinfo or '')
    user_comment = piexif.helper.UserComment.dump(text, encoding="unicode")
    exif_dict = {
        '0th': { piexif.ImageIFD.Software: b'SD.Next' },
        'Exif': { piexif.ExifIFD.UserComment: user_comment },
    }
    raw = piexif.dump(exif_dict)
    piexif.load(raw)
    return raw


def png_make_text_chunk(keyword: str, text: str) -> bytes:
    key_bytes = keyword.encode('latin-1', errors='replace')[:79]
    text = text.replace('\x00', '') # PNG forbids NULs in both text formats
    try:
        val_bytes = text.encode('latin-1')
    except UnicodeEncodeError:
        chunk_type = b'iTXt'
        # Uncompressed text with an empty language tag and translated keyword.
        chunk_data = key_bytes + b'\x00\x00\x00\x00\x00' + text.encode('utf-8', errors='replace')
    else:
        chunk_type = b'tEXt'
        chunk_data = key_bytes + b'\x00' + val_bytes
    crc = zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
    return struct.pack('>I', len(chunk_data)) + chunk_type + chunk_data + struct.pack('>I', crc)


def png_inject_metadata(png_bytes: bytes, pnginfo=None, exifinfo='', metadata=True) -> bytes:
    if not metadata or len(png_bytes) < 12:
        return png_bytes
    entries: list[tuple[str, str]] = []
    for key, value in (pnginfo or {}).items():
        if key not in {'icc_profile', 'exif'}:
            entries.append((str(key), str(value)))
    if exifinfo and 'parameters' not in (pnginfo or {}):
        entries.append(('parameters', str(exifinfo)))
    if not entries:
        return png_bytes
    iend_pos = png_bytes.rfind(b'IEND')
    if iend_pos < 4:
        return png_bytes
    insert_at = iend_pos - 4
    chunks = b''.join(png_make_text_chunk(k, v) for k, v in entries)
    return png_bytes[:insert_at] + chunks + png_bytes[insert_at:]


def make_isobmff_box(box_type: bytes, payload: bytes) -> bytes:
    return struct.pack('>I4s', 8 + len(payload), box_type) + payload


def read_isobmff_boxes(data: bytes, start: int = 0, end: int | None = None) -> list[tuple[bytes, bytes, int]]:
    end = len(data) if end is None else end
    boxes = []
    pos = start
    while pos < end:
        if pos + 8 > end:
            raise ValueError('invalid ISOBMFF box header')
        size = struct.unpack_from('>I', data, pos)[0]
        box_type = data[pos + 4:pos + 8]
        header_size = 8
        if size == 1:
            if pos + 16 > end:
                raise ValueError('invalid extended ISOBMFF box header')
            size = struct.unpack_from('>Q', data, pos + 8)[0]
            header_size = 16
        elif size == 0:
            size = end - pos
        if size < header_size or pos + size > end:
            raise ValueError(f'invalid ISOBMFF box size: type={box_type!r} size={size}')
        boxes.append((box_type, data[pos:pos + size], header_size))
        pos += size
    return boxes


def avif_iloc_add_exif(iloc: bytes, item_id: int, offset: int, length: int, offset_delta: int) -> bytes:
    if len(iloc) < 8 or iloc[0] != 0:
        raise ValueError('unsupported AVIF item location box')
    offset_size, length_size = iloc[4] >> 4, iloc[4] & 0x0F
    if offset_size not in (4, 8) or length_size not in (4, 8):
        raise ValueError(f'unsupported AVIF item location field sizes: offset={offset_size} length={length_size}')
    count = struct.unpack_from('>H', iloc, 6)[0]
    pos = 8
    entries = []
    for _ in range(count):
        if pos + 6 > len(iloc):
            raise ValueError('invalid AVIF item location entry')
        current_id, data_reference, extent_count = struct.unpack_from('>HHH', iloc, pos)
        pos += 6
        extents = []
        for _ in range(extent_count):
            if pos + offset_size + length_size > len(iloc):
                raise ValueError('invalid AVIF item location extent')
            extent_offset = int.from_bytes(iloc[pos:pos + offset_size], 'big')
            pos += offset_size
            extent_length = int.from_bytes(iloc[pos:pos + length_size], 'big')
            pos += length_size
            extents.append((extent_offset + offset_delta, extent_length))
        entries.append((current_id, data_reference, extents))
    if pos != len(iloc) or count >= 0xFFFF:
        raise ValueError('unsupported AVIF item location layout')
    entries.append((item_id, 0, [(offset, length)]))
    payload = bytearray(iloc[:6] + struct.pack('>H', len(entries)))
    for current_id, data_reference, extents in entries:
        payload += struct.pack('>HHH', current_id, data_reference, len(extents))
        for extent_offset, extent_length in extents:
            if extent_offset >= 1 << (offset_size * 8) or extent_length >= 1 << (length_size * 8):
                raise OverflowError('AVIF item location value exceeds field size')
            payload += extent_offset.to_bytes(offset_size, 'big')
            payload += extent_length.to_bytes(length_size, 'big')
    return make_isobmff_box(b'iloc', bytes(payload))


def avif_iinf_add_exif(iinf: bytes, item_id: int) -> bytes:
    if len(iinf) < 6:
        raise ValueError('invalid AVIF item information box')
    version = iinf[0]
    count_size = 2 if version == 0 else 4 if version == 1 else 0
    if not count_size or len(iinf) < 4 + count_size:
        raise ValueError('unsupported AVIF item information box')
    count = int.from_bytes(iinf[4:4 + count_size], 'big')
    if count >= (1 << (count_size * 8)) - 1:
        raise ValueError('too many AVIF items')
    entry = make_isobmff_box(b'infe', b'\x02\x00\x00\x00' + struct.pack('>HH4s', item_id, 0, b'Exif') + b'\x00')
    payload = iinf[:4] + (count + 1).to_bytes(count_size, 'big') + iinf[4 + count_size:] + entry
    return make_isobmff_box(b'iinf', payload)


def avif_iref_add_exif(iref: bytes | None, item_id: int, image_id: int) -> bytes:
    version = iref[0] if iref else 0
    id_size = 2 if version == 0 else 4 if version == 1 else 0
    if id_size == 0:
        raise ValueError('unsupported AVIF item reference box')
    if id_size == 2 and max(item_id, image_id) > 0xFFFF:
        raise OverflowError('AVIF item ID exceeds reference field size')
    reference = make_isobmff_box(b'cdsc', item_id.to_bytes(id_size, 'big') + struct.pack('>H', 1) + image_id.to_bytes(id_size, 'big'))
    payload = (iref[4:] if iref else b'') + reference
    return make_isobmff_box(b'iref', (iref[:4] if iref else b'\x00\x00\x00\x00') + payload)


def avif_meta_with_exif(meta: bytes, item_id: int, image_id: int, offset: int, length: int, offset_delta: int) -> bytes:
    payload = meta[8:]
    if len(payload) < 4:
        raise ValueError('invalid AVIF metadata box')
    fullbox = payload[:4]
    children = read_isobmff_boxes(payload, 4)
    iloc = next((box for kind, box, _ in children if kind == b'iloc'), None)
    iinf = next((box for kind, box, _ in children if kind == b'iinf'), None)
    if iloc is None or iinf is None:
        raise ValueError('AVIF metadata is missing iloc or iinf')
    updated = []
    found_iref = False
    for kind, box, _ in children:
        box_payload = box[8:]
        if kind == b'iloc':
            box = avif_iloc_add_exif(box_payload, item_id, offset, length, offset_delta)
        elif kind == b'iinf':
            box = avif_iinf_add_exif(box_payload, item_id)
        elif kind == b'iref':
            box = avif_iref_add_exif(box_payload, item_id, image_id)
            found_iref = True
        updated.append(box)
    if not found_iref:
        updated.append(avif_iref_add_exif(None, item_id, image_id))
    return make_isobmff_box(b'meta', fullbox + b''.join(updated))


def jxl_build_container(encoded: bytes, exif_bytes: bytes | None) -> bytes:
    if encoded.startswith(b'\x00\x00\x00\x0cJXL \x0d\x0a\x87\x0a'):
        out = encoded
    else:
        sig_box = make_isobmff_box(b'JXL ', b'\x0d\x0a\x87\x0a')
        ftyp_box = make_isobmff_box(b'ftyp', b'jxl \x00\x00\x00\x00jxl ')
        jxlc_box = make_isobmff_box(b'jxlc', encoded)
        out = sig_box + ftyp_box + jxlc_box
    if exif_bytes:
        tiff_payload = exif_bytes[6:] if exif_bytes.startswith(b'Exif\x00\x00') else exif_bytes
        out += make_isobmff_box(b'Exif', b'\x00\x00\x00\x00' + tiff_payload)
    return out


def avif_build_container(encoded: bytes, exif_bytes: bytes | None) -> bytes:
    if not exif_bytes:
        return encoded
    boxes = read_isobmff_boxes(encoded)
    meta_index = next((i for i, (kind, _, _) in enumerate(boxes) if kind == b'meta'), None)
    mdat_index = next((i for i, (kind, _, _) in enumerate(boxes) if kind == b'mdat'), None)
    if meta_index is None or mdat_index is None or mdat_index < meta_index:
        raise ValueError('AVIF encoder output is missing expected meta or mdat boxes')
    meta = boxes[meta_index][1]
    mdat = boxes[mdat_index][1]
    mdat_header_size = boxes[mdat_index][2]
    if boxes[meta_index][2] != 8 or mdat_header_size != 8 or len(mdat) + len(exif_bytes) > 0xFFFFFFFF:
        raise ValueError('unsupported AVIF box layout')

    meta_payload = meta[8:]
    children = read_isobmff_boxes(meta_payload, 4)
    iloc = next((box[8:] for kind, box, _ in children if kind == b'iloc'), None)
    pitm = next((box[8:] for kind, box, _ in children if kind == b'pitm'), None)
    if iloc is None or pitm is None or len(pitm) < 6 or pitm[0] != 0:
        raise ValueError('unsupported AVIF primary item layout')
    image_id = struct.unpack_from('>H', pitm, 4)[0]
    if iloc[0] != 0 or len(iloc) < 8:
        raise ValueError('unsupported AVIF item location layout')
    offset_size, length_size = iloc[4] >> 4, iloc[4] & 0x0F
    count = struct.unpack_from('>H', iloc, 6)[0]
    pos = 8
    item_ids = {image_id}
    for _ in range(count):
        if pos + 6 > len(iloc):
            raise ValueError('invalid AVIF item location entry')
        current_id, _, extents = struct.unpack_from('>HHH', iloc, pos)
        item_ids.add(current_id)
        pos += 6 + extents * (offset_size + length_size)
    item_id = max(item_ids) + 1
    if item_id > 0xFFFF:
        raise OverflowError('AVIF item ID exceeds supported range')

    exif_item = (6 if exif_bytes.startswith(b'Exif\x00\x00') else 0).to_bytes(4, 'big') + exif_bytes
    mdat_pos = sum(len(box[1]) for box in boxes[:mdat_index])
    provisional_meta = avif_meta_with_exif(meta, item_id, image_id, 0, len(exif_item), 0)
    offset_delta = len(provisional_meta) - len(meta)
    exif_offset = mdat_pos + offset_delta + mdat_header_size + len(mdat) - mdat_header_size
    updated_meta = avif_meta_with_exif(meta, item_id, image_id, exif_offset, len(exif_item), offset_delta)
    updated_mdat = make_isobmff_box(b'mdat', mdat[mdat_header_size:] + exif_item)
    return b''.join(updated_meta if i == meta_index else updated_mdat if i == mdat_index else box for i, (_, box, _) in enumerate(boxes))
