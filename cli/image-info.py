#!/usr/bin/env python
import argparse
import enum
import json
import os
import sys
import imagecodecs
from rich import print as rp


def json_safe(value):
    if isinstance(value, enum.Enum):
        return value.name
    if isinstance(value, bytes):
        return {'length': len(value), 'hex': value.hex()}
    if isinstance(value, type):
        return value.__name__
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if hasattr(value, 'tolist'):
        return json_safe(value.tolist())
    if hasattr(value, 'item'):
        return json_safe(value.item())
    if hasattr(value, 'name'):
        return value.name
    return value


def read_info(filename: str) -> dict:
    image, info = imagecodecs.imread(filename, info=True)
    # convert shape to tuple for JSON serialization
    info['width'] = image.shape[1]
    info['height'] = image.shape[0]
    info['channels'] = image.shape[2] if image.ndim == 3 else 1
    if '_codec' in info:
        info['codec'] = info.pop('_codec')
    if 'iccprofile' in info:
        info['iccprofile'] = bool(info['iccprofile'])
    info = {k: v for k, v in info.items() if v not in (None, '', 'UNSPECIFIED')}
    info.pop('shape')
    # map dtype to numpy dtype name
    return {
        'file': filename,
        'size': os.path.getsize(filename),
        **info,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description='Read image properties and codec metadata without Pillow')
    parser.add_argument('paths', nargs='+', help='image files or directories')
    args = parser.parse_args()
    failed = False

    for path in args.paths:
        if os.path.isdir(path):
            filenames = (os.path.join(root, name) for root, _dirs, files in os.walk(path) for name in files)
        else:
            filenames = (path,)
        for filename in filenames:
            if not os.path.isfile(filename):
                print(f'image-info: file not found: {filename}', file=sys.stderr)
                failed = True
                continue
            if os.path.splitext(filename)[1].lower() in {'.heic', '.heif'} and not imagecodecs.HEIF.available:
                print(f'image-info: unsupported HEIF file (HEIF codec is unavailable): {filename}', file=sys.stderr)
                failed = True
                continue
            try:
                details = read_info(filename)
                rp(json.dumps(json_safe(details), indent=2))
            except Exception as exc:
                rp(f'image-info: failed to read {filename}: {exc}', file=sys.stderr)
                failed = True
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
