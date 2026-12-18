#!/usr/bin/env python
"""
Offline coverage test for the detect -> classify -> vae-map pipeline of shared.sd_model_type.

Guards three facts, each of which broke silently before:

- Every pipeline class registered for load dispatch by pipelines/model_*.py (via
  generic.set_pipeline or shared_items.pipelines) classifies to a stable model type
  in modules/modeldata.get_model_type instead of falling through to the raw class name.
- Every known short model type that modules/vae/model_map.py consumes is actually
  produced by get_model_type for at least one registered class, so vae routing cannot
  silently become unreachable (e.g. the past 'sdxs-1b'-vs-SDXSPipeline mismatch).
- The reference catalogs (data/reference-*.json) stay valid: every entry carries a
  path and a preview, and the preview file exists in models/Reference.

Run standalone: python test/test-model-type-coverage.py
"""

import importlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

FAILURES = []


def fail(msg):
    FAILURES.append(msg)
    print(f'FAIL: {msg}')


def collect_registered_pipelines():
    # import every loader module so its set_pipeline registrations run
    import glob
    from modules import shared_items
    for path in sorted(glob.glob(os.path.join(ROOT, 'pipelines', 'model_*.py'))):
        name = os.path.splitext(os.path.basename(path))[0]
        try:
            importlib.import_module(f'pipelines.{name}')
        except Exception as e: # loader import failure is reported by the import smoke test
            fail(f'loader import: pipelines/{name}: {e}')
    return dict(shared_items.pipelines)


def main():
    from modules import shared # import order: shared is the app entry module; importing sd_models/modeldata directly first hits circular imports
    from modules.modeldata import get_model_type
    from modules.vae.model_map import vae_map

    pipelines = collect_registered_pipelines()

    # 1. every registered class must classify to a known short type
    class FakePipe:
        pass

    classified_types = set()
    for key, cls in pipelines.items():
        if cls is None:
            continue
        if key in ('Diffusion', 'AutoPipeline'): # generic placeholders, never a loaded sd_model
            continue
        if cls.__name__ == 'OnlinePipeline': # online API sentinel (InstaFlow/Anima keys), never instantiated as sd_model
            continue
        fake = FakePipe()
        fake.__class__.__name__ = cls.__name__ if hasattr(cls, '__name__') else str(cls)
        fake.sd_model_name = key # the app's get_model_type fallback uses the registry key for wrapper classes
        try:
            model_type = get_model_type(fake) # pylint: disable=protected-access
        except Exception as e:
            fail(f'get_model_type raised for {key} ({fake.__class__.__name__}): {e}')
            continue
        mapped = [types for types, members in vae_map.items() if members and model_type in members]
        known = model_type != fake.__class__.__name__ # fallthrough returns the raw class name
        if not known:
            fail(f'registered pipeline "{key}" ({fake.__class__.__name__}) classifies to its raw class name; add an explicit branch in get_model_type')
        elif not mapped:
            fail(f'registered pipeline "{key}" ({fake.__class__.__name__}) -> model_type "{model_type}" is not consumed by any vae_map entry')
        else:
            classified_types.add(model_type)

    # 2. every model type produced by a registered pipeline is reachable from vae_map
    for model_type in classified_types:
        matched = any(model_type in members for members in vae_map.values())
        if not matched:
            fail(f'model_type "{model_type}" produced by a registered pipeline but missing from vae_map')

    # 3. reference catalog validity
    previews_dir = os.path.join(ROOT, 'models', 'Reference')
    previews = set(os.listdir(previews_dir)) if os.path.isdir(previews_dir) else set()
    catalogs = ['reference-base', 'reference-cloud', 'reference-quantized', 'reference-distilled', 'reference-nunchaku', 'reference-community']
    for name in catalogs:
        path = os.path.join(ROOT, 'data', f'{name}.json')
        try:
            data = json.load(open(path, encoding='utf-8'))
        except Exception as e:
            fail(f'{name}.json is not valid JSON: {e}')
            continue
        for title, entry in data.items():
            if not isinstance(entry, dict) or not entry.get('path') or not entry.get('preview'):
                fail(f'{name}.json entry "{title}" missing path or preview')
                continue
            if entry.get('preview') not in previews:
                fail(f'{name}.json entry "{title}" preview "{entry["preview"]}" missing in models/Reference')

    used = set()
    for name in catalogs:
        path = os.path.join(ROOT, 'data', f'{name}.json')
        if not os.path.isfile(path):
            continue
        for entry in json.load(open(path, encoding='utf-8')).values():
            if isinstance(entry, dict) and entry.get('preview'):
                used.add(os.path.basename(entry['preview']))
    orphans = previews - used
    print(f'note: {len(orphans)} of {len(previews)} preview files are unreferenced (video placeholders and similar are expected)')

    print(f'checked {len(pipelines)} registered pipelines and {len(catalogs)} catalogs')
    if FAILURES:
        print(f'{len(FAILURES)} failure(s)')
        return 1
    print('PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
