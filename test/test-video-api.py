#!/usr/bin/env python
"""
API tests for video generation.

Tests:
- GET /sdapi/v1/video/models — engine/model enumeration and mode derivation
- POST /sdapi/v1/video — request validation errors (partial pair, unknown model/sampler, checkpoint override, unknown script)
- POST /sdapi/v1/video — reference rules (wrong workflow, missing, over limit, aspect)
- POST /sdapi/v1/video — still mode (frames=1) against the currently loaded model
- POST /sdapi/v1/video — video generation against the currently loaded model
- POST /sdapi/v1/video — wire switches and GET /sdapi/v1/video/file serving

The live suite requires a running SD.Next instance. Generation categories require a video-capable
model loaded (for example MiniMax-H3 via the base checkpoint dropdown) and are
skipped otherwise; enumeration and validation run against any instance. A loaded
model that conditions on references is detected by the still probe, and every
later request against it carries one.

The encode-failure regression uses an in-process API and a simulated writer.
It requires the SD.Next environment, but no running instance or model.

Usage:
    python test/test-video-api.py [--url URL] [--steps STEPS] [--frames FRAMES]
    python test/test-video-api.py --encode-failure
"""

import os
import sys
import base64
import struct
import time
import zlib
import argparse
import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

VALID_MODES = {'workflow', 't2v', 'i2v', 'flf2v', 'vace', 'animate'}


def png_b64(width: int, height: int) -> str:
    """Minimal grey RGB PNG, so reference tests need no image library."""
    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack('>I', len(payload)) + tag + payload + struct.pack('>I', zlib.crc32(tag + payload) & 0xffffffff)
    scanlines = b''.join(b'\x00' + b'\x7f\x7f\x7f' * width for _ in range(height))
    header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    data = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'IDAT', zlib.compress(scanlines)) + chunk(b'IEND', b'')
    return base64.b64encode(data).decode()


class VideoAPITest:
    """Test harness for the video generation API."""

    def __init__(self, base_url, steps=8, frames=17, timeout=3600):
        self.base_url = base_url.rstrip('/')
        self.steps = steps
        self.frames = frames
        self.timeout = timeout
        self.video_capable = None # set by the still-mode probe
        self.ref2va = False # set by the same probe when the loaded model conditions on references
        self.results = {
            'enumerate': {'passed': 0, 'failed': 0, 'skipped': 0, 'tests': []},
            'validation': {'passed': 0, 'failed': 0, 'skipped': 0, 'tests': []},
            'still': {'passed': 0, 'failed': 0, 'skipped': 0, 'tests': []},
            'generation': {'passed': 0, 'failed': 0, 'skipped': 0, 'tests': []},
            'wire': {'passed': 0, 'failed': 0, 'skipped': 0, 'tests': []},
        }
        self._category = 'enumerate'

    def _get(self, endpoint, params=None):
        try:
            r = requests.get(f'{self.base_url}{endpoint}', params=params, timeout=self.timeout, verify=False)
            if r.status_code != 200:
                res = {'error': r.status_code, 'reason': r.reason}
                try:
                    res['detail'] = r.json().get('detail', None)
                except Exception:
                    pass
                return res
            return r.json()
        except requests.exceptions.ConnectionError:
            return {'error': 'connection_refused', 'reason': 'Server not running'}
        except Exception as e:
            return {'error': 'exception', 'reason': str(e)}

    def _post(self, endpoint, data):
        try:
            r = requests.post(f'{self.base_url}{endpoint}', json=data, timeout=self.timeout, verify=False)
            if r.status_code != 200:
                res = {'error': r.status_code, 'reason': r.reason}
                try:
                    res['detail'] = r.json().get('detail', None)
                except Exception:
                    pass
                return res
            return r.json()
        except requests.exceptions.ConnectionError:
            return {'error': 'connection_refused', 'reason': 'Server not running'}
        except Exception as e:
            return {'error': 'exception', 'reason': str(e)}

    def record(self, passed, name, detail=''):
        status = 'PASS' if passed else 'FAIL'
        self.results[self._category]['passed' if passed else 'failed'] += 1
        self.results[self._category]['tests'].append((status, name))
        msg = f'  {status}: {name}'
        if detail:
            msg += f' ({detail})'
        print(msg)

    def skip(self, name, reason):
        self.results[self._category]['skipped'] += 1
        self.results[self._category]['tests'].append(('SKIP', name))
        print(f'  SKIP: {name} ({reason})')

    def _video(self, extra_params=None, prompt='a red fox in the snow'):
        payload = {
            'prompt': prompt,
            'steps': self.steps,
            'frames': self.frames,
            'width': 640,
            'height': 384,
            'seed': 42,
        }
        if extra_params:
            payload.update(extra_params)
        if self.ref2va and 'references' not in payload and 'engine' not in payload:
            payload['references'] = [png_b64(64, 64)] # requests aimed at the loaded model carry a reference when that model needs one
        t0 = time.time()
        data = self._post('/sdapi/v1/video', payload)
        return data, time.time() - t0

    # =========================================================================
    # Tests: Enumeration
    # =========================================================================

    def test_enumerate(self):
        self._category = 'enumerate'
        print("\n--- Enumeration Tests ---")
        data = self._get('/sdapi/v1/video/models')
        if isinstance(data, dict) and 'error' in data:
            self.record(False, 'models_list', f'error: {data}')
            return []
        self.record(len(data) > 0, 'models_list', f'{len(data)} models')
        bad_modes = [item['name'] for item in data if item.get('mode') not in VALID_MODES]
        self.record(len(bad_modes) == 0, 'models_modes', 'all valid' if not bad_modes else f'invalid: {bad_modes}')
        minimax = [item for item in data if item['engine'] == 'MiniMax']
        if minimax:
            self.record(all(item['base'] for item in minimax), 'models_minimax_base', f'{len(minimax)} rows')
            self.record(all(item['mode'] == 'workflow' for item in minimax), 'models_minimax_workflow')
        else:
            self.skip('models_minimax', 'no MiniMax rows in registry')
        filtered = self._get('/sdapi/v1/video/models', params={'engine': 'MiniMax'})
        if isinstance(filtered, list):
            self.record(all(item['engine'] == 'MiniMax' for item in filtered), 'models_engine_filter', f'{len(filtered)} rows')
        else:
            self.record(False, 'models_engine_filter', f'error: {filtered}')
        return data

    # =========================================================================
    # Tests: Validation
    # =========================================================================

    def test_validation(self, models):
        self._category = 'validation'
        print("\n--- Validation Tests ---")
        data, _elapsed = self._video({'engine': 'MiniMax'})
        self.record(data.get('error') == 400, 'partial_pair_rejected', f'code={data.get("error")}')
        data, _elapsed = self._video({'engine': 'NoSuchEngine', 'model': 'NoSuchModel'})
        self.record(data.get('error') == 404, 'unknown_model_rejected', f'code={data.get("error")} detail={data.get("detail")}')
        # a valid registry pair fails on the sampler before any model load happens
        if models:
            pair = {'engine': models[0]['engine'], 'model': models[0]['name']}
            data, _elapsed = self._video({**pair, 'sampler_name': 'NoSuchSampler'})
            self.record(data.get('error') == 404, 'unknown_sampler_rejected', f'code={data.get("error")}')
            data, _elapsed = self._video({**pair, 'override_settings': {'sd_model_checkpoint': 'other-model'}})
            self.record(data.get('error') == 400, 'checkpoint_override_rejected', f'code={data.get("error")}')
            data, _elapsed = self._video({**pair, 'alwayson_scripts': {'no-such-script': {'args': []}}})
            self.record(data.get('error') == 422, 'unknown_script_rejected', f'code={data.get("error")}')
        else:
            self.skip('unknown_sampler_rejected', 'no registry models to pair with')
        self.check_references(models)

    def check_references(self, models):
        # every reference rule is checked before the model load, so these stay fast on a cold registry row
        keyframe = next((m for m in models if m.get('workflow') not in (None, 'ref2va')), None)
        reference = next((m for m in models if m.get('workflow') == 'ref2va'), None)
        if keyframe:
            pair = {'engine': keyframe['engine'], 'model': keyframe['name']}
            data, elapsed = self._video({**pair, 'references': [png_b64(64, 64)]})
            self.record(data.get('error') == 400, 'references_wrong_workflow_rejected', f'code={data.get("error")} time={elapsed:.2f}s')
        else:
            self.skip('references_wrong_workflow_rejected', 'no keyframe workflow model in registry')
        if not reference:
            for name in ('references_required', 'references_over_limit', 'references_aspect_rejected'):
                self.skip(name, 'no ref2va model in registry')
            return
        pair = {'engine': reference['engine'], 'model': reference['name']}
        data, elapsed = self._video(pair)
        self.record(data.get('error') == 400, 'references_required', f'code={data.get("error")} time={elapsed:.2f}s')
        data, elapsed = self._video({**pair, 'references': [png_b64(64, 64)] * 10})
        self.record(data.get('error') == 400, 'references_over_limit', f'code={data.get("error")} time={elapsed:.2f}s')
        data, elapsed = self._video({**pair, 'references': [png_b64(8, 64)]})
        self.record(data.get('error') == 400, 'references_aspect_rejected', f'code={data.get("error")} time={elapsed:.2f}s')

    # =========================================================================
    # Tests: Still mode (doubles as the video-capability probe)
    # =========================================================================

    def test_still(self):
        self._category = 'still'
        print("\n--- Still Mode Tests ---")
        data, elapsed = self._video({'frames': 1})
        # matches the workflow named in the resolver's nothing-to-condition-on rejection; rewording it there skips every later category
        if data.get('error') == 400 and 'ref2va' in str(data.get('detail', '')):
            self.ref2va = True # the loaded model conditions on references; every later request carries one
            data, elapsed = self._video({'frames': 1})
        if data.get('error') == 400:
            self.video_capable = False
            self.skip('still_generation', f'no video-capable model loaded: {data.get("detail")}')
            return
        if 'error' in data:
            self.video_capable = False
            self.record(False, 'still_generation', f'error: {data}')
            return
        self.video_capable = True
        self.record(data.get('still') is True, 'still_flag', f'time={elapsed:.1f}s')
        self.record(data.get('video') is None, 'still_no_video')
        self.record(len(data.get('frames') or []) == 1, 'still_single_frame', f'frames={len(data.get("frames") or [])}')

    # =========================================================================
    # Tests: Generation with the loaded model
    # =========================================================================

    def test_generation(self):
        self._category = 'generation'
        print("\n--- Generation Tests ---")
        if not self.video_capable:
            self.skip('video_generation', 'no video-capable model loaded')
            return None
        data, elapsed = self._video()
        if 'error' in data:
            self.record(False, 'video_generation', f'error: {data}')
            return None
        self.record(data.get('frames_count', 0) > 0, 'video_frames_count', f'frames={data.get("frames_count")} time={elapsed:.1f}s')
        video_b64 = data.get('video')
        decoded = len(base64.b64decode(video_b64)) if video_b64 else 0
        self.record(decoded > 1000, 'video_payload', f'bytes={decoded}')
        self.record(data.get('fps', 0) > 0 and data.get('duration', 0) > 0, 'video_timing', f'fps={data.get("fps")} duration={data.get("duration")}')
        self.record(isinstance(data.get('has_audio'), bool), 'video_audio_flag', f'has_audio={data.get("has_audio")}')
        self.record(bool(data.get('info')), 'video_info')
        return data

    # =========================================================================
    # Tests: Wire switches and file serving
    # =========================================================================

    def test_wire(self):
        self._category = 'wire'
        print("\n--- Wire Tests ---")
        if not self.video_capable:
            self.skip('wire_all', 'no video-capable model loaded')
            return
        data, _elapsed = self._video({'send_video': False, 'send_thumbnail': False})
        if 'error' in data:
            self.record(False, 'wire_send_video_off', f'error: {data}')
            return
        self.record(data.get('video') is None, 'wire_send_video_off')
        path = data.get('video_path')
        self.record(bool(path), 'wire_video_path', f'path={path}')
        if path:
            r = requests.get(f'{self.base_url}/sdapi/v1/video/file', params={'file': path}, timeout=300, verify=False)
            ctype = r.headers.get('content-type', '')
            self.record(r.status_code == 200 and ctype.startswith('video/'), 'wire_file_endpoint', f'code={r.status_code} type={ctype} bytes={len(r.content)}')
        r = requests.get(f'{self.base_url}/sdapi/v1/video/file', params={'file': '/etc/passwd'}, timeout=60, verify=False)
        self.record(r.status_code == 403, 'wire_file_jail', f'code={r.status_code}')

    # =========================================================================
    # Runner
    # =========================================================================

    def run_all(self):
        print("=" * 60)
        print("Video API Test Suite")
        print(f"Server: {self.base_url}")
        print(f"Steps: {self.steps} Frames: {self.frames}")
        print("=" * 60)

        models = self.test_enumerate()
        self.test_validation(models)
        self.test_still()
        self.test_generation()
        self.test_wire()

        print("\n" + "=" * 60)
        print("Results")
        print("=" * 60)
        total_passed = 0
        total_failed = 0
        total_skipped = 0
        for cat, data in self.results.items():
            total_passed += data['passed']
            total_failed += data['failed']
            total_skipped += data['skipped']
            status = 'PASS' if data['failed'] == 0 else 'FAIL'
            print(f"  {cat}: {data['passed']} passed, {data['failed']} failed, {data['skipped']} skipped [{status}]")
        print(f"  Total: {total_passed} passed, {total_failed} failed, {total_skipped} skipped")
        print("=" * 60)
        return total_failed == 0


def test_video_encode_failure():
    """Exercise the real API and save path with generated stub frames."""
    from functools import partial
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from threading import Lock
    from types import SimpleNamespace
    from unittest.mock import Mock, patch
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    os.environ.setdefault('SD_INSTALL_QUIET', '1')
    with patch.object(sys, 'argv', sys.argv[:1]):
        from modules import cmd_args
        import installer

        cmd_args.parse_args()
        installer.add_args(cmd_args.parser)
        cmd_args.parsed, _ = cmd_args.parser.parse_known_args([])

        import torch
        from modules import devices, sd_samplers, shared
        from modules.api import video as video_api
        from modules.modeldata import model_data
        from modules.video_models import video_run, video_save, video_writer

        sd_samplers.list_samplers()

    api = video_api.APIVideo(Lock())
    app = FastAPI()
    endpoint = '/sdapi/v1/video'
    app.add_api_route(endpoint, api.post_video, methods=['POST'], response_model=video_api.ResVideo)
    selected = video_run.models_def.Model(name='test video', workflow='auto')
    frame = Image.new('RGB', (64, 64))
    common = {'width': 64, 'height': 64, 'frames': 2, 'seed': 1, 'mp4_thumb': False, 'send_video': False, 'send_thumbnail': False}

    def process_images(p):
        return SimpleNamespace(images=[frame] * p.frames, audio=torch.zeros((1, 16)), bytes=None, info='test video')

    def write_file(filename, **_kwargs):
        Path(filename).write_bytes(b'video')
        return True

    tmp = Path.cwd() / 'tmp'
    tmp.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix='video-api-', dir=tmp) as work_dir:
        output = Path(work_dir) / 'video.mp4'
        opts = {'diffusers_offload_mode': 'none', 'samples_format': 'png', 'image_metadata': False, 'save_txt': False}
        with (
            patch.dict(shared.opts.data, opts),
            patch.object(model_data, 'sd_model', SimpleNamespace()),
            patch.object(devices, 'torch_gc'),
            patch.object(api, 'prepare_scripts', return_value=(Mock(), ())),
            patch.object(video_run, 'resolve_model', return_value=(selected, False)),
            patch.object(video_run.processing, 'process_images', side_effect=process_images),
            patch.object(video_save, 'get_video_filename', return_value=str(output.with_suffix(''))),
            patch.object(video_save, 'save_params'),
            patch.object(video_save, 'atomic_save_video', side_effect=video_writer.VideoWriteError('test writer failure')) as writer,
            TestClient(app) as client,
        ):
            failed = client.post(endpoint, json=common)
            partial_result = client.post(endpoint, json={**common, 'send_frames': True, 'mp4_frames': True})
            skipped = client.post(endpoint, json={**common, 'mp4_codec': 'none'})
            disabled = client.post(endpoint, json={**common, 'mp4_video': False})
            still = client.post(endpoint, json={**common, 'frames': 1})
            assert writer.call_count == 2, 'only the two requested encodes should call the writer'
            assert not output.exists(), 'the failed writer must leave no video'
            assert len(list(output.parent.glob('video-*.jpg'))) == 2, 'the requested frame exports should be saved'

            writer.side_effect = write_file
            with patch.object(video_api.helpers, 'encode_file_to_base64', partial(video_api.helpers.encode_file_to_base64, max_bytes=1)):
                capped = client.post(endpoint, json={**common, 'send_video': True})
            assert output.read_bytes() == b'video', 'the capped video should remain on disk'

    for response in (skipped, disabled):
        data = response.json()
        assert response.status_code == 200 and data['video_path'] is None and 'error' not in data, data
    data = still.json()
    assert still.status_code == 200 and data['still'] and len(data['frames']) == 1 and data['video_path'] is None and 'error' not in data, data
    data = capped.json()
    assert capped.status_code == 200 and data['video_path'] == str(output) and data['video'] is None and 'error' not in data, data

    assert failed.status_code == 500, f'failed encode expected HTTP 500, got {failed.status_code} with {failed.json().get("frames_count")} frames'
    assert 'encode failed' in failed.json()['detail'], failed.json()
    data = partial_result.json()
    assert partial_result.status_code == 200 and data['video_path'] is None and len(data['frames']) == data['frames_count'] == 2, data
    assert data.get('error') == failed.json()['detail'], data
    assert data['fps'] == data['duration'] == 0 and not data['has_audio'], data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Video API Tests (enumeration, validation, generation, file serving)')
    parser.add_argument('--url', default=os.environ.get('SDAPI_URL', 'http://127.0.0.1:7860'), help='server URL')
    parser.add_argument('--steps', type=int, default=8, help='generation steps (lower = faster tests)')
    parser.add_argument('--frames', type=int, default=17, help='frame count for video tests')
    parser.add_argument('--encode-failure', action='store_true', help='run the in-process encode failure regression')
    args = parser.parse_args()
    if args.encode_failure:
        test_video_encode_failure()
        print('PASS: test_video_encode_failure')
        sys.exit(0)
    test = VideoAPITest(args.url, args.steps, args.frames)
    success = test.run_all()
    sys.exit(0 if success else 1)
