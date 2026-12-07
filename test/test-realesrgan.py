"""Real-ESRGAN RRDB checkpoint compatibility tests; no model weights or GPU required.

Run from the repository root: python test/test-realesrgan.py
"""

from pathlib import Path
import re
import sys
from unittest.mock import patch
import unittest

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.postprocess.esrgan_model_arch import RRDBNet
from modules.postprocess.realesrgan_model_arch import convert_rrdb_state_dict
from modules.control.proc.midas import api as midas_api


def _as_basicsr_state_dict(state_dict, num_blocks, num_upsamples):
    converted = {}
    for key, value in state_dict.items():
        if match := re.fullmatch(r'model\.0\.(weight|bias)', key):
            converted[f'conv_first.{match.group(1)}'] = value
        elif match := re.fullmatch(r'model\.1\.sub\.(\d+)\.RDB([1-3])\.conv([1-5])\.0\.(weight|bias)', key):
            block, rdb, conv, parameter = match.groups()
            converted[f'body.{block}.rdb{rdb}.conv{conv}.{parameter}'] = value
        elif match := re.fullmatch(r'model\.1\.sub\.(\d+)\.(weight|bias)', key):
            converted[f'conv_body.{match.group(2)}'] = value
        elif match := re.fullmatch(r'model\.(\d+)\.(weight|bias)', key):
            layer, parameter = int(match.group(1)), match.group(2)
            if layer in (3 * i for i in range(1, num_upsamples + 1)):
                converted[f'conv_up{layer // 3}.{parameter}'] = value
            elif layer == num_upsamples * 3 + 2:
                converted[f'conv_hr.{parameter}'] = value
            elif layer == num_upsamples * 3 + 4:
                converted[f'conv_last.{parameter}'] = value
            else:
                raise AssertionError(f'Unexpected RRDB parameter: {key}')
        else:
            raise AssertionError(f'Unexpected RRDB parameter: {key}')
    return converted


class TestRealESRGANCheckpointCompatibility(unittest.TestCase):
    def test_basicsr_rrdb_checkpoints_load_for_supported_variants(self):
        for scale, in_nc, num_blocks in ((2, 12, 23), (4, 3, 23), (4, 3, 6)):
            with self.subTest(scale=scale, num_blocks=num_blocks):
                model = RRDBNet(in_nc=in_nc, out_nc=3, nf=8, nb=num_blocks, gc=32, upscale=4)
                checkpoint = _as_basicsr_state_dict(model.state_dict(), num_blocks, 2)

                converted = convert_rrdb_state_dict(checkpoint)
                self.assertEqual(model.state_dict().keys(), converted.keys())
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(converted[key], value)
                model.load_state_dict(converted, strict=True)

                with torch.inference_mode():
                    result = model(torch.rand(1, 3, 8, 8))
                self.assertEqual(tuple(result.shape), (1, 3, 8 * scale, 8 * scale))


class TestMiDaSCheckpointDownload(unittest.TestCase):
    def test_hybrid_download_uses_app_helper_and_returned_path(self):
        missing_path = str(Path(__file__).with_name('missing-midas-checkpoint.pt'))
        downloaded_path = '/tmp/dpt_hybrid-midas-501f0c75.pt'
        with patch('modules.modelloader.load_file_from_url', return_value=downloaded_path) as download:
            with patch.object(midas_api, 'DPTDepthModel', return_value=torch.nn.Identity()) as model_loader:
                model, _transform = midas_api.load_model('dpt_hybrid', missing_path)

        download.assert_called_once_with(midas_api.remote_model_path, model_dir=midas_api.annotator_ckpts_path)
        model_loader.assert_called_once_with(path=downloaded_path, backbone='vitb_rn50_384', non_negative=True)
        self.assertIsInstance(model, torch.nn.Identity)

    def test_hybrid_download_failure_is_reported(self):
        missing_path = str(Path(__file__).with_name('missing-midas-checkpoint.pt'))
        with patch('modules.modelloader.load_file_from_url', return_value=None):
            with self.assertRaises(FileNotFoundError):
                midas_api.load_model('dpt_hybrid', missing_path)


class TestDCCInterpolation(unittest.TestCase):
    def _upscale(self, image, scale, expected_size):
        from modules.upscaler_algo import UpscalerDCC

        scaler = UpscalerDCC()
        try:
            result = scaler.upscale(image, scale, scaler.scalers[0].name)
        except (ValueError, IndexError) as exc:
            self.fail(f'DCC failed for {image.mode} {image.size} at {scale}x ({exc})')
        self.assertEqual(result.size, expected_size)
        self.assertEqual(result.mode, image.mode)
        return result

    def test_rgb_double_size_preserves_samples(self):
        pixels = np.random.default_rng(1).integers(32, 192, size=(24, 32, 3), dtype=np.uint8)
        result = self._upscale(Image.fromarray(pixels), 2.0, (64, 48))
        np.testing.assert_array_equal(np.asarray(result)[::2, ::2], pixels)

    def test_rgb_fractional_scale_returns_exact_size(self):
        from functools import partial
        from modules.image import sharpfin

        image = Image.new('RGB', (13, 11), (48, 96, 144))
        # The native 2x result is within the shared upscaler's eight-pixel resize threshold.
        self._upscale(image, 1.5, (19, 16))
        self._upscale(Image.new('RGB', (1, 8)), 0.5, (1, 4))

        resize = partial(sharpfin.resize, kernel='Sharpfin Lanczos3', device=torch.device('cpu'), dtype=torch.float32)
        with patch.object(sharpfin, 'allow_sharpfin', return_value=True), patch.object(sharpfin, 'resize', resize):
            self._upscale(Image.new('RGB', (2, 4)), 1.5, (3, 6))

    def test_constant_grayscale_preserves_intensity(self):
        result = self._upscale(Image.new('L', (8, 8), 97), 2.0, (16, 16))
        self.assertEqual(result.getextrema(), (97, 97))


if __name__ == '__main__':
    unittest.main()
