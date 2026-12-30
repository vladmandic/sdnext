#!/usr/bin/env python
"""
Offline unit tests for the "masked only" inpaint crop (modules/processing_class.py).

Checks that the mask and the image handed to the pipeline are cut and scaled the same way,
also when the crop region is limited by the image border and cannot take the processing aspect ratio.

No running server required. Tests core logic with synthetic inputs.

Usage:
    python test/test-inpaint-masked-crop.py
"""

import os
import sys
import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, script_dir)
os.chdir(script_dir)

PRELOADED = (cv2, np, torch, ImageDraw)  # imported before sys.modules is patched, so native modules are not loaded twice
RELOADED = ('modules.processing_class', 'modules.masking', 'modules.images', 'modules.image.resize', 'modules.image.sharpfin', 'modules.image.convert', 'modules.image.util')
STUBBED = ('gradio', 'transformers', 'modules.logger', 'modules.errors', 'modules.paths', 'modules.memstats', 'modules.scripts_manager', 'modules.processing_helpers', 'modules.upscaler', 'modules.image.grid')


def bbox(found):
    ys, xs = np.nonzero(found)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


class TestInpaintMaskedCrop(unittest.TestCase):
    def setUp(self):
        opts = SimpleNamespace(
            image_background='#000000',
            img2img_background_color='#ffffff',
            img2img_color_correction=False,
            mask_apply_overlay=True,
            save_init_img=False,
            upscaler_for_img2img='None',
            resize_quality='PIL Lanczos',
        )
        shared = MagicMock()
        shared.opts = opts
        shared.resize_modes = ['None', 'Fixed', 'Crop', 'Fill', 'Outpaint', 'Context aware']
        sd_models = MagicMock()
        sd_models.set_diffuser_pipe = lambda model, _task: model
        sd_models.takes_condition_set = lambda: False
        stubs = {name: MagicMock() for name in STUBBED}
        stubs['modules.shared'] = shared
        stubs['modules.sd_models'] = sd_models
        stubs['modules.sd_vae'] = SimpleNamespace(get_vae_scale_factor=lambda **_kwargs: 8)
        stubs['modules.devices'] = SimpleNamespace(device=torch.device('cpu'))
        self.enterContext(patch.dict(sys.modules, stubs))
        for name in RELOADED:
            sys.modules.pop(name, None)
        images = SimpleNamespace(resize_image=importlib.import_module('modules.image.resize').resize_image, save_image=MagicMock())
        self.enterContext(patch.dict(sys.modules, {'modules.images': images}))
        self.processing_class = importlib.import_module('modules.processing_class')

    def run_init(self, size, rect, target):
        image = Image.new('RGB', size, (90, 90, 90))
        mask = Image.new('L', size, 0)
        box = (rect[0], rect[1], rect[2] - 1, rect[3] - 1)
        ImageDraw.Draw(image).rectangle(box, fill=(0, 200, 0)) # masked area is marked in the image
        ImageDraw.Draw(mask).rectangle(box, fill=255)
        p = self.processing_class.StableDiffusionProcessingImg2Img(
            init_images=[image], mask=mask, width=target[0], height=target[1],
            inpaint_full_res=True, inpaint_full_res_padding=0, mask_blur=0, inpainting_mask_invert=0,
            resize_mode=0, resize_name='None',
        )
        p.init()
        pixels = np.array(p.init_images[0]).astype(np.int16)
        marked = (pixels[:, :, 1] - pixels[:, :, 0]) > 60
        masked = np.array(p.image_mask.convert('L')) > 127
        return p, marked, masked

    def assert_aligned(self, marked, masked):
        for a, b in zip(bbox(marked), bbox(masked), strict=True):
            self.assertLessEqual(abs(a - b), 1, f'image={bbox(marked)} mask={bbox(masked)}')

    def test_region_limited_by_image_height(self):
        p, marked, masked = self.run_init((768, 512), (50, 20, 700, 120), (512, 512))
        self.assertEqual(p.paste_to, (50, 0, 650, 512))
        self.assertEqual(p.image_mask.size, p.init_images[0].size)
        self.assert_aligned(marked, masked)

    def test_region_limited_by_image_width(self):
        p, marked, masked = self.run_init((512, 768), (200, 60, 300, 700), (512, 512))
        self.assertEqual(p.paste_to, (0, 60, 512, 640))
        self.assert_aligned(marked, masked)

    def test_padding_of_fitted_mask_is_not_masked(self):
        _p, marked, masked = self.run_init((1024, 576), (100, 50, 900, 500), (1024, 1024))
        self.assert_aligned(marked, masked)
        self.assertFalse(masked[:200].any())
        self.assertFalse(masked[-200:].any())

    def test_region_with_processing_aspect_ratio(self):
        p, marked, masked = self.run_init((768, 512), (300, 200, 400, 300), (512, 512))
        self.assertEqual(p.paste_to, (300, 200, 100, 100))
        self.assertTrue(marked.all())
        self.assertTrue(masked.all())


if __name__ == '__main__':
    unittest.main()
