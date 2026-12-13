import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
import torch

from modules import devices, shared
from modules.scripts_postprocessing import PostprocessedImage
from modules.upscaler import Upscaler, UpscalerData, unload_upscalers
from modules.upscaler_algo import UpscalerHQX, UpscalerICBI
from modules.upscaler_simple import UpscalerResize
from modules.upscaler_vae import UpscalerWanUpscale
from modules.video_models import video_upscale
from scripts.postprocessing_seedvr import ScriptSeedVR
from scripts.postprocessing_upscale import ScriptPostprocessingUpscale


class LifecycleUpscaler(Upscaler):
    name = 'Lifecycle'

    def __init__(self):
        self.enabled = True
        self.calls = []
        self.fail_upscale = False

    def load_model(self, path):
        self.calls.append(('load', path))

    def unload_model(self, path):
        self.calls.append(('unload', path))

    def do_upscale(self, img, selected_model=None):
        self.calls.append(('upscale', selected_model))
        if self.fail_upscale:
            raise RuntimeError('upscale failed')
        return img


class TestUpscalerSize(unittest.TestCase):
    def test_unload_upscaler_calls_each_registered_model(self):
        class ModelScaler:
            def __init__(self):
                self.unloaded = []

            def unload_model(self, path):
                self.unloaded.append(path)

        scaler = ModelScaler()
        registered = [
            SimpleNamespace(name='Model 2x', scaler=scaler),
            SimpleNamespace(name='Model 4x', scaler=scaler),
            SimpleNamespace(name='No scaler', scaler=None),
        ]

        with patch.object(shared, 'sd_upscalers', registered):
            unload_upscalers()

        self.assertEqual(scaler.unloaded, ['Model 2x', 'Model 4x'])

    def test_find_model_can_skip_remote_downloads(self):
        scaler = LifecycleUpscaler()
        remote_path = 'https://example.test/model.pth'
        info = UpscalerData('Remote model', remote_path, scaler)
        scaler.scalers = [info]

        with patch('modules.modelloader.load_file_from_url') as download:
            found = scaler.find_model('Remote model', download=False)

        self.assertIs(found, info)
        self.assertEqual(info.local_data_path, remote_path)
        download.assert_not_called()

    def test_unload_upscalers_does_not_download_remote_models(self):
        from modules.postprocess.scunet_model import UpscalerSCUNet

        scaler = object.__new__(UpscalerSCUNet)
        remote_path = 'https://example.test/scunet.pth'
        info = UpscalerData('SCUNet remote', remote_path, scaler)
        scaler.scalers = [info]
        scaler.models = {}

        with patch.object(shared, 'sd_upscalers', [info]), patch('modules.modelloader.load_file_from_url') as download:
            unload_upscalers()

        download.assert_not_called()

    def test_wan_unload_skips_gc_when_components_are_absent(self):
        scaler = UpscalerWanUpscale()
        scaler.selected = 'WAN Asymmetric Upscale 2x'

        with patch('modules.upscaler_vae.devices.torch_gc') as torch_gc:
            scaler.unload_model('WAN Asymmetric Upscale 2x')

        self.assertIsNone(scaler.selected)
        torch_gc.assert_not_called()

    def test_wan_unload_offloads_loaded_components(self):
        class Component:
            def __init__(self):
                self.devices = []

            def to(self, *, device):
                self.devices.append(device)
                return self

        scaler = UpscalerWanUpscale()
        scaler.selected = 'WAN Asymmetric Upscale 2x'
        encode = Component()
        decode = Component()
        scaler.vae_encode = encode
        scaler.vae_decode = decode

        with patch('modules.upscaler_vae.devices.torch_gc') as torch_gc:
            scaler.unload_model('WAN Asymmetric Upscale 2x')

        self.assertEqual(encode.devices, [devices.cpu])
        self.assertEqual(decode.devices, [devices.cpu])
        self.assertIsNone(scaler.vae_encode)
        self.assertIsNone(scaler.vae_decode)
        self.assertIsNone(scaler.selected)
        torch_gc.assert_called_once_with(force=True)

    def test_selected_model_lifecycle_unloads_after_upscale(self):
        scaler = LifecycleUpscaler()
        image = Image.new('RGB', (8, 8))

        with patch.dict(shared.opts.data, {'upscaler_unload': True}):
            result = scaler.upscale(image, 1.0, 'test-model')

        self.assertIs(result, image)
        self.assertEqual(scaler.calls, [('load', 'test-model'), ('upscale', 'test-model'), ('unload', 'test-model')])

    def test_selected_model_lifecycle_unloads_after_upscale_failure(self):
        scaler = LifecycleUpscaler()
        scaler.fail_upscale = True
        image = Image.new('RGB', (8, 8))

        with patch.dict(shared.opts.data, {'upscaler_unload': True}):
            with self.assertRaisesRegex(RuntimeError, 'upscale failed'):
                scaler.upscale(image, 1.0, 'test-model')

        self.assertEqual(scaler.calls, [('load', 'test-model'), ('upscale', 'test-model'), ('unload', 'test-model')])

    def test_selected_model_stays_loaded_when_unload_is_disabled(self):
        scaler = LifecycleUpscaler()
        image = Image.new('RGB', (8, 8))

        with patch.dict(shared.opts.data, {'upscaler_unload': False}):
            scaler.upscale(image, 1.0, 'test-model')

        self.assertEqual(scaler.calls, [('load', 'test-model'), ('upscale', 'test-model')])

    def test_video_upscale_loads_and_unloads_around_frame_loop(self):
        class VideoScaler:
            def __init__(self):
                self.calls = []
                self.scale = None

            def load_model(self, path):
                self.calls.append(('load', path))

            def do_upscale(self, image, selected_model, output_type='pil', quiet=False):
                self.calls.append(('upscale', selected_model, output_type, quiet))
                return image

            def unload_model(self, path):
                self.calls.append(('unload', path))

        class Progress:
            def __enter__(self):
                return self

            def __exit__(self, _exc_type, _exc_value, _traceback):
                return False

            def add_task(self, **_kwargs):
                return 1

            def update(self, *_args, **_kwargs):
                pass

            def remove_task(self, _task):
                pass

        scaler = VideoScaler()
        model = SimpleNamespace(name='Video model', scaler=scaler)
        frames = torch.zeros((1, 3, 2, 4, 4))

        with patch.object(video_upscale, 'load_upscaler', return_value=model), \
             patch.object(video_upscale, 'pbar', Progress()), \
             patch.dict(shared.opts.data, {'upscaler_unload': True}):
            result = video_upscale.upscale_video(frames, scale=1.0, upscaler_name='Video model')

        self.assertEqual(result.shape, frames.shape)
        self.assertTrue(torch.equal(result, torch.full_like(frames, -1.0)))
        self.assertEqual(scaler.calls, [
            ('load', 'Video model'),
            ('upscale', 'Video model', 'tensor', True),
            ('upscale', 'Video model', 'tensor', True),
            ('unload', 'Video model'),
        ])

    def test_seedvr_postprocessing_unloads_selected_model(self):
        class SeedVRScaler:
            scale = 1.0

            def __init__(self):
                self.unloaded = []

            def do_upscale(self, image, selected_model, **_kwargs):
                return image

            def unload_model(self, path):
                self.unloaded.append(path)

        scaler = SeedVRScaler()
        model = SimpleNamespace(name='SeedVR model', scaler=scaler)
        params = {
            'seedvr_enabled': True,
            'seedvr_selected': 'SeedVR model',
            'seedvr_scale': 2,
            'seedvr_seed': -1,
            'seedvr_steps': 1,
            'seedvr_cfg_scale': 1.5,
            'seedvr_cfg_rescale': 0.0,
            'seedvr_tile_size': 1024,
            'seedvr_tile_overlap': 0.25,
            'seedvr_batch_size': 1,
            'seedvr_batch_overlap': 0,
            'seedvr_offload': True,
            'seedvr_interpolate': 0,
            'seedvr_codec': 'none',
            'seedvr_codec_opt': '',
            'seedvr_vae_memory': 0.5,
            'seedvr_vae_tile_encode': True,
            'seedvr_vae_tile_decode': True,
        }
        pp = PostprocessedImage(Image.new('RGB', (8, 8)))

        with patch.object(shared, 'sd_upscalers', [model]), patch.dict(shared.opts.data, {'upscaler_unload': True}):
            ScriptSeedVR().process(pp, **params)

        self.assertEqual(scaler.unloaded, ['SeedVR model'])

    def test_hqx_reaches_near_target_in_one_pass(self):
        scaler = UpscalerHQX()
        image = Image.new('RGB', (100, 100), 'white')

        with patch.object(scaler, 'do_upscale', wraps=scaler.do_upscale) as do_upscale:
            result = scaler.upscale(image, 2.04, 'HQX Interpolation')

        do_upscale.assert_called_once()
        self.assertEqual(result.size, (204, 204))

    def test_icb_reaches_target(self):
        image = Image.new('RGB', (24, 18), 'white')
        result = UpscalerICBI().upscale(image, 2.0, 'ICB Interpolation')

        self.assertEqual(result.size, (48, 36))

    def test_blend_with_second_upscaler_reaches_target(self):
        pp = PostprocessedImage(Image.new('RGB', (24, 18), 'white'))
        upscalers = UpscalerICBI().scalers + UpscalerResize().scalers

        with patch.object(shared, 'sd_upscalers', upscalers):
            ScriptPostprocessingUpscale().process(
                pp, upscale_mode=0, upscale_by=2.0, upscaler_1_name='ICB Interpolation',
                upscaler_2_name='Resize Lanczos', upscaler_2_visibility=0.5,
            )

        self.assertEqual(pp.image.size, (48, 36))
        self.assertEqual(pp.info['Postprocess upscaler 2'], 'Resize Lanczos')

    def test_hqx_exact_size_preserves_pixels(self):
        scaler = UpscalerHQX()
        image = Image.new('RGB', (100, 100), 'white')
        image.putpixel((50, 50), (32, 64, 128))
        expected = scaler.do_upscale(image, 'HQX Interpolation')

        result = scaler.upscale(image, 2.0, 'HQX Interpolation')

        self.assertEqual(result.size, (200, 200))
        self.assertEqual(result.tobytes(), expected.tobytes())

    def test_scale_to_crop_has_no_black_edge(self):
        pp = PostprocessedImage(Image.new('RGB', (100, 100), 'white'))

        with patch.object(shared, 'sd_upscalers', UpscalerHQX().scalers):
            ScriptPostprocessingUpscale().process(
                pp, upscale_mode=1, upscale_to_width=204, upscale_to_height=204,
                upscale_crop=True, upscaler_1_name='HQX Interpolation',
            )

        self.assertEqual(pp.image.size, (204, 204))
        self.assertEqual(pp.image.getextrema(), ((255, 255),) * 3)

    def test_scale_to_without_crop_covers_both_axes(self):
        with patch.object(shared, 'sd_upscalers', UpscalerHQX().scalers):
            for source, expected in [((12, 11), (16, 15)), ((11, 12), (15, 16))]:
                with self.subTest(source=source):
                    pp = PostprocessedImage(Image.new('RGB', source))
                    ScriptPostprocessingUpscale().process(
                        pp, upscale_mode=1, upscale_to_width=15, upscale_to_height=15,
                        upscale_crop=False, upscaler_1_name='HQX Interpolation',
                    )
                    self.assertEqual(pp.image.size, expected)


if __name__ == '__main__':
    unittest.main()
