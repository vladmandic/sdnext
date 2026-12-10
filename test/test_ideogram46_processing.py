import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from modules.processing_args import task_specific_kwargs
from modules import sd_models
from pipelines import model_ideogram46
from pipelines.ideogram import IDEOGRAM46_SPEC


class Ideogram46Pipeline:
    pass


class TestIdeogram46Processing(unittest.TestCase):
    def test_loader_preloads_components_and_marks_reference_support(self):
        transformer = object()
        text_encoder = object()
        pipe = SimpleNamespace()
        with (
            patch.object(model_ideogram46.sd_models, 'path_to_repo', return_value='ideogram-ai/Ideogram-4.6-dev'),
            patch.object(model_ideogram46.sd_models, 'hf_auth_check'),
            patch.object(model_ideogram46.model_quant, 'get_dit_args', return_value=({'revision': 'main'}, {})),
            patch.object(model_ideogram46.generic, 'load_transformer', return_value=transformer) as load_transformer,
            patch.object(model_ideogram46.generic, 'load_text_encoder', return_value=text_encoder) as load_text_encoder,
            patch.object(model_ideogram46.diffusers.Ideogram46Pipeline, 'from_pretrained', return_value=pipe) as from_pretrained,
            patch.object(model_ideogram46.sd_hijack_te, 'init_hijack'),
            patch.object(model_ideogram46.sd_hijack_vae, 'init_hijack'),
            patch.object(model_ideogram46.devices, 'torch_gc'),
        ):
            result = model_ideogram46.load_ideogram46(object(), {})

        self.assertIs(result, pipe)
        self.assertIs(load_transformer.call_args.kwargs['native_spec'], IDEOGRAM46_SPEC)
        self.assertEqual(load_text_encoder.call_args.kwargs['cls_name'].__name__, 'Qwen3VLModel')
        self.assertIs(from_pretrained.call_args.kwargs['transformer'], transformer)
        self.assertIs(from_pretrained.call_args.kwargs['text_encoder'], text_encoder)
        self.assertEqual(from_pretrained.call_args.kwargs['revision'], 'main')
        self.assertEqual(pipe.task_args, {'output_type': 'np'})
        self.assertEqual(pipe.max_condition_images, 1)

    def test_init_image_becomes_reference_images(self):
        image = Image.new('RGB', (512, 512))
        p = SimpleNamespace(
            init_images=[image],
            width=512,
            height=512,
            ops=['txt2img'],
            vae_type='Default',
            denoising_strength=0.5,
            is_hr_pass=False,
            size_from_input=False,
            extra_generation_params={},
            task_args={},
        )
        with (
            patch('modules.processing_helpers.resize_init_images', return_value=(512, 512)),
            patch('modules.sd_vae.get_vae_scale_factor', return_value=8),
            patch('modules.sd_models.get_diffusers_task', return_value=sd_models.DiffusersTaskType.TEXT_2_IMAGE),
            patch('modules.sd_models.get_max_condition_images', return_value=1),
        ):
            args = task_specific_kwargs(p, Ideogram46Pipeline())

        self.assertEqual(args['reference_images'], [[image]])
        self.assertEqual((args['width'], args['height']), (512, 512))
        self.assertNotIn('image', args)
        self.assertNotIn('strength', args)
        self.assertEqual(p.ops, ['img2img'])


if __name__ == '__main__':
    unittest.main()
