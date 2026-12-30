import base64
import io
import unittest
from threading import Lock
from unittest.mock import Mock, patch

from PIL import Image

from modules import progress, scripts_manager, sd_models, sd_samplers, shared
from modules.api import generate, models
from modules.modeldata import model_data


def encode_png(image, **save_options):
    with io.BytesIO() as buffer:
        image.save(buffer, format='PNG', **save_options)
        return base64.b64encode(buffer.getvalue()).decode('ascii')


class TestAPIImg2ImgAlpha(unittest.TestCase):
    def prepare_inits(self, *payloads, background=None, script_name=''):
        api = generate.APIGenerate(Lock())
        api.default_script_arg_img2img = [0]
        script = Mock()
        script.title.return_value = 'test'
        runner = Mock(scripts=[script], selectable_scripts=[script])
        runner.after.return_value = None
        request = models.ReqImg2Img(
            init_images=list(payloads), width=8, height=8, send_images=False, img2img_background_color=background, script_name=script_name,
        )
        decoded = []
        flattened = []
        runner.run.side_effect = lambda p, *_: decoded.extend(p.init_images)

        def initialize(processing):
            # Exercise the real init-image processing without running inference.
            decoded.extend(processing.init_images)
            processing.init()
            flattened.extend(processing.init_images)

        with (
            patch.object(scripts_manager, 'scripts_img2img', runner),
            patch.object(model_data, 'get_sd_model', return_value=None),
            patch.object(sd_models, 'set_diffuser_pipe', return_value=None),
            patch.dict(sd_samplers.all_samplers_map, {'Default': object()}),
            patch.dict(shared.opts.data, img2img_background_color='#0000ff', img2img_color_correction=False, save_init_img=False),
            patch.object(shared, 'state', Mock(error=None)),
            patch.object(progress, 'start_task'),
            patch.object(progress, 'finish_task'),
            patch.object(generate, 'process_images', side_effect=initialize),
        ):
            api.post_img2img(request)
        return decoded, flattened

    def test_request_fill_replaces_hidden_red_and_preserves_opaque_rgb(self):
        transparent = Image.new('RGBA', (8, 8), (255, 0, 0, 0))
        opaque = Image.new('RGB', (8, 8), (14, 75, 38))
        decoded, flattened = self.prepare_inits(encode_png(transparent), encode_png(opaque), background='#ffffff')

        self.assertEqual(decoded[1].mode, 'RGB')
        self.assertEqual(flattened[1].mode, 'RGB')
        self.assertEqual(flattened[1].tobytes(), opaque.tobytes())
        self.assertEqual(flattened[0].mode, 'RGB')
        self.assertEqual(flattened[0].getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(decoded[0].getpixel((0, 0)), (255, 0, 0, 0))

    def test_selected_script_receives_composited_rgb(self):
        image = Image.new('RGBA', (8, 8), (255, 0, 0, 0))
        (script_image,), _ = self.prepare_inits(encode_png(image), background='#ffffff', script_name='test')

        self.assertEqual(script_image.getpixel((0, 0)), (255, 255, 255))

    def test_configured_fill_blends_partial_alpha(self):
        image = Image.new('RGBA', (8, 8), (255, 0, 0, 128))
        image.putpixel((1, 0), (24, 50, 90, 255))
        _, (flattened,) = self.prepare_inits(encode_png(image))

        self.assertEqual(flattened.getpixel((1, 0)), (24, 50, 90))
        self.assertEqual(flattened.getpixel((0, 0)), (128, 0, 127))

    def test_palette_png_transparency_uses_fill(self):
        image = Image.new('P', (8, 8))
        image.putpalette([255, 0, 0, 0, 255, 0])
        image.putpixel((1, 0), 1)
        data_url = f'data:image/png;base64,{encode_png(image, transparency=0)}'
        _, (flattened,) = self.prepare_inits(data_url)

        self.assertEqual(flattened.getpixel((1, 0)), (0, 255, 0))
        self.assertEqual(flattened.getpixel((0, 0)), (0, 0, 255))


if __name__ == '__main__':
    unittest.main()
