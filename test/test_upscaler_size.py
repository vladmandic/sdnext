import unittest
from unittest.mock import patch

from PIL import Image

from modules import shared
from modules.scripts_postprocessing import PostprocessedImage
from modules.upscaler_algo import UpscalerHQX, UpscalerICBI
from modules.upscaler_simple import UpscalerResize
from scripts.postprocessing_upscale import ScriptPostprocessingUpscale


class TestUpscalerSize(unittest.TestCase):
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
