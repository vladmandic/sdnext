import os
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image


class TestImageResizeOutpaint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Importing shared can create settings and cache files.
        tmp = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.enterClassContext(patch.dict(
            os.environ, SD_DATADIR=tmp, SD_MODELSDIR=tmp, SD_OFFLINE='1',
            SD_CONFIG=os.path.join(tmp, 'config.json'), SD_SECRETS=os.path.join(tmp, 'secrets.json'),
            MPLCONFIGDIR=tmp, TORCHINDUCTOR_CACHE_DIR=tmp, TRITON_CACHE_DIR=tmp,
        ))

    def setUp(self):
        self.image = Image.new('RGB', (8, 4), (20, 40, 60))
        self.image.paste((160, 180, 200), (0, 2, 8, 4))
        self.content_box = (2, 3, 10, 7)
        self.padded = Image.new('RGB', (13, 9))
        self.padded.paste(self.image, self.content_box)
        self.padded.paste((140, 70, 210), (2, 6, 10, 7))
        self.padded.paste((35, 235, 90), (9, 3, 10, 7))

    def _resize(self, mode, background):
        from modules import shared
        from modules.image.resize import resize_image

        with patch.dict(shared.opts.data, image_background=background):
            return resize_image(mode, self.image, 8, 8, upscaler_name='None')

    def test_outpaint_passes_black_padding_to_masking(self):
        from modules import masking

        with patch.object(masking, 'outpaint', wraps=masking.outpaint) as outpaint:
            self._resize(4, '#ff0000')

        outpaint.assert_called_once()
        padded = outpaint.call_args.args[0]
        self.assertEqual(padded.getpixel((0, 0)), (0, 0, 0))

    def test_outpaint_extends_edges(self):
        for background in ('#ff0000', '#000000'):
            with self.subTest(background=background):
                result = self._resize(4, background)
                self.assertEqual(result.getpixel((0, 0)), (20, 40, 60))
                self.assertEqual(result.getpixel((7, 7)), (160, 180, 200))

    def test_outpaint_black_input(self):
        for mode in ('RGB', 'L'):
            with self.subTest(mode=mode):
                self.image = Image.new(mode, (8, 4))
                self.assertEqual(self._resize(4, '#ff0000'), Image.new('RGB', (8, 8)))

    def test_fill_uses_configured_color(self):
        result = self._resize(3, '#0000ff')
        self.assertEqual(result.getpixel((0, 0)), (0, 0, 255))

    def test_outpaint_mask_covers_content_box(self):
        from modules import masking

        result, mask = masking.outpaint(self.padded)
        expected_mask = Image.new('L', self.padded.size)
        expected_mask.paste(255, self.content_box)
        self.assertEqual(result.size, self.padded.size)
        self.assertEqual(mask.getbbox(), self.content_box)
        self.assertEqual(mask, expected_mask)

    def test_outpaint_extends_last_content_row(self):
        from modules import masking

        result, _ = masking.outpaint(self.padded)
        left, _, right, bottom = self.content_box
        padding = result.crop((left, bottom, right, bottom + 1))
        edge = self.padded.crop((left, bottom - 1, right, bottom))
        self.assertEqual(padding.tobytes(), edge.tobytes())

    def test_resize_outpaint_preserves_bottom_right_content(self):
        image = self.padded.crop(self.content_box)
        for source, box in ((image, (0, 2, 8, 6)), (image.transpose(Image.Transpose.TRANSPOSE), (2, 0, 6, 8))):
            with self.subTest(size=source.size):
                self.image = source
                result = self._resize(4, '#ff0000')
                bottom_right = (source.width - 1, source.height - 1)
                self.assertEqual(result.getpixel((7, 7)), source.getpixel(bottom_right))
                self.assertEqual(result.crop(box), source)


if __name__ == '__main__':
    unittest.main()
