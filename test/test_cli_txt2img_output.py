import base64
import io
import runpy
import sys
import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from PIL import ExifTags, Image


CLI_PATH = Path(__file__).resolve().parents[1] / 'cli' / 'api-txt2img.py'


class TestCliTxt2ImgOutput(unittest.TestCase):
    def save(self, filename, received_exif):
        with io.BytesIO() as buffer:
            Image.new('RGB', (16, 12)).save(buffer, 'JPEG', exif=received_exif)
            encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
        response = Mock(status_code=200)
        response.json.return_value = {'images': [encoded], 'info': ''}
        with TemporaryDirectory() as folder:
            output = Path(folder) / filename
            with (
                patch.object(sys, 'argv', [str(CLI_PATH), '--output', str(output)]),
                patch('requests.post', return_value=response),
                patch('logging.basicConfig'),
                warnings.catch_warnings(),
            ):
                runpy.run_path(str(CLI_PATH), run_name='__main__')
            with Image.open(output) as saved:
                saved.load()
                self.assertEqual('exif' in saved.info, bool(received_exif))
                return saved.getexif().get_ifd(ExifTags.IFD.Exif).get(ExifTags.Base.UserComment)

    def test_output(self):
        comment = b'ASCII\x00\x00\x00prompt: a cat'
        exif = Image.Exif()
        exif[ExifTags.IFD.Exif] = {ExifTags.Base.UserComment: comment}
        for filename in ('output.png', 'output.jpg'):
            with self.subTest(filename=filename, exif=True):
                self.assertEqual(self.save(filename, exif), comment)
            with self.subTest(filename=filename, exif=False):
                self.assertIsNone(self.save(filename, b''))


if __name__ == '__main__':
    unittest.main()
