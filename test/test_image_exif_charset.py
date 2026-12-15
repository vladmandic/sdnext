import unittest
from io import BytesIO

import piexif
import piexif.helper
from PIL import Image

from modules.image.metadata import read_info_from_image, safe_decode_string


class TestImageExifCharset(unittest.TestCase):
    @staticmethod
    def _read_jpeg(exif, **save_args):
        with BytesIO() as data, Image.new('RGB', (8, 8)) as source:
            source.save(data, 'JPEG', exif=piexif.dump(exif), **save_args)
            data.seek(0)
            with Image.open(data) as image:
                return read_info_from_image(image)

    def test_ascii_tags_use_declared_type(self):
        cases = (
            ('0th', piexif.ImageIFD.Make, 'Make', b'SONY', 'SONY'),
            ('0th', piexif.ImageIFD.Make, 'Make', b'Canon', 'Canon'),
            ('0th', piexif.ImageIFD.Artist, 'Artist', b'Jane', 'Jane'),
            ('0th', piexif.ImageIFD.Make, 'Make', b'ASCIIcam', 'ASCIIcam'),
            ('0th', piexif.ImageIFD.Make, 'Make', b'JIS'.ljust(9, b'\x00'), 'JIS'),
            ('0th', piexif.ImageIFD.Copyright, 'Copyright', b'UNICODE\x00Jane', 'UNICODEJane'),
            ('Exif', piexif.ExifIFD.LensModel, 'LensModel', b'Zoom', 'Zoom'),
            ('0th', piexif.ImageIFD.Artist, 'Artist', b'caf\xe9!', 'café!'),
        )
        for ifd, tag, name, raw, expected in cases:
            with self.subTest(tag=name, raw=raw):
                _, items = self._read_jpeg({ifd: {tag: raw}})
                self.assertEqual(items.get(name), expected)

    def test_ascii_user_comment(self):
        for text in ('abcd', 'abcde'):
            with self.subTest(text=text):
                comment = b'ASCII\x00\x00\x00' + text.encode('ascii')
                info, _ = self._read_jpeg({'Exif': {piexif.ExifIFD.UserComment: comment}})
                self.assertEqual(info, text)

    def test_unicode_user_comment(self):
        text = '你好'
        marker = b'UNICODE\x00'
        cases = (
            ('piexif BE', piexif.helper.UserComment.dump(text, encoding='unicode'), text),
            ('LE', marker + 'abcd'.encode('utf-16-le'), 'abcd'),
            ('LE with BOM', marker + b'\xff\xfe' + text.encode('utf-16-le'), text),
            ('BE with BOM', marker + b'\xfe\xff' + text.encode('utf-16-be'), text),
        )
        for encoding, comment, expected in cases:
            with self.subTest(encoding=encoding):
                info, _ = self._read_jpeg({'Exif': {piexif.ExifIFD.UserComment: comment}})
                self.assertEqual(info, expected)

    def test_jis_user_comment(self):
        text = '日本語'
        comments = (
            piexif.helper.UserComment.dump(text, encoding='jis'),
            b'JIS\x00\x00\x00\x00\x00' + text.encode('iso2022_jp'),
        )
        for comment in comments:
            with self.subTest(comment=comment):
                info, _ = self._read_jpeg({'Exif': {piexif.ExifIFD.UserComment: comment}})
                self.assertEqual(info, text)

    def test_undefined_user_comment_uses_fallback(self):
        text = '你好'
        comment = b'\x00' * 8 + text.encode('utf-16-be')
        info, _ = self._read_jpeg({'Exif': {piexif.ExifIFD.UserComment: comment}})
        self.assertEqual(info, text)

    def test_jpeg_comment_uses_legacy_fallback(self):
        _, items = self._read_jpeg({}, comment=b'\x00' * 8 + b'abcd')
        self.assertEqual(items.get('comment'), 'abcd')

    def test_legacy_fallbacks(self):
        cases = (
            (b'abc', 'abc'),
            (b'\x00abc', 'abc'),
            (b'ASCIIabc', 'abc'),
            (b'UNICODEabc', 'abc'),
            ('你好'.encode('utf-16-be'), '你好'),
            ('café'.encode('utf-8'), 'café'),
            (b'caf\xe9!', 'café!'),
            (b'ASCII\x00\x00\x00caf\xe9!', 'café!'),
            (b' \x00 ', None),
        )
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(safe_decode_string(raw), expected)


if __name__ == '__main__':
    unittest.main()
