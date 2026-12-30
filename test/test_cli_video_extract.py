"""Exercise the start and end offsets in the video extraction CLI."""

from pathlib import Path
import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest


CLI = Path(__file__).resolve().parents[1] / 'cli' / 'video-extract.py'


@unittest.skipUnless(importlib.util.find_spec('filetype'), 'requires CLI filetype dependency')
@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'requires FFmpeg')
class TestVideoExtract(unittest.TestCase):
    def test_skip_end_is_independent_of_skip_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / 'sample.mp4'
            subprocess.run([
                'ffmpeg', '-loglevel', 'error', '-f', 'lavfi', '-i', 'testsrc=size=64x48:duration=4:rate=4',
                '-c:v', 'mpeg4', str(video),
            ], check=True)
            for start, end, expected in [(0, 1, 6), (1, 0, 6), (1, 1, 4), (0, 0, 8)]:
                with self.subTest(start=start, end=end):
                    output = Path(tmp) / f'frames-{start}-{end}'
                    subprocess.run([
                        sys.executable, str(CLI), '--input', str(video), '--output', str(output),
                        '--fps', '2', '--skipstart', str(start), '--skipend', str(end),
                    ], check=True)
                    self.assertEqual(len(list(output.glob('*.jpg'))), expected)


if __name__ == '__main__':
    unittest.main()
