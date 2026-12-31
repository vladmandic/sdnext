"""Offline test for captioning directories with non-image sidecars."""

import runpy
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from PIL import Image


class CaptionDirectoryTest(unittest.IsolatedAsyncioTestCase):
    async def test_skip_sidecar_and_caption_next_image(self):
        root = Path(__file__).resolve().parents[1]
        script = root / 'cli' / 'api-caption.py'
        api = SimpleNamespace(session=AsyncMock(), close=AsyncMock(), post=AsyncMock())
        (root / 'tmp').mkdir(exist_ok=True)
        with (
            tempfile.TemporaryDirectory(dir=root / 'tmp') as folder,
            patch.dict(sys.modules, {'sdapi': api}),
            patch.object(sys, 'path', [str(script.parent), *sys.path]),
            patch.object(sys, 'argv', [str(script), folder]),
            patch('logging.basicConfig'),
            warnings.catch_warnings(),
        ):
            Path(folder, 'cat.txt').write_text('cat', encoding='utf8')
            Image.new('RGB', (2, 2)).save(Path(folder, 'cat.png'))
            cli = runpy.run_path(str(script))
            api.post.side_effect = [cli['Map'](caption='cat'), cli['Map'](tags='kitten')]
            with patch('os.walk', return_value=[(folder, [], ['cat.txt', 'cat.png'])]):
                await cli['main']()
            self.assertEqual(cli['stats'], {'captions': {'cat': 1}, 'keywords': {'kitten': 1}})
            api.close.assert_awaited_once()


if __name__ == '__main__':
    unittest.main()
