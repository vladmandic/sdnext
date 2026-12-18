#!/usr/bin/env python
"""Offline tests for legacy CSV style migration."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, script_dir)
os.chdir(script_dir)

os.environ['SD_INSTALL_QUIET'] = '1'

import modules.cmd_args  # pylint: disable=wrong-import-position
import installer  # pylint: disable=wrong-import-position
with patch.object(sys, 'argv', sys.argv[:1]):
    modules.cmd_args.parse_args()
installer.add_args(modules.cmd_args.parser)
modules.cmd_args.parsed, _ = modules.cmd_args.parser.parse_known_args([])

from modules import paths, shared, styles  # pylint: disable=wrong-import-position


class TestStylesMigration(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(paths, 'models_path', directory))
        self.enterContext(patch.dict(shared.opts.data, extra_networks_styles=False))
        self.csv_path = Path(directory) / 'styles.csv'
        self.folder = Path(directory) / 'styles'

    def migrate(self):
        return styles.StyleDatabase(SimpleNamespace(styles_dir=str(self.csv_path), extra_networks_styles=False))

    def test_non_colliding_names_keep_filenames(self):
        self.csv_path.write_text('name,prompt\nCinematic,movie still\nPhoto/Portrait,studio portrait\n', encoding='utf-8')
        db = self.migrate()
        self.assertEqual({s.name: Path(s.filename).name for s in db.styles.values()}, {'Cinematic': 'Cinematic.json', 'Photo/Portrait': 'PhotoPortrait.json'})

    def test_migration_and_retry(self):
        source = b'name,prompt,negative_prompt\nAnime,cel shading,blur\nAnime!,ink lines,noise\n'
        existing = b'{"name":"Inks","prompt":"ink drawing","negative":"faded"}\n'
        self.csv_path.write_bytes(source)
        self.folder.mkdir()
        (self.folder / 'Anime.json').write_bytes(existing)

        for retry in (False, True):
            if retry:
                (self.folder / 'Anime_2.json').unlink()  # simulate a stop before the second row was saved
            db = self.migrate()
            self.assertEqual({(s.name, s.prompt, s.negative_prompt) for s in db.styles.values()},
                             {('Anime', 'cel shading', 'blur'), ('Anime!', 'ink lines', 'noise'), ('Inks', 'ink drawing', 'faded')})
            self.assertEqual({p.name for p in self.folder.iterdir()}, {'Anime.json', 'Anime_1.json', 'Anime_2.json'})
            self.assertEqual((self.folder / 'Anime.json').read_bytes(), existing)
            self.assertEqual(self.csv_path.read_bytes(), source)


if __name__ == '__main__':
    unittest.main(verbosity=2)
