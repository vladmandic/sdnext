#!/usr/bin/env python
"""
Offline tests for file wildcard parsing in ``modules.styles``.

Usage:
    python test/test-file-wildcards.py
"""

import json
import os
import sys
import tempfile
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, script_dir)
os.chdir(script_dir)

os.environ['SD_INSTALL_QUIET'] = '1'

import modules.cmd_args  # pylint: disable=wrong-import-position
import installer  # pylint: disable=wrong-import-position
orig_argv = sys.argv
sys.argv = [sys.argv[0]]
try:
    modules.cmd_args.parse_args()
finally:
    sys.argv = orig_argv
installer.add_args(modules.cmd_args.parser)
modules.cmd_args.parsed, _ = modules.cmd_args.parser.parse_known_args([])

from modules import shared, styles, ui_extra_networks_wildcards  # pylint: disable=wrong-import-position


@contextmanager
def _wildcard_files(*names):
    with tempfile.TemporaryDirectory() as directory:
        paths = []
        for name in names:
            path = os.path.normpath(os.path.join(directory, name))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'w', encoding='utf-8') as f:
                f.write(name)
            paths.append(path)
        opts = SimpleNamespace(wildcards_enabled=True, wildcards_dir=directory, samples_format='png', extra_networks_view='gallery')
        with patch.object(shared, 'opts', opts), patch.object(styles.files_cache, 'list_files', return_value=paths):
            yield styles.apply_file_wildcards


def test_qualified_file_wildcards():
    missing = ('__sp/color__', [], ['sp/color'])
    with _wildcard_files('nsp/color.txt') as apply:
        assert apply('__sp/color__') == missing
        assert apply('__color__') == ('nsp/color.txt', ['color'], [])
        assert apply('__nsp/__') == ('nsp/color.txt', ['nsp/'], [])
    with _wildcard_files('longhair/color.txt', 'hair/color.txt') as apply:
        assert apply('__hair/color__') == ('hair/color.txt', ['hair/color'], [])
    with _wildcard_files('a/sp/color.txt') as apply:
        assert apply('__sp/color__') == missing
        assert apply(r'__A\Sp\color__') == ('a/sp/color.txt', [r'A\Sp\color'], [])


def test_nested_folder_card():
    with _wildcard_files('a/sp/color.txt') as apply, patch.object(ui_extra_networks_wildcards, 'wildcards_list', []):
        cards = ui_extra_networks_wildcards.ExtraNetworksPageWildcards().list_items()
        folder = os.path.join(shared.opts.wildcards_dir, 'a', 'sp')
        prompt = next(json.loads(card['prompt']).strip() for card in cards if card['filename'] == folder)
        assert apply(prompt) == ('a/sp/color.txt', [os.path.join('a', 'sp', '')], [])


def test_wildcard_does_not_match_across_prompt_lines():
    prompt = (
        '__portrait-type__,\n'
        '__hair_color__ __hair__female__.\n'
        '__clothing-sexy__.\n'
    )
    with _wildcard_files('portrait-type.txt') as apply:
        _, _, missing = apply(prompt)

    assert '.\n' not in missing, missing


if __name__ == '__main__':
    test_qualified_file_wildcards()
    test_nested_folder_card()
    test_wildcard_does_not_match_across_prompt_lines()
