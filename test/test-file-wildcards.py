#!/usr/bin/env python
"""
Offline tests for file wildcard parsing in ``modules.styles``.

Usage:
    python test/test-file-wildcards.py
"""

import os
import sys
import tempfile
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

from modules import shared, styles  # pylint: disable=wrong-import-position


def test_wildcard_does_not_match_across_prompt_lines():
    prompt = (
        '__portrait-type__,\n'
        '__hair_color__ __hair__female__.\n'
        '__clothing-sexy__.\n'
    )
    with tempfile.TemporaryDirectory() as directory:
        wildcard_file = os.path.join(directory, 'portrait-type.txt')
        with open(wildcard_file, 'w', encoding='utf-8') as f:
            f.write('portrait')
        with patch.object(shared, 'opts', SimpleNamespace(wildcards_enabled=True, wildcards_dir=directory)), \
                patch.object(styles.files_cache, 'list_files', return_value=[wildcard_file]):
            _, _, missing = styles.apply_file_wildcards(prompt)

    assert '.\n' not in missing, missing


if __name__ == '__main__':
    test_wildcard_does_not_match_across_prompt_lines()
