"""Offline tests for extracting comments from generation prompts."""

import os
import unittest
from types import SimpleNamespace

os.environ.setdefault('SD_INSTALL_QUIET', '1')

import installer  # pylint: disable=wrong-import-position
from modules import cmd_args  # pylint: disable=wrong-import-position

cmd_args.parse_args()
installer.add_args(cmd_args.parser)
cmd_args.parsed, _ = cmd_args.parser.parse_known_args([])

from modules import infotext, shared  # pylint: disable=wrong-import-position


class TestPromptComments(unittest.TestCase):
    def test_extract_comments(self):
        for prompt, cleaned, comment in (
            ('/*first*/ a cat /*second*/ on a mat', ' a cat  on a mat', 'first, second'),
            ('x/*one*//*two*/y/*three*/z', 'xyz', 'one, two, three'),
            ('a/*same*/b/*same*/c', 'abc', 'same, same'),
            ('a cat /* only one */ on a mat', 'a cat  on a mat', ' only one '),
            ('a/**/b', 'ab', ''),
            ('a cat /*', 'a cat /*', 'existing'),
        ):
            with self.subTest(prompt=prompt):
                p = SimpleNamespace(prompt=prompt, extra_generation_params={'Steps': 20, 'Comment': 'existing'})
                shared.prompt_styles.extract_comments(p)
                self.assertEqual(p.prompt, cleaned)
                self.assertEqual(p.extra_generation_params, {'Steps': 20, 'Comment': comment})

    def test_trailing_backslash_round_trips(self):
        p = SimpleNamespace(prompt=r'a/*one\*//*two*/b', extra_generation_params={})
        shared.prompt_styles.extract_comments(p)
        comment = infotext.quote(p.extra_generation_params['Comment'])
        params = infotext.parse(f'{p.prompt}\nSteps: 20, Comment: {comment}, Seed: 7')
        self.assertEqual((params['Prompt'], params['Comment'], params['Seed']), ('ab', r'one\, two', 7))
