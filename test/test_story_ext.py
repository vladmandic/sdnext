"""Offline regression for the Story mode frame prompt and LoRA cycle."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import installer
from modules import cmd_args

# Initialize SD.Next arguments before importing the story script.
with patch.object(sys, 'argv', sys.argv[:1]):
    cmd_args.parse_args()
installer.add_args(cmd_args.parser)
cmd_args.parsed, _ = cmd_args.parser.parse_known_args([])

from scripts import story_ext


class TestStoryExt(unittest.TestCase):
    def test_frame_prompt_cycle_ignores_final_line_ending(self):
        script = story_ext.StoryScript()
        enhancer = Mock(model=story_ext.Options.img2img[0])
        enhancer.enhance.return_value = '{"frames": ["a cat", "a cat", "a cat", "a cat"]}'
        frame_a = 'red light <lora:alpha:0.8>'
        frame_b = 'blue light <lora:beta:0.5>'
        prompt_a = 'red light\na cat. <lora:alpha:0.8>'
        prompt_b = 'blue light\na cat. <lora:beta:0.5>'
        alternating = [prompt_a, prompt_b, prompt_a, prompt_b]
        cases = (
            ('LF', f'{frame_a}\n{frame_b}\n', alternating),
            ('CRLF', f'{frame_a}\r\n{frame_b}\r\n', alternating),
            ('interior blank', f'{frame_a}\n\n{frame_b}\n', [prompt_a, 'a cat.', prompt_b, prompt_a]),
        )

        with (
            patch.object(story_ext, 'shared', SimpleNamespace(sd_model=None, state=Mock())),
            patch.object(story_ext.processing, 'process_init'),
            patch.object(script, 'get_enhancer', return_value=enhancer),
        ):
            for case, frame_prompts, expected in cases:
                with self.subTest(case=case):
                    p = SimpleNamespace(prompt='a cat', all_prompts=[], negative_prompt='', all_negative_prompts=[], seed=1, extra_generation_params={})
                    script.process(p, True, 4, '', False, False, False, frame_prompts, 'Default')

                    self.assertIsNone(p.story_mode_error)
                    self.assertEqual(p.story_mode_prompts, expected)


if __name__ == '__main__':
    unittest.main()
