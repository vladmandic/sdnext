"""Offline regression for per-line options in the prompts-from-file script."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import installer
from modules import cmd_args

# Initialize SD.Next arguments before importing the script.
with patch.object(sys, 'argv', sys.argv[:1]):
    cmd_args.parse_args()
installer.add_args(cmd_args.parser)
cmd_args.parsed, _ = cmd_args.parser.parse_known_args([])

from scripts import prompts_from_file


class TestPromptsFromFile(unittest.TestCase):
    def run_lines(self, text, **params):
        jobs = []

        def process_images(p):
            jobs.append(p)
            if '<lora:' in p.prompt: # what lora activation does
                p.extra_generation_params['LoRA networks'] = p.prompt.split(':')[1]
            return SimpleNamespace(all_seeds=[], all_prompts=[], all_negative_prompts=[], images=[], infotexts=[], index_of_first_image=0)

        p = SimpleNamespace(**{'seed': 1, 'n_iter': 1, 'batch_size': 1, 'styles': [], 'detailer_enabled': False, 'extra_generation_params': {}, **params})
        with (
            patch.object(prompts_from_file, 'process_images', process_images),
            patch.object(prompts_from_file, 'get_processed', Mock()),
            patch.object(prompts_from_file, 'state', SimpleNamespace(job_count=0, interrupted=False)),
        ):
            prompts_from_file.PromptsFromFileScript().run(p, False, False, text)
        return jobs

    def test_styles_are_passed_as_a_list(self):
        cases = (
            ('--prompt cat --styles Anime', ['Anime']),
            ('--prompt cat --styles "Anime, Fine Art"', ['Anime', 'Fine Art']),
            ('--prompt cat --styles ""', []),
            ('--prompt cat', ['Default']),
        )
        for line, expected in cases:
            with self.subTest(line=line):
                self.assertEqual(self.run_lines(line, styles=['Default'])[0].styles, expected)

    def test_detailer_is_switched_per_line(self):
        jobs = self.run_lines('--prompt cat --detailer true\n--prompt cat --detailer false\n--prompt cat', detailer_enabled=False)
        self.assertEqual([job.detailer_enabled for job in jobs], [True, False, False])
        jobs = self.run_lines('--prompt cat --detailer false\n--prompt cat', detailer_enabled=True)
        self.assertEqual([job.detailer_enabled for job in jobs], [False, True])

    def test_metadata_of_a_line_stays_with_it(self):
        params = {'Mask blur': 4}
        jobs = self.run_lines('cat <lora:ink:1>\ncat', extra_generation_params=params)
        self.assertEqual([job.extra_generation_params for job in jobs], [{'Mask blur': 4, 'LoRA networks': 'ink'}, {'Mask blur': 4}])
        self.assertEqual(params, {'Mask blur': 4})

    def test_other_options_are_unchanged(self):
        job = self.run_lines('--prompt a cat --steps 30 --cfg_scale 7.5 --seed -1 --tiling true')[0]
        self.assertEqual((job.prompt, job.steps, job.cfg_scale, job.seed, job.tiling), ('a cat', 30, 7.5, -1, True))


if __name__ == '__main__':
    unittest.main()
