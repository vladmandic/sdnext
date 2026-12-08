"""Offline tests for applying style extra parameters to a processing request and server options."""

import os
import unittest
from unittest.mock import patch

os.environ.setdefault('SD_INSTALL_QUIET', '1')

import installer  # pylint: disable=wrong-import-position
from modules import cmd_args  # pylint: disable=wrong-import-position

cmd_args.parse_args()
installer.add_args(cmd_args.parser)
cmd_args.parsed, _ = cmd_args.parser.parse_known_args([])

from modules import shared, styles  # pylint: disable=wrong-import-position
from modules.processing_class import StableDiffusionProcessingTxt2Img  # pylint: disable=wrong-import-position


class TestStyleExtra(unittest.TestCase):
    def test_refine_and_hires_false(self):
        for value in ('False', 'false', 'FALSE', 'fAlSe'):
            with self.subTest(value=value):
                p = StableDiffusionProcessingTxt2Img(prompt='x', enable_hr=True, hr_force=True)
                styles.apply_styles_to_extra(p, styles.Style('test', extra=f'Refine: {value}, HiReS: {value}'))
                self.assertIs(p.enable_hr, False)
                self.assertIs(p.hr_force, False)

    def test_save_to_dirs_boolean(self):
        for value, expected in (('False', False), ('fAlSe', False), ('True', True), ('tRuE', True)):
            with self.subTest(value=value), patch.dict(shared.opts.data, save_to_dirs=not expected):
                p = StableDiffusionProcessingTxt2Img(prompt='x')
                styles.apply_styles_to_extra(p, styles.Style('test', extra=f'save_to_dirs: {value}'))
                self.assertIs(shared.opts.data['save_to_dirs'], expected)

    def test_refine_and_hires_true(self):
        p = StableDiffusionProcessingTxt2Img(prompt='x', enable_hr=False, hr_force=False)
        styles.apply_styles_to_extra(p, styles.Style('test', extra='Refine: True, Hires: tRuE'))
        self.assertIs(p.enable_hr, True)
        self.assertIs(p.hr_force, True)

    def test_numbers_and_style_wildcard(self):
        for size in ('1152x864', '1152X864'):
            with self.subTest(size=size):
                p = StableDiffusionProcessingTxt2Img(prompt='x', steps=20, cfg_scale=7.0, width=512, height=512)
                style = styles.Style('test', extra='Steps: 30, CFG scale: 5.5, Size: {size}', wildcards=f'{{size}}={size}')
                styles.apply_styles_to_extra(p, style)
                self.assertEqual((p.steps, p.cfg_scale, p.width, p.height), (30, 5.5, 1152, 864))

    def test_unset_boolean_field(self):
        p = StableDiffusionProcessingTxt2Img(prompt='x')
        styles.apply_styles_to_extra(p, styles.Style('test', extra='samples_save: fAlSe'))
        self.assertIs(p.samples_save, False)

    def test_boolean_spelling_in_string_option(self):
        with patch.dict(shared.opts.data, samples_filename_pattern='[seq]'):
            p = StableDiffusionProcessingTxt2Img(prompt='x')
            styles.apply_styles_to_extra(p, styles.Style('test', extra='samples_filename_pattern: True'))
            self.assertEqual(shared.opts.data['samples_filename_pattern'], 'true')

    def test_recovered_scheduler_and_repeated_steps(self):
        p = StableDiffusionProcessingTxt2Img(prompt='x')
        style = styles.Style('test', extra='schedulers_beta_schedule: LINEAR, STEPS: 10, steps: 20, STEPS: 30')
        styles.apply_styles_to_extra(p, style)
        self.assertEqual((p.schedulers_beta_schedule, p.steps), ('linear', 30))

    def test_recovered_model_reloads_once(self):
        p = StableDiffusionProcessingTxt2Img(prompt='x')
        with patch.dict(shared.opts.data), patch.object(styles.sd_models, 'reload_model_weights') as reload_model:
            styles.apply_styles_to_extra(p, styles.Style('test', extra='Model: first, Steps: 30, MODEL: second'))
            self.assertEqual(shared.opts.data['sd_model_checkpoint'], 'second')
            reload_model.assert_called_once_with()
