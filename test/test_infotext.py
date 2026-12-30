"""Tests for prompt boundaries in saved generation metadata."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from modules import infotext


PARAMETERS = 'Steps: 20, Size: 512x512, Seed: 1234, CFG scale: 6.0'


class TestInfotext(unittest.TestCase):
    def test_multiline_prompt_keywords(self):
        for phrase in (
            'stone steps: worn granite, moss',
            'a poster, size: large, bold colors',
            'a bag of seed: sunflower, macro',
            'a sign reading negative prompt: none',
            'Steps: carved into granite',
        ):
            with self.subTest(phrase=phrase):
                prompt = f'weathered stone\n{phrase}\nunder soft light'
                parsed = infotext.parse(f'{prompt}\nNegative prompt: blurry\n{PARAMETERS}')
                self.assertEqual(
                    (parsed.get('Prompt'), parsed.get('Negative prompt'), parsed.get('Steps'), parsed.get('Seed')),
                    (prompt, 'blurry', 20, 1234),
                )

    def test_negative_and_template_keywords(self):
        for field, value in (
            ('Negative prompt', 'blurry steps: uneven\nsize: too small'),
            ('Template', 'a label with seed: sunflower\n{prompt}'),
            ('Negative template', 'a label with template: blank\n{prompt}'),
        ):
            with self.subTest(field=field):
                fields = {'Negative prompt': 'blurry'}
                fields[field] = value
                body = '\n'.join(f'{key}: {text}' for key, text in fields.items())
                parsed = infotext.parse(f'a cat on a mat\n{body}\n{PARAMETERS}')
                self.assertEqual((parsed.get(field), parsed.get('Steps')), (value, 20))

    def test_repeated_prompt_text(self):
        for separator in ('\n', ' '):
            with self.subTest(separator=separator):
                parsed = infotext.parse(separator.join(('blurry', 'Negative prompt: blurry', 'Steps: 20, Comment: blurry background')))
                self.assertEqual((parsed.get('Prompt'), parsed.get('Negative prompt'), parsed.get('Comment')), ('blurry', 'blurry', 'blurry background'))

    def test_writer_labels_require_a_space(self):
        prompt = 'a sign\nNegative prompt:literal'
        negative = 'blur\nTemplate:literal\nNegative template:literal'
        parsed = infotext.parse(f'{prompt}\nNegative prompt: {negative}\nSteps: 20')
        self.assertEqual(parsed, {'Prompt': prompt, 'Negative prompt': negative, 'Steps': 20})

    def test_empty_fields_and_optional_templates(self):
        parsed = infotext.parse('Negative prompt: \r\nTemplate: seed: packet\r\nSteps: 20\r\n')
        self.assertEqual(parsed, {'Prompt': None, 'Negative prompt': None, 'Template': 'seed: packet', 'Steps': 20})

    def test_legacy_fields_before_steps_line(self):
        for body in ('cat\nnegative prompt: blurry', 'cat Negative prompt: blurry'):
            with self.subTest(body=body):
                parsed = infotext.parse(f'{body}\nSteps: 20')
                self.assertEqual(parsed, {'Prompt': 'cat', 'Negative prompt': 'blurry', 'Steps': 20})
        parsed = infotext.parse('cat\nSeed: 7,\nSteps: 20')
        self.assertEqual(parsed, {'Prompt': 'cat', 'Negative prompt': None, 'Seed': 7, 'Steps': 20})

    def test_missing_negative_header(self):
        prompt = 'a box marked template:blue\nsize: large'
        for suffix, template in (('', None), ('\nTemplate: seed: packet', 'seed: packet')):
            with self.subTest(suffix=suffix):
                parsed = infotext.parse(f'{prompt}{suffix}\nSteps: 20')
                self.assertEqual((parsed.get('Prompt'), parsed.get('Negative prompt'), parsed.get('Template'), parsed.get('Steps')), (prompt, None, template, 20))

    def test_plain_and_single_line_legacy(self):
        for separator in ('\n', ' ', ', '):
            with self.subTest(separator=separator):
                parsed = infotext.parse(separator.join(('a cat on a mat', 'Negative prompt: blurry', PARAMETERS)))
                self.assertEqual(parsed, {
                    'Prompt': 'a cat on a mat', 'Negative prompt': 'blurry',
                    'Steps': 20, 'Size': '512x512', 'Size-1': 512, 'Size-2': 512, 'Seed': 1234, 'CFG scale': 6.0,
                })

    def test_style_extra_keeps_leading_key_in_prompt(self):
        # styles.apply_styles_to_extra re-parses the leaked prompt to recover a leading key such as Model
        parsed = infotext.parse('Model: first, Steps: 30, MODEL: second')
        self.assertEqual(parsed, {'Prompt': 'Model: first', 'Negative prompt': None, 'Steps': 30, 'MODEL': 'second'})

    @staticmethod
    def parse_written_infotext(prompt, negative, *, template='', negative_template='', comments=None):
        from modules import processing, processing_info  # pylint: disable=import-outside-toplevel

        p = processing.StableDiffusionProcessing(prompt=prompt, negative_prompt=negative, seed=1234, sampler_name='Default')
        p.all_templates = [template]
        p.all_negative_templates = [negative_template]
        model = SimpleNamespace(sd_checkpoint_info=None)
        shared = SimpleNamespace(sd_model=model, opts=processing_info.shared.opts)
        with patch.multiple(processing_info, shared=shared, args={}, infotext=''):
            written = processing.create_infotext(p, comments=comments)
        return infotext.parse(written)

    def test_fully_quoted_prompts_round_trip(self):
        prompt = '"a cat"'
        negative = '"blurry"'
        comment = '"draft", label: blue'
        parsed = self.parse_written_infotext(prompt, negative, comments=[comment])
        self.assertEqual(parsed['Comment'], comment)
        for field, text in (('Prompt', prompt), ('Negative prompt', negative)):
            with self.subTest(field=field):
                self.assertEqual(parsed[field], text)

    def test_prompt_punctuation_round_trip(self):
        prompt = 'first line \\\nsecond line,'
        negative = ', blurry edges,'
        parsed = self.parse_written_infotext(prompt, negative, template=prompt, negative_template=negative)
        self.assertEqual((parsed['Prompt'], parsed['Negative prompt']), (prompt, negative))
        self.assertNotIn('Template', parsed)
        self.assertNotIn('Negative template', parsed)

    def test_parameter_like_prompt_fields_stay_text(self):
        parsed = infotext.parse(f'1234\nNegative prompt: False\nTemplate: 640x480\nNegative template: 0.5\n{PARAMETERS}')
        self.assertEqual((parsed['Steps'], parsed['Seed'], parsed['Size-1'], parsed['Size-2']), (20, 1234, 512, 512))
        for field, text in (('Prompt', '1234'), ('Negative prompt', 'False'), ('Template', '640x480'), ('Negative template', '0.5')):
            with self.subTest(field=field):
                self.assertEqual(parsed[field], text)
                self.assertNotIn(f'{field}-1', parsed)
                self.assertNotIn(f'{field}-2', parsed)

    def test_prompt_and_template_parameter_precedence(self):
        parsed = infotext.parse('"a poster"\nNegative prompt: blurry\nSteps: 20, Prompt: 640x480, Template: "draft, revision two"')
        self.assertEqual(parsed, {'Prompt': '"a poster"', 'Negative prompt': 'blurry', 'Steps': 20, 'Template': 'draft, revision two'})
