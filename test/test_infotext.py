"""Tests for prompt boundaries in saved generation metadata."""

import unittest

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
        for separator in ('\n', ' '):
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
