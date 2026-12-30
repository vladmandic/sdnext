#!/usr/bin/env python
"""
Offline tests for curly-brace choices and literal brackets in prompts.

A structured JSON caption keeps its braces, including when extra-network tags
follow it; a choice list still resolves to one of its options.

No running server required.

Usage:
    python test/test-prompt-curly-braces.py
"""

import os
import sys
import time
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

from modules.errors import log  # pylint: disable=wrong-import-position
from modules import shared, prompt_parser  # pylint: disable=wrong-import-position
from modules import styles  # pylint: disable=wrong-import-position

CAPTION = '{"short_description":"A red fox.","objects":[{"description":"a red fox","location":"center foreground"}],"lighting":{"conditions":"soft light","direction":"low"}}'


def test_json_caption_untouched():
    assert styles.apply_curly_braces_to_prompt(CAPTION, seed=1) == CAPTION


def test_json_caption_with_network_tag_untouched():
    prompt = f'{CAPTION} <lora:anime:0.7>'
    assert styles.apply_curly_braces_to_prompt(prompt, seed=1) == prompt


def test_json_caption_with_comma_and_two_tags_untouched():
    prompt = f'{CAPTION}, <lora:anime:0.7> <lora:detail:0.3>'
    assert styles.apply_curly_braces_to_prompt(prompt, seed=1) == prompt


def test_choice_list_resolves():
    out = styles.apply_curly_braces_to_prompt('woman with {red|blue} dress <lora:x:1.0>', seed=1)
    assert out in ('woman with red dress <lora:x:1.0>', 'woman with blue dress <lora:x:1.0>'), out


def test_choice_keeps_text_after_colon():
    options = ('poster, title: summer sale', 'poster, title: winter sale')
    seen = {styles.apply_curly_braces_to_prompt('poster, {title: summer sale|title: winter sale}', seed=seed) for seed in range(1, 21)}
    assert seen == set(options), seen
    out = styles.apply_curly_braces_to_prompt('{subject: a woman, background: a beach}', seed=1)
    assert out == 'subject: a woman, background: a beach', out


def test_choice_weight_is_not_part_of_the_text():
    for prompt in ('woman with {blonde:0.6|red:0} hair', 'woman with {blonde:8:|red:0} hair', 'woman with {blonde: 2 |red:0:} hair'):
        out = styles.apply_curly_braces_to_prompt(prompt, seed=1)
        assert out == 'woman with blonde hair', (prompt, out)


def test_text_before_json_is_not_a_caption():
    out = styles.apply_curly_braces_to_prompt('photo of {"a":1} <lora:x:1.0>', seed=1)
    assert '{' not in out and '}' not in out, out


def assert_native_attention(prompt, expected):
    with patch.dict(shared.opts.data, {'prompt_attention': 'native'}):
        actual = prompt_parser.parse_prompt_attention(prompt)
    assert actual == expected, (prompt, actual)


def test_native_literal_parentheses_keep_comma():
    assert_native_attention(r'\(x\), y', [['(x), y', 1.0]])


def test_native_literal_parentheses_keep_space():
    assert_native_attention(r'price \(5\) dollars', [['price (5) dollars', 1.0]])
    assert_native_attention(r'foo\(bar\)baz', [['foo(bar)baz', 1.0]])


def test_native_literal_square_brackets_keep_spaces():
    assert_native_attention(r'a cat, \[x\] and y', [['a cat, [x] and y', 1.0]])


def test_native_empty_fragments_near_literal_brackets():
    assert_native_attention(r'\,\(x\)', [['(x)', 1.0]])
    assert_native_attention(r'cat(\(\):2)\: \ dog', [['cat', 1.0], [':', 2.0], ['dog', 1.0]])


def test_native_literal_brackets_touching_unit_weight():
    assert_native_attention(r'(cat:1)\(dog\)', [['cat (dog)', 1.0]])
    assert_native_attention(r'(cat:1) \(dog\)', [['cat (dog)', 1.0]])
    assert_native_attention(r'(cat:1), \(dog\)', [['cat, (dog)', 1.0]])
    assert_native_attention(r'(cat:1), \ \(dog\)', [['cat, (dog)', 1.0]])
    assert_native_attention(r'(\(cat\):1), dog', [['(cat), dog', 1.0]])


def test_native_literal_brackets_in_adjacent_weighted_groups():
    assert_native_attention(r'(cat)(\(dog\))', [['cat (dog)', 1.1]])


def test_native_literal_brackets_after_escaped_space():
    assert_native_attention(r'cat \ \(dog\)', [['cat (dog)', 1.0]])


def test_native_literal_brackets_at_negative_weight_before_break():
    assert_native_attention(r'cat(\(\):-1) BREAK dog', [['cat', 1.0], ['BREAK', -1], ['dog', 1.0]])
    assert_native_attention(r'(\(x\):-1) BREAK (dog:-1)', [['(x)', -1.0], ['BREAK', -1], ['dog', -1.0]])


def test_native_joins_without_escaped_brackets():
    assert_native_attention('(cat)(dog)', [['cat dog', 1.1]])
    assert_native_attention('one BREAK two', [['one', 1.0], ['BREAK', -1], ['two', 1.0]])


def test_native_break_touching_literal_brackets():
    assert_native_attention(r'one BREAK\(x\)', [['one', 1.0], ['BREAK', -1], ['(x)', 1.0]])
    assert_native_attention(r'(cat:-1) BREAK (\(x\):-1)', [['cat', -1.0], ['BREAK', -1], ['(x)', -1.0]])


def test_native_empty_fragment_after_break_next_to_literal_brackets():
    assert_native_attention(r'\(x\) BREAK ( \ dog:-1)', [['(x)', 1.0], ['BREAK', -1], ['dog', -1.0]])


def test_native_literal_brackets_preserve_distant_colon_join():
    assert_native_attention(r'photo:blue sky\(dusk\)', [['photo blue sky(dusk)', 1.0]])


def test_native_empty_pair_keeps_colon_after_break():
    assert_native_attention(r'cat BREAK ( \(\):1)\: dog', [['cat', 1.0], ['BREAK', -1], [':dog', 1.0]])


def test_native_empty_pair_preserves_break_before_negative_weight():
    assert_native_attention(r'cat(\(\)) BREAK (dog:-1)', [['cat', 1.0], ['BREAK', -1], ['dog', -1.0]])


def test_native_empty_pair_keeps_comma():
    assert_native_attention(r'cat(\(\):1), dog', [['cat, dog', 1.0]])


def run_tests():
    t0 = time.time()
    passed, failed = 0, 0
    for fn in [
        test_json_caption_untouched,
        test_json_caption_with_network_tag_untouched,
        test_json_caption_with_comma_and_two_tags_untouched,
        test_choice_list_resolves,
        test_choice_keeps_text_after_colon,
        test_choice_weight_is_not_part_of_the_text,
        test_text_before_json_is_not_a_caption,
        test_native_literal_parentheses_keep_comma,
        test_native_literal_parentheses_keep_space,
        test_native_literal_square_brackets_keep_spaces,
        test_native_empty_fragments_near_literal_brackets,
        test_native_literal_brackets_touching_unit_weight,
        test_native_literal_brackets_in_adjacent_weighted_groups,
        test_native_literal_brackets_after_escaped_space,
        test_native_literal_brackets_at_negative_weight_before_break,
        test_native_joins_without_escaped_brackets,
        test_native_break_touching_literal_brackets,
        test_native_empty_fragment_after_break_next_to_literal_brackets,
        test_native_literal_brackets_preserve_distant_colon_join,
        test_native_empty_pair_keeps_colon_after_break,
        test_native_empty_pair_preserves_break_before_negative_weight,
        test_native_empty_pair_keeps_comma,
    ]:
        try:
            fn()
            log.info(f'  PASS: {fn.__name__}')
            passed += 1
        except Exception as e:
            log.error(f'  FAIL: {fn.__name__} ({type(e).__name__}: {e})', extra={'markup': False})
            failed += 1
    log.warning(f'Total: {passed} passed, {failed} failed in {time.time() - t0:.2f}s')
    return failed == 0


if __name__ == '__main__':
    sys.exit(0 if run_tests() else 1)
