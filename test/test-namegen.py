#!/usr/bin/env python
"""
Offline unit tests for output path sanitizing in modules.image.namegen.

``FilenameGenerator.sanitize`` translates characters Windows rejects and strips trailing
``. , _`` and spaces from each path component. A configured output folder passed as ``base``
is kept as given, so a folder named ``out_`` or ``#1`` receives the saves instead of a sibling.

Covers:

- the base folder kept byte for byte, the generated path below it still sanitized
- ``..``, trailing dots, ``:`` and reserved names in generated components
- calls without a base, and paths outside the base, sanitized whole
- ``save_image`` writing into a configured folder whose name ends in ``_``
- PNGs written to the generated directory even when fitting changes the directory name
- PNG component limits for long prompts, sequence expansion, collisions and grid sidecars
- device aliases rewritten in complete image names and expanded directories
- truncation warnings for generated directories and image names
- generated names carrying no ``:``, so a pattern starting with a letter and a colon cannot become a Windows drive
- tokens with ``<argument>`` forms, ``[datetime<format><zone>]`` and ``[hasprompt<a|default>]``

No running server required.

Usage:
    python test/test-namegen.py
"""

import os
import re
import sys
import datetime as dt
import shutil
import tempfile
from types import SimpleNamespace
from unittest.mock import call, patch

script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, script_dir)
os.chdir(script_dir)

os.environ['SD_INSTALL_QUIET'] = '1'

# Bootstrap cmd_args before any module that pulls in shared.py.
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

from PIL import Image                                                # pylint: disable=wrong-import-position
import numpy as np                                                   # pylint: disable=wrong-import-position
from modules import shared                                           # pylint: disable=wrong-import-position
from modules.errors import log                                       # pylint: disable=wrong-import-position
from modules.image import namegen as namegen_module                   # pylint: disable=wrong-import-position
from modules.image.namegen import FilenameGenerator                  # pylint: disable=wrong-import-position


results: dict[str, dict] = {}
work_dir = tempfile.mkdtemp(prefix='sdnext-namegen-')
namegen = FilenameGenerator()


def category(name: str):
    if name not in results:
        results[name] = {'passed': 0, 'failed': 0, 'tests': []}
    return name


def record(cat: str, passed: bool, name: str, detail: str = ''):
    status = 'PASS' if passed else 'FAIL'
    results[cat]['passed' if passed else 'failed'] += 1
    results[cat]['tests'].append((status, name))
    msg = f'  {status}: {name}'
    if detail:
        msg += f' ({detail})'
    if passed:
        log.info(msg, extra={'markup': False}) # details quote [token] patterns, which the console would take for markup
    else:
        log.error(msg, extra={'markup': False})


def run_test(cat: str, fn):
    name = fn.__name__
    try:
        ok = fn()
        if ok is False:
            record(cat, False, name)
        else:
            record(cat, True, name)
    except AssertionError as e:
        record(cat, False, name, str(e))
    except Exception as e:  # pylint: disable=broad-except
        record(cat, False, name, f'exception: {e}')


def stub_p():
    """What FilenameGenerator reads from a processing object for the tokens these tests use."""
    return SimpleNamespace(all_seeds=[1234], seed=1234, all_prompts=['a cat'], prompt='a cat', width=64, height=64)


def components(path: str) -> list[str]:
    return path.replace('\\', '/').split('/')


def component_limit(folder):
    return os.statvfs(folder).f_namemax if hasattr(os, 'statvfs') else 255


# ============================================================
# sanitize
# ============================================================

def test_base_kept_as_given():
    for folder in ['out_', 'out.', 'run #1', 'cost $5', '\uff4f\uff55\uff54']: # trailing strip, translated chars, NFKC
        base = os.path.join(work_dir, folder)
        result = namegen.sanitize(os.path.join(base, 'a#b', 'c.png'), base=base)
        assert result == os.path.join(base, 'a_b', 'c.png'), f'base="{base}" result="{result}"'


def test_generated_part_sanitized():
    base = os.path.join(work_dir, 'out_')
    generated = os.sep.join(['cat.', '..', 'a:b', 'CON', 'x.png']) # os.path.join reads 'a:' as a drive on Windows and drops the base
    result = namegen.sanitize(base + os.sep + generated, base=base)
    parts = components(result[len(base) + 1:])
    assert parts == ['cat', 'a_b', '_', 'x.png'], f'generated parts {parts}'


def test_without_base_unchanged():
    assert namegen.sanitize(os.path.join('dir_', 'a#b.png')) == os.path.join('dir', 'a_b.png')


def test_path_outside_base_sanitized_whole():
    base = os.path.join(work_dir, 'out_')
    other = os.path.join(work_dir, 'other_', 'a.png')
    assert namegen.sanitize(other, base=base) == namegen.sanitize(other)


# ============================================================
# save_image
# ============================================================

def save_prompt_png(folder, pattern, prompt, *, numbered=False):
    from modules.image.save import save_image
    with patch.dict(shared.opts.data, save_to_dirs=False, save_images_add_number=numbered, samples_filename_pattern=pattern):
        filename, _txt, _exif = save_image(Image.new('RGB', (8, 8)), path=folder, extension='png', prompt=prompt)
    return filename


def test_ascii_prompt_png_component_limit():
    folder = os.path.join(work_dir, 'ascii')
    limit = component_limit(work_dir)
    prompt = ' '.join(['word'] * 60)
    expected = prompt[:limit - len('.png')].rstrip() + '.png'
    filename = save_prompt_png(folder, '[prompt]', prompt)
    name = os.path.basename(filename)
    assert name == expected, f'ASCII PNG basename length {len(name)}, expected {len(expected)}'
    with Image.open(filename) as saved:
        assert saved.format == 'PNG' and saved.size == (8, 8)


def test_multibyte_prompt_words_png_component_limit():
    folder = os.path.join(work_dir, 'multibyte')
    with patch.object(type(shared), 'sd_loaded', False):
        control = save_prompt_png(folder, shared.opts.data_labels['samples_filename_pattern'].default, '\u732b' * 104)
    assert re.fullmatch(r'\d{5}-\d{4}-\d{2}-\d{2}\.png', os.path.basename(control)), f'default pattern output "{control}"'
    assert os.path.isfile(control), f'missing "{control}"'

    limit = component_limit(folder)
    for char, count in (('\u732b', 104), ('\U0001f431', 150)):
        filename = save_prompt_png(folder, '[seq]-[prompt_words]', char * count)
        name = os.path.basename(filename)
        units = len(char.encode('utf-16-le')) // 2 if os.name == 'nt' else len(os.fsencode(char))
        words = char * min(count, (limit - len('00000-.png')) // units)
        assert re.fullmatch(r'\d{5}-' + words + r'\.png', name), 'multibyte PNG basename did not fit the component budget'
        assert os.path.isfile(filename), f'missing "{filename}"'


def test_collision_keeps_component_budget():
    from modules.image.save import save_image
    folder = os.path.join(work_dir, 'collision_', 'nested')
    os.makedirs(folder)
    stem = 'x' * (component_limit(folder) - len('.png'))
    Image.new('RGB', (8, 8)).save(os.path.join(folder, stem + '.png'))
    with patch.dict(shared.opts.data, save_to_dirs=False, save_images_add_number=False):
        for counter in range(1, 11):
            suffix = f'-{counter}'
            filename, _txt, _exif = save_image(Image.new('RGB', (8, 8)), path=folder, forced_filename=stem, extension='png')
            expected = os.path.join(folder, stem[:-len(suffix)] + suffix + '.png')
            assert filename == expected, f'collision {suffix} did not keep the folder and available stem'
            assert os.path.isfile(filename), f'missing "{filename}"'


def test_existing_folder_is_reused_not_suffixed():
    """Collision detection applies to image files only; an existing output folder is reused, never given a -N suffix."""
    from modules.image.save import save_image
    folder = os.path.join(work_dir, 'reuse-folder')
    day = os.path.join(folder, '2026-12-24')
    os.makedirs(day)
    Image.new('RGB', (8, 8)).save(os.path.join(day, '00001-2026-12-24.png'))
    with patch.dict(shared.opts.data, save_to_dirs=True, directories_filename_pattern='[date]',
                    samples_filename_pattern='[seq]-[date]', save_images_add_number=True, save_txt=False):
        for seed in (1001, 1002):
            filename, _txt, _exif = save_image(Image.new('RGB', (8, 8)), path=folder, seed=seed, prompt='a cat', extension='png')
        folders = sorted(entry for entry in os.listdir(folder) if os.path.isdir(os.path.join(folder, entry)))
    assert folders == ['2026-12-24'], f'an existing folder was split into {folders}'
    assert os.path.isfile(filename), f'missing "{filename}"'


def test_numbered_grid_collision_keeps_suffix_and_sidecar():
    from modules.image.save import save_image
    folder = os.path.join(work_dir, 'numbered-grid')
    os.mkdir(folder)
    limit = component_limit(folder)
    stem = 'x' * (limit - len('-1.png'))
    original = os.path.join(folder, stem + '.png')
    Image.new('RGB', (8, 8), 'red').save(original)
    info = 'grid parameters'
    with patch.dict(shared.opts.data, save_to_dirs=False, save_images_add_number=True, save_txt=True, image_metadata=True, save_log_fn=''):
        for prefix in ('00002-', '00003-'):
            with patch.object(namegen_module, 'seq', 1): # the second save must skip the first numbered file
                filename, sidecar, _exif = save_image(Image.new('RGB', (8, 8)), path=folder, forced_filename=stem, extension='png', grid=True, info=info)
            expected = prefix + stem[:limit - len(prefix + '-1.png')] + '-1'
            assert os.path.basename(filename) == expected + '.png', 'numbered PNG did not keep the available stem with its sequence, collision suffix and extension'
            with Image.open(filename) as saved:
                assert saved.format == 'PNG'
            assert sidecar == os.path.join(folder, expected + '.txt'), 'sidecar did not use the final grid stem'
            with open(sidecar, encoding='utf-8') as saved_info:
                assert saved_info.read() == info + '\n'
    with Image.open(original) as saved:
        assert saved.getpixel((0, 0)) == (255, 0, 0), 'the original collision file changed'


def test_save_image_into_folder_ending_in_underscore():
    from modules.image.save import save_image
    folder = os.path.join(work_dir, 'save_')
    previous = shared.opts.data.get('save_to_dirs', None)
    shared.opts.data['save_to_dirs'] = False
    try:
        filename, _txt, _exif = save_image(Image.new('RGB', (8, 8)), path=folder, forced_filename='probe', extension='png')
    finally:
        shared.opts.data['save_to_dirs'] = previous
    assert os.path.dirname(filename) == folder, f'saved to "{filename}", configured "{folder}"'
    assert os.path.isfile(filename), f'missing "{filename}"'


def test_save_image_sanitizes_generated_dir():
    from modules.image.save import save_image
    folder = os.path.join(work_dir, 'dirs_')
    filename, _txt, _exif = save_image(Image.new('RGB', (8, 8)), path=folder, forced_filename='probe', extension='png', save_to_dirs='cat.')
    assert os.path.dirname(filename) == os.path.join(folder, 'cat'), f'saved to "{filename}"'
    assert os.path.isfile(filename), f'missing "{filename}"'


def test_save_image_empty_prompt_words():
    folder = os.path.join(work_dir, 'empty-words')
    with patch.object(namegen_module, 'seq', 0):
        numbered = save_prompt_png(folder, '[prompt_words]', '!!!', numbered=True)
    assert numbered == os.path.join(folder, '00001.png') and os.path.isfile(numbered)
    filename = save_prompt_png(folder, '[prompt_words]', '!!!')
    assert filename == os.path.join(folder, '.png')
    with Image.open(filename) as saved:
        assert saved.format == 'PNG'


def test_save_image_fits_expanded_directory():
    from modules.image.save import save_image
    folder = os.path.join(work_dir, 'sequence-dir')
    limit = component_limit(work_dir)
    pattern = 'x' * (limit - len('[seq]')) + '[seq]'
    prefix = 'x' * (limit - len('100000'))
    for number in ('100000', '100001'):
        with patch.object(namegen_module, 'seq', 99999), patch.dict(shared.opts.data, save_images_add_number=False, save_to_dirs=True, directories_filename_pattern=pattern):
            filename, _txt, _exif = save_image(Image.new('RGB', (8, 8)), path=folder, forced_filename='sample', extension='png')
        assert filename == os.path.join(folder, prefix + number, 'sample.png')
        assert os.path.isfile(filename), f'missing "{filename}"'
    assert sorted(os.listdir(folder)) == [prefix + '100000', prefix + '100001']


def test_save_image_truncation_avoids_reserved_basename():
    from modules.image.save import save_image
    limit = component_limit(work_dir)
    folder = os.path.join(work_dir, 'reserved')
    prefix = 'x' * (limit - 3)
    directory = os.path.join(prefix + '    y', 'CON' + '-' * (limit - 3) + 'x')
    stem = 'nUl  ' + '_' * (limit - len('nUl  ')) + 'x'
    with patch.object(namegen_module.log, 'warning') as warning, patch.dict(shared.opts.data, save_to_dirs=False, save_images_add_number=False):
        save_image(Image.new('RGB', (8, 8)), path=folder, forced_filename='sample', extension='png')
        warning.assert_not_called()
        filename, _txt, _exif = save_image(Image.new('RGB', (8, 8)), path=folder, forced_filename=stem, extension='png', save_to_dirs=directory)
    assert filename == os.path.join(folder, prefix + '  y', '_', '_.png')
    assert os.path.isfile(filename), f'missing "{filename}"'
    unit = 2 if os.name == 'nt' else 1
    assert [call.args[0] for call in warning.call_args_list] == [
        f'Filename truncated: directory="_" bytes={unit}',
        f'Filename truncated: name="_.png" bytes={5 * unit}',
    ]


def test_save_image_truncation_avoids_device_directory():
    from modules.image.save import save_image
    folder = os.path.join(work_dir, 'reserved-device-dir')
    pattern = 'COM2' + '-' * (component_limit(work_dir) - len('COM2')) + 'x'
    with patch.dict(shared.opts.data, save_to_dirs=True, save_images_add_number=False, directories_filename_pattern=pattern):
        filename, _txt, _exif = save_image(Image.new('RGB', (8, 8)), path=folder, forced_filename='sample', extension='png')
    assert filename == os.path.join(folder, '_', 'sample.png'), 'COM2 directory did not become _ after fitting'
    with Image.open(filename) as saved:
        assert saved.format == 'PNG'


def test_save_image_truncation_avoids_device_stem():
    folder = os.path.join(work_dir, 'reserved-device-stem')
    prompt = 'COM2' + '-' * (component_limit(work_dir) - len('COM2')) + 'x'
    filename = save_prompt_png(folder, '[prompt]', prompt)
    assert filename == os.path.join(folder, '_.png'), 'COM2 stem did not become _ after fitting'
    with Image.open(filename) as saved:
        assert saved.format == 'PNG'


def test_save_image_expanded_null_directory_beside_file():
    from modules.image.save import save_image
    folder = os.path.join(work_dir, 'null-blocker')
    os.mkdir(folder)
    blocker = os.path.join(folder, '_')
    with open(blocker, 'w', encoding='utf-8') as file:
        file.write('existing file')
    with patch.object(namegen_module, 'seq', 0), patch.dict(shared.opts.data, save_to_dirs=True, save_images_add_number=False, directories_filename_pattern='NULL.[seq]'):
        filename, _txt, _exif = save_image(Image.new('RGB', (8, 8)), path=folder, forced_filename='sample', extension='png')
    assert filename == os.path.join(folder, '_L.00001', 'sample.png'), 'expanded NULL directory lost its matching alias replacement or sequence'
    with Image.open(filename) as saved:
        assert saved.format == 'PNG'
    with open(blocker, encoding='utf-8') as file:
        assert file.read() == 'existing file'


def test_save_image_expanded_null_directories_keep_distinct_sidecars():
    from modules.image.save import save_image
    folder = os.path.join(work_dir, 'null-sidecars')
    with patch.object(namegen_module, 'seq', 0), patch.dict(shared.opts.data, save_to_dirs=True, save_images_add_number=False, directories_filename_pattern='NULL.[seq]',
                                                           save_txt=True, image_metadata=True, save_log_fn=''):
        jpg, jpg_txt, _exif = save_image(Image.new('RGB', (8, 8)), path=folder, forced_filename='sample', extension='jpg', info='JPEG metadata')
        png, png_txt, _exif = save_image(Image.new('RGB', (8, 8)), path=folder, forced_filename='sample', extension='png', info='PNG metadata')
    assert jpg_txt != png_txt, 'expanded directories shared a sidecar'
    for filename, sidecar, directory, extension, format_name in ((jpg, jpg_txt, '_L.00001', 'jpg', 'JPEG'), (png, png_txt, '_L.00002', 'png', 'PNG')):
        assert filename == os.path.join(folder, directory, f'sample.{extension}'), 'expanded image directory did not retain its sequence'
        assert sidecar == os.path.join(folder, directory, 'sample.txt')
        with Image.open(filename) as saved:
            assert saved.format == format_name
        with open(sidecar, encoding='utf-8') as saved_info:
            assert saved_info.read() == f'{format_name} metadata\n'


def check_shared_sidecar(jpg_stem, png_stem, saved_stem):
    from modules.image import save as image_save
    folder = os.path.join(work_dir, f'shared-sidecar-{jpg_stem}')
    with patch.dict(shared.opts.data, save_to_dirs=False, save_images_add_number=False, save_txt=True, image_metadata=True, save_log_fn=''), patch.object(image_save, 'log') as writer_log:
        jpg, jpg_txt, _exif = image_save.save_image(Image.new('RGB', (8, 8)), path=folder, forced_filename=jpg_stem, extension='jpg', info='JPEG metadata')
        with open(jpg_txt, encoding='utf-8') as saved_info:
            first_text = saved_info.read()
        png, png_txt, _exif = image_save.save_image(Image.new('RGB', (8, 8)), path=folder, forced_filename=png_stem, extension='png', info='PNG metadata')
    with open(jpg_txt, encoding='utf-8') as saved_info:
        final_text = saved_info.read()
    with Image.open(jpg) as first, Image.open(png) as second:
        formats = first.format, second.format
    sidecar = os.path.join(folder, saved_stem + '.txt')
    observed = {
        'images': (jpg, png),
        'formats': formats,
        'sidecars': (jpg_txt, png_txt),
        'text': (first_text, final_text),
        'warnings': writer_log.warning.call_args_list,
        'text_logs': [entry.args[0] for entry in writer_log.info.call_args_list if entry.args[0].startswith('Save: text=')],
    }
    expected = {
        'images': (os.path.join(folder, saved_stem + '.jpg'), os.path.join(folder, saved_stem + '.png')),
        'formats': ('JPEG', 'PNG'),
        'sidecars': (sidecar, sidecar),
        'text': ('JPEG metadata\n', 'JPEG metadata\n'),
        'warnings': [call(f'Save: text="{sidecar}" already exists, skipping write')],
        'text_logs': [f'Save: text="{sidecar}" len={len("JPEG metadata")}'],
    }
    assert observed == expected, f'shared sidecar did not keep the first metadata with one warning and both images saved. Observed {observed!r}'


def test_save_image_keeps_sidecar_for_dotted_devices():
    check_shared_sidecar('COM2.copy', 'LPT9.copy', '_.copy')


def test_save_image_keeps_sidecar_for_dotted_null():
    check_shared_sidecar('NULL.copy', '_L.copy', '_L.copy')


def test_save_image_writes_new_sidecar():
    from modules.image import save as image_save
    folder = os.path.join(work_dir, 'new-sidecar')
    with patch.dict(shared.opts.data, save_to_dirs=False, save_images_add_number=False, save_txt=True, image_metadata=True, save_log_fn=''), patch.object(image_save, 'log') as writer_log:
        filename, sidecar, _exif = image_save.save_image(Image.new('RGB', (8, 8)), path=folder, forced_filename='sample', extension='png', info='plain metadata')
    with open(sidecar, encoding='utf-8') as saved_info:
        text = saved_info.read()
    observed = (filename, sidecar, text, writer_log.warning.call_args_list)
    expected = (os.path.join(folder, 'sample.png'), os.path.join(folder, 'sample.txt'), 'plain metadata\n', [])
    assert observed == expected, f'new sidecar was not written with its own metadata. Observed {observed!r}'


def test_save_image_device_stem_keeps_full_sequence_directory():
    from modules.image.save import save_image
    folder = os.path.join(work_dir, 'full-sequence-dir')
    count = component_limit(work_dir) // len('00001')
    with patch.object(namegen_module, 'seq', 0), patch.dict(shared.opts.data, save_to_dirs=True, save_images_add_number=False, directories_filename_pattern='[seq]' * count):
        filename, _txt, _exif = save_image(Image.new('RGB', (8, 8)), path=folder, forced_filename='COM2', extension='png')
    assert filename == os.path.join(folder, '00001' * count, '_.png'), 'device stem did not stay inside the expanded directory'
    with Image.open(filename) as saved:
        assert saved.format == 'PNG'


def test_save_image_collision_suffix_makes_device_stem_legal():
    from modules.image.save import save_image
    folder = os.path.join(work_dir, 'device-collision')
    os.mkdir(folder)
    stem = 'COM2' + '-' * (component_limit(folder) - len('COM2xy.png')) + 'xy'
    original = os.path.join(folder, stem + '.png')
    Image.new('RGB', (8, 8), 'red').save(original)
    with patch.dict(shared.opts.data, save_to_dirs=False, save_images_add_number=False):
        filename, _txt, _exif = save_image(Image.new('RGB', (8, 8)), path=folder, forced_filename=stem, extension='png')
    assert filename == os.path.join(folder, 'COM2-1.png'), 'the collision suffix did not preserve the legal COM2-1 stem'
    with Image.open(filename) as saved:
        assert saved.format == 'PNG'
    with Image.open(original) as saved:
        assert saved.getpixel((0, 0)) == (255, 0, 0), 'the original collision file changed'


# ============================================================
# apply
# ============================================================

def test_generated_names_carry_no_colon():
    """Literal pattern text and token values both reach the name; a letter and a colon at the start of a component is a drive on Windows."""
    generator = FilenameGenerator(stub_p(), seed=1234, prompt='a cat', image=None)
    names = {pattern: generator.apply(pattern) for pattern in ('a: [seed]', 'x:[seed]/b:y', '[seed]-c:')}
    colons = {pattern: name for pattern, name in names.items() if ':' in name}
    assert not colons, f'names with a colon: {colons}'
    assert names['a: [seed]'] == 'a_ 1234', f"literal text changed beyond the colon: {names['a: [seed]']!r}"


def test_tokens_with_arguments():
    generator = FilenameGenerator(stub_p(), seed=1234, prompt='a cat on a mat', image=None)
    year = str(dt.datetime.now().year)
    names = {pattern: generator.apply(pattern) for pattern in ('[datetime<%Y>]', '[datetime<%H:%M><UTC>]', '[hasprompt<cat><dog|nodog>]', '[nosuch<x>]')}
    assert names['[datetime<%Y>]'] == year, f'datetime with a format: {names}'
    assert re.fullmatch(r'\d\d_\d\d', names['[datetime<%H:%M><UTC>]']), f'datetime with a format and zone: {names}'
    assert names['[hasprompt<cat><dog|nodog>]'] == 'catnodog', f'hasprompt: {names}'
    assert names['[nosuch<x>]'] == '[nosuch<x>]', f'unknown token not kept: {names}'


def test_numpy_image_dimensions():
    image = np.zeros((12, 20, 3), dtype=np.uint8)
    generator = FilenameGenerator(image=image)
    filename = generator.apply('[width]x[height]')
    assert filename == '20x12', f'numpy image dimensions were not read: {filename}'


def test_save_image_pattern_with_drive_letter():
    """On Windows a folder or file pattern starting with a letter and a colon dropped the output folder and saved relative to that drive; the file must land below the configured folder."""
    from modules.image.save import save_image
    folder = os.path.join(work_dir, 'drive')
    keys = ('save_to_dirs', 'directories_filename_pattern', 'samples_filename_pattern')
    previous = {k: shared.opts.data.get(k, None) for k in keys}
    shared.opts.data.update({'save_to_dirs': True, 'directories_filename_pattern': 'a: [seed]', 'samples_filename_pattern': 'b: [seed]'})
    try:
        filename, _txt, _exif = save_image(Image.new('RGB', (8, 8)), path=folder, seed=1234, prompt='a cat', extension='png')
    finally:
        shared.opts.data.update(previous)
    assert os.path.commonpath([os.path.abspath(filename), os.path.abspath(folder)]) == os.path.abspath(folder), f'saved to "{filename}", configured "{folder}"'
    assert os.path.isfile(filename), f'missing "{filename}"'


def run_all():
    log.warning('=== Output path sanitize ===')
    cat = category('sanitize')
    for fn in [
        test_base_kept_as_given,
        test_generated_part_sanitized,
        test_without_base_unchanged,
        test_path_outside_base_sanitized_whole,
    ]:
        run_test(cat, fn)
    cat = category('apply')
    run_test(cat, test_generated_names_carry_no_colon)
    run_test(cat, test_tokens_with_arguments)
    run_test(cat, test_numpy_image_dimensions)
    cat = category('save')
    for fn in [
        test_ascii_prompt_png_component_limit,
        test_multibyte_prompt_words_png_component_limit,
        test_collision_keeps_component_budget,
        test_existing_folder_is_reused_not_suffixed,
        test_numbered_grid_collision_keeps_suffix_and_sidecar,
        test_save_image_into_folder_ending_in_underscore,
        test_save_image_sanitizes_generated_dir,
        test_save_image_empty_prompt_words,
        test_save_image_fits_expanded_directory,
        test_save_image_truncation_avoids_reserved_basename,
        test_save_image_truncation_avoids_device_directory,
        test_save_image_truncation_avoids_device_stem,
        test_save_image_expanded_null_directory_beside_file,
        test_save_image_expanded_null_directories_keep_distinct_sidecars,
        test_save_image_keeps_sidecar_for_dotted_devices,
        test_save_image_keeps_sidecar_for_dotted_null,
        test_save_image_writes_new_sidecar,
        test_save_image_device_stem_keeps_full_sequence_directory,
        test_save_image_collision_suffix_makes_device_stem_legal,
        test_save_image_pattern_with_drive_letter,
    ]:
        run_test(cat, fn)

    log.warning('=== Results ===')
    total_passed = 0
    total_failed = 0
    for cat_name, info in results.items():
        ok = info['failed'] == 0
        status = 'PASS' if ok else 'FAIL'
        log.info(f"  {cat_name}: {info['passed']} passed, {info['failed']} failed [{status}]")
        total_passed += info['passed']
        total_failed += info['failed']
    log.warning(f'Total: {total_passed} passed, {total_failed} failed')
    return total_failed == 0


if __name__ == '__main__':
    import time
    t0 = time.time()
    try:
        ok = run_all()
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    log.warning(f'Total time: {time.time() - t0:.2f}s')
    sys.exit(0 if ok else 1)
