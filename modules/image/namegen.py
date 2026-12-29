import re
import os
import sys
import time
import unicodedata
import uuid
import string
import hashlib
import datetime as dt
from contextlib import suppress
from pathlib import Path
from modules import shared, errors
from modules.logger import log


debug= os.environ.get('SD_NAMEGEN_DEBUG', None) is not None
debug_log = log.trace if debug else lambda *args, **kwargs: None
re_nonletters = re.compile(r'[\s' + string.punctuation + ']+')
re_pattern = re.compile(r"(.*?)(?:\[([^\[\]]+)\]|$)")
re_pattern_arg = re.compile(r"(.*)<([^>]*)>$")
re_attention = re.compile(r'[\(*\[*](\w+)(:\d+(\.\d+))?[\)*\]*]|')
re_network = re.compile(r'\<\w+:(\w+)(:\d+(\.\d+))?\>|')
re_brackets = re.compile(r'[\([{})\]]')
re_leading_seq = re.compile(r'^(0*\d+)(?=[-_.\s]|$)')
invalid_files = ['CON', 'PRN', 'AUX', 'NUL', 'NULL', 'COM0', 'COM1', 'LPT0', 'LPT1']
# The extended list applies to complete image components after numbering and fitting.
invalid_image_components = invalid_files + [f'{device}{digit}' for device in ('COM', 'LPT') for digit in range(2, 10)]
seq = 0
NOTHING = object()


def _name_units(value):
    return len(value.encode('utf-16-le', errors='surrogatepass')) // 2 if os.name == 'nt' else len(os.fsencode(value))


def _name_limit(folder):
    if hasattr(os, 'statvfs'):
        path = Path(folder).absolute()
        for parent in (path, *path.parents):
            with suppress(OSError):
                if (limit := os.statvfs(parent).f_namemax) > 0:
                    return limit
    return 255


def _replace_reserved_word(word):
    for reserved in invalid_image_components:
        index = word.upper().find(reserved)
        if index >= 0:
            word = word.replace(word[index:index + len(reserved)], '_')
    return word


def _check_image_component(component):
    stem, dot, rest = component.partition('.')
    word = stem.rstrip()
    if word.upper() in invalid_image_components:
        return _replace_reserved_word(word) + stem[len(word):] + dot + rest
    return component


def _fit_component(value, limit, number, ending=''):
    parts = value.split('[seq]')
    name = number.join(parts) + ending
    if _name_units(name) <= limit:
        return name, False
    budget = limit - _name_units(ending) - (len(parts) - 1) * len(number)
    if budget < 0:
        raise ValueError(f'Filename: sequence or ending exceeds component limit {limit}')
    for i, part in enumerate(parts):
        part = part[:budget]
        while (size := _name_units(part)) > budget:
            part = part[:-1]
        parts[i] = part
        budget -= size
    stem = number.join(parts).rstrip('.,_ -')
    # Preserve the legacy fit before checking the complete component.
    if stem.partition('.')[0].rstrip().upper() in invalid_files or (not stem and limit > _name_units(ending)):
        stem = '_'
    return stem + ending, True


class FilenameGenerator:
    replacements = {
        'uuid': lambda self: str(uuid.uuid4()),
        # process info
        'ops': lambda self: ",".join(list(set(getattr(self.p, 'ops', [])))),
        # batch info
        'batch_number': lambda self: self.batch_number,
        'iter_number': lambda self: self.iter_number,
        'num': lambda self: NOTHING if self.p.n_iter == 1 and self.p.batch_size == 1 else self.p.iteration * self.p.batch_size + self.p.batch_index + 1,
        'generation_number': lambda self: NOTHING if self.p.n_iter == 1 and self.p.batch_size == 1 else self.p.iteration * self.p.batch_size + self.p.batch_index + 1,
        # timestamps
        'date': lambda self: dt.datetime.now().strftime('%Y-%m-%d'),
        'datetime': lambda self, *args: self.datetime(*args),  # accepts formats: [datetime], [datetime<Format>], [datetime<Format><Time Zone>]
        'timestamp': lambda self: getattr(self.p, "job_timestamp", shared.state.job_timestamp),
        'epoch': lambda self: int(time.time()),
        'job_timestamp': lambda self: getattr(self.p, "job_timestamp", shared.state.job_timestamp),
        # model info
        'model': lambda self: shared.sd_model.sd_checkpoint_info.title if shared.sd_loaded and getattr(shared.sd_model, 'sd_checkpoint_info', None) is not None else '',
        'model_shortname': lambda self: shared.sd_model.sd_checkpoint_info.model_name if shared.sd_loaded and getattr(shared.sd_model, 'sd_checkpoint_info', None) is not None else '',
        'model_name': lambda self: shared.sd_model.sd_checkpoint_info.model_name if shared.sd_loaded and getattr(shared.sd_model, 'sd_checkpoint_info', None) is not None else '',
        'model_type': lambda self: shared.sd_model_type if shared.sd_loaded else '',
        'model_hash': lambda self: shared.sd_model.sd_checkpoint_info.shorthash if shared.sd_loaded and getattr(shared.sd_model, 'sd_checkpoint_info', None) is not None else '',
        'unet': lambda self: self.unet_name(),
        'unet_name': lambda self: self.unet_name(),
        # network info
        'lora': lambda self: self.p and getattr(self.p, 'extra_generation_params', {}).get('LoRA networks', ''),
        'styles': lambda self: (self.p and ",".join([style for style in self.p.styles if not style == "None"])) or "None",
        'wildcards': lambda self: (self.p and ",".join([wc for wc in getattr(self.p, 'extra_generation_params', {}).get('Wildcards', '') if not wc == "None"])) or "None",
        # prompt info
        'hasprompt': lambda self, *args: self.hasprompt(*args),  # accepts formats:[hasprompt<prompt1|default><prompt2>..]
        'prompt': lambda self: self.prompt_full(),
        'prompt_no_styles': lambda self: self.prompt_no_style(),
        'prompt_words': lambda self: self.prompt_words(),
        'prompt_hash': lambda self: hashlib.sha256(self.prompt.encode()).hexdigest()[0:8],
        # image info
        'hash': lambda self: self.image_hash() if self.image is not None else '',
        'image_hash': lambda self: self.image_hash() if self.image is not None else '',
        # params
        'width': lambda self: self.width,
        'height': lambda self: self.height,
        'sampler': lambda self: self.p and self.p.sampler_name,
        'seed': lambda self: (hasattr(self, "seed") and self.seed and str(self.seed)) or '',
        'steps': lambda self: self.p and getattr(self.p, 'steps', 0),
        'cfg': lambda self: self.p and getattr(self.p, 'cfg_scale', 0),
        'pag': lambda self: self.p and getattr(self.p, 'cfg_true', 0),
        'denoising': lambda self: self.p and getattr(self.p, 'denoising_strength', 0),
    }
    default_time_format = '%Y%m%d%H%M%S'

    def __init__(self, p=None, seed:int=-1, prompt:str='', image=None, grid=False, width=None, height=None):
        if debug:
            fn = f'{sys._getframe(3).f_code.co_name}:{sys._getframe(2).f_code.co_name}:{sys._getframe(1).f_code.co_name}' # pylint: disable=protected-access
            debug_log(f'Filename called: {fn}')
        self.p = p
        debug_log(f'Filename generator init: p={p} seed={seed} prompt="{prompt}"')
        if seed is not None and int(seed) > 0:
            self.seed = seed
        elif (p is not None) and getattr(p, 'all_seeds', None) is not None and len(p.all_seeds) > 0:
            self.seed = p.all_seeds[0] if p.all_seeds[0] is not None and int(p.all_seeds[0]) > 0 else 0
        elif (p is not None) and getattr(p, 'seeds', None) is not None and len(p.seeds) > 0:
            self.seed = p.seeds[0] if p.seeds[0] is not None and int(p.seeds[0]) > 0 else 0
        else:
            self.seed = p.seed if p is not None and getattr(p, 'seed', 0) > 0 else 0
        if prompt is not None:
            self.prompt = prompt
        else:
            self.prompt = p.prompt if p is not None and getattr(p, 'prompt', '') != '' else ''
        if isinstance(self.prompt, list):
            self.prompt = ' '.join(self.prompt)
        self.image = image[0] if isinstance(image, list) and len(image) > 0 else image
        image_width = getattr(self.image, 'width', None)
        image_height = getattr(self.image, 'height', None)
        image_shape = getattr(self.image, 'shape', None)
        if image_shape is not None and len(image_shape) >= 2:
            image_height, image_width = image_shape[:2]
        self.width = width if width is not None else (image_width if image_width is not None else (p.width if p is not None else 0))
        self.height = height if height is not None else (image_height if image_height is not None else (p.height if p is not None else 0))
        if not grid:
            self.batch_number = NOTHING if self.p is None or getattr(self.p, 'batch_size', 1) == 1 else (self.p.batch_index + 1 if hasattr(self.p, 'batch_index') else NOTHING)
            self.iter_number = NOTHING if self.p is None or getattr(self.p, 'n_iter', 1) == 1 else (self.p.iteration + 1 if hasattr(self.p, 'iteration') else NOTHING)
        else:
            self.batch_number = NOTHING
            self.iter_number = NOTHING

    def apply_p(self, param):
        try:
            if self.p is None:
                return NOTHING
            val = getattr(self.p, param, None)
            if val is not None:
                val = str(val)
                debug_log(f'Filename apply: param="{param}" value="{val}"')
                return val
        except Exception as e:
            log.error(f'Filename apply param: {param} {e}')
        return NOTHING

    def apply_opt(self, opt):
        try:
            val = shared.opts.data.get(opt, None)
            if val is not None:
                val = str(val)
                debug_log(f'Filename apply: opt="{opt}" value="{val}"')
                return val
        except Exception as e:
            log.error(f'Filename apply opt: {opt} {e}')
        return NOTHING

    def hasprompt(self, *args):
        lower = self.prompt.lower()
        if getattr(self, 'p', None) is None or getattr(self, 'prompt', None) is None:
            return None
        outres = ""
        for arg in args:
            if arg != "":
                division = arg.split("|")
                expected = division[0].lower()
                default = division[1] if len(division) > 1 else ""
                if lower.find(expected) >= 0:
                    outres = f'{outres}{expected}'
                else:
                    outres = outres if default == "" else f'{outres}{default}'
        return outres

    def unet_name(self):
        if not shared.sd_loaded:
            return ''
        unet = shared.opts.sd_unet
        if unet is not None and len(unet) > 2 and unet != 'Default':
            return os.path.splitext(os.path.basename(unet.replace('\\', '/')))[0]
        return ''

    def image_hash(self):
        if getattr(self, 'image', None) is None:
            return None
        # Keep the original JPEG hashes for every mode supported by Pillow 13's JPEG writer.
        if self.image.mode not in ("1", "L", "RGB", "RGBX", "CMYK", "YCbCr"):
            image = self.image.copy().convert("RGBA") if self.image.mode in ("P", "PA") else self.image
            digest = hashlib.sha256(f"{image.mode}:{image.size}:".encode())
            digest.update(image.tobytes())
            return digest.hexdigest()[:8]
        import base64
        from io import BytesIO
        buffered = BytesIO()
        self.image.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue())
        shorthash = hashlib.sha256(img_str).hexdigest()[0:8]
        return shorthash

    def prompt_full(self):
        return self.prompt_sanitize(self.prompt)

    def prompt_words(self):
        if getattr(self, 'prompt', None) is None:
            return ''
        no_attention = re_attention.sub(r'\1', self.prompt)
        no_network = re_network.sub(r'\1', no_attention)
        no_brackets = re_brackets.sub('', no_network)
        words = [x for x in re_nonletters.split(no_brackets or "") if len(x) > 0]
        prompt = " ".join(words[0:shared.opts.directories_max_prompt_words])
        return self.prompt_sanitize(prompt)

    def prompt_no_style(self):
        if getattr(self, 'p', None) is None or getattr(self, 'prompt', None) is None:
            return None
        prompt_no_style = self.prompt
        for style in shared.prompt_styles.get_style_prompts(self.p.styles):
            if len(style) > 0:
                for part in style.split("{prompt}"):
                    prompt_no_style = prompt_no_style.replace(part, "").replace(", ,", ",")
                prompt_no_style = prompt_no_style.replace(style, "")
        return self.prompt_sanitize(prompt_no_style)

    def datetime(self, *args):
        import pytz
        time_datetime = dt.datetime.now()
        time_format = args[0] if len(args) > 0 and args[0] != "" else self.default_time_format
        try:
            time_zone = pytz.timezone(args[1]) if len(args) > 1 else None
        except pytz.exceptions.UnknownTimeZoneError:
            time_zone = None
        time_zone_time = time_datetime.astimezone(time_zone)
        try:
            formatted_time = time_zone_time.strftime(time_format)
        except (ValueError, TypeError):
            formatted_time = time_zone_time.strftime(self.default_time_format)
        return formatted_time

    def prompt_sanitize(self, prompt):
        invalid_chars = '#<>:\'"\\|?*\n\t\r'
        sanitized = prompt.translate({ ord(x): '_' for x in invalid_chars }).strip()
        debug_log(f'Prompt sanitize: input="{prompt}" output="{sanitized}"')
        return sanitized

    def finalize(self, fn, ext, max_length):
        counter = 1
        base_fn = fn
        while os.path.lexists(fn + ext):
            fn = f"{base_fn}-{counter}"
            if len(os.fsencode(fn)) > max_length: # if fn is too long, truncate base_fn
                base_fn = base_fn[:max_length - len(f"-{counter}")]
                fn = f"{base_fn}-{counter}"
            counter += 1
        return fn + ext

    def sanitize(self, filename, base: str | None = None, *, component=False):
        # starting reference: <https://learn.microsoft.com/en-us/windows/win32/fileio/naming-a-file>
        # base is a configured output folder: kept as given, only the path below it is sanitized
        invalid_chars = (
            "#<>\"'`"                         # ASCII quote and backtick
            "’‚‛\u2018\u2019\u201B"           # smart single quotes and variants # noqa: RUF001
            "\u02BB"                          # modifier letter turned comma
            "\u201C\u201D\u201F"              # smart double quotes and variants
            "|?*^%$\u00A0\u2013\u2014\n\t\r"  # pipes, wildcards, percent, currency, NBSP, dashes, control chars
        )
        invalid_folder = ':'
        invalid_prefix = ', '
        invalid_suffix = '.,_ '
        prefix = os.path.join(base, '') if base else ''
        if not filename.startswith(prefix):
            prefix = ''
        fn, ext = (filename.replace(invalid_folder, '_'), '') if component else os.path.splitext(unicodedata.normalize('NFKC', filename[len(prefix):]))
        ext = ext.strip()
        max_length = None if component else max(256 - len(ext), os.statvfs(__file__).f_namemax - 32 if hasattr(os, 'statvfs') else 256 - len(ext))
        parts = (fn,) if component else Path(fn).parts
        newparts = []
        for i, part in enumerate(parts):
            part = part.translate({ ord(x): '_' for x in invalid_chars })
            if prefix or i > 0 or (len(part) >= 2 and part[1] != invalid_folder): # skip drive, otherwise remove
                part = part.translate({ ord(x): '_' for x in invalid_folder })
            part = part.lstrip(invalid_prefix).rstrip(invalid_suffix)
            if part in invalid_files: # reserved names
                part = _replace_reserved_word(part)
            if component:
                return part
            if len(os.fsencode(part)) > max_length:
                part = part[:max_length]
            newparts.append(part)
        fn = str(Path(*newparts))
        fn = prefix + fn.replace('  ', ' ').strip().rstrip('-.')
        fn = self.finalize(fn, ext, max_length)
        debug_log(f'Filename sanitize: input="{filename}" base="{base}" parts={parts} output="{fn}" ext={ext} max={max_length} len={len(fn)}')
        return fn

    def image_path(self, folder, directories, stem, ext):
        stem, first_ext = os.path.splitext(stem + ext) # retain the legacy spelling of dotfile collisions
        parts = [clean for part in (*directories, stem) if (clean := self.sanitize(part, component=True))]
        first_dirs = [part.replace('  ', ' ') for part in parts[:-1]]
        stem = parts[-1].replace('  ', ' ').strip().rstrip('-.') if parts else ''
        dot_ext = '' if first_ext else ext
        stem = stem.removesuffix(dot_ext)
        sidecar = len('.txt') if shared.opts.save_txt else 0

        def destination(dirs, value, ending, number, *, check_devices=True):
            path, checked_path, cuts = folder, folder, []
            for kind, part in [*(('directory', directory) for directory in dirs), ('name', value)]:
                extra = max(0, sidecar - _name_units(os.path.splitext(part + ending)[1])) if kind == 'name' and sidecar else 0
                part, cut = _fit_component(part, _name_limit(path) - extra, number, ending if kind == 'name' else '')
                path = os.path.join(path, part)
                checked = _check_image_component(part) if check_devices else part
                checked_path = os.path.join(checked_path, checked)
                if cut:
                    cuts.append((kind, checked))
            return path, checked_path, cuts

        def available(dirs, value, tail, ending, number='[seq]', *, check_devices=True):
            # Collision detection applies to the image name only. Directories are reused as given:
            # an existing folder is a destination, not a collision, so it never receives a -N suffix.
            counter = 0
            while True:
                suffix = f'-{counter}' if counter else ''
                path, checked, cuts = destination(dirs, value, tail + suffix + ending, number, check_devices=check_devices)
                if not (os.path.isfile(path) or (checked != path and os.path.isfile(checked))):
                    return checked, cuts, suffix
                counter += 1

        # Resolve device aliases after cleanup so trimming cannot erase their replacement.
        filename, _cuts, suffix = available(first_dirs, stem, dot_ext, first_ext, check_devices=False)
        explicit = any('[seq]' in part for part in (*first_dirs, stem))
        first_stem = f'[seq]-{stem}' if shared.opts.save_images_add_number and not explicit else stem
        first_ending = dot_ext + suffix + first_ext
        stem, ending = os.path.splitext(first_stem + first_ending)
        # Use the base's second cleanup for short paths. Long directories keep their first spelling.
        limit = _name_limit(folder)
        clean = [once if _name_units(raw) > limit else self.sanitize(once, component=True).replace('  ', ' ') for raw, once in zip(parts[:-1], first_dirs)]
        clean = list(filter(None, (*clean, self.sanitize(stem, component=True).replace('  ', ' '))))
        dirs, stem = clean[:-1], clean[-1].strip().rstrip('-.') if clean else ''
        tail = ext + suffix if not ending else suffix if first_ext else ''
        stem = stem.removesuffix(tail)
        number = '[seq]'

        def expand(value):
            nonlocal number
            number = value
            expanded, checked, cuts = destination(dirs, stem, tail + ending, number)
            source, checked_source, source_cuts = destination(first_dirs, first_stem, first_ending, number)
            path, checked = (expanded, checked) if cuts or source_cuts else (source, checked_source)
            return path if checked != path and os.path.exists(path) else checked

        number = '[seq]' if self.sequence(filename, expand=expand, numbered=explicit or shared.opts.save_images_add_number) == filename else number
        filename, cuts, _suffix = available(dirs, stem, tail, ending, number)
        for kind, name in cuts:
            log.warning(f'Filename truncated: {kind}="{name}" bytes={_name_units(name) * (2 if os.name == "nt" else 1)}')
        return filename

    def safe_int(self, s):
        try:
            return int(s)
        except (ValueError, TypeError):
            return 0

    def sequence(self, fn, *, expand=None, numbered=None):
        global seq # pylint: disable=global-statement
        x = fn
        dirname = os.path.dirname(fn)
        if seq == 0: # get initial sequence
            files = os.listdir(dirname) if os.path.exists(dirname) and os.path.isdir(dirname) else []
            files = [f for f in files if os.path.isfile(os.path.join(dirname, f))]
            seq_files = len(files)
            seq_nums = [re_leading_seq.match(f) for f in files]
            seq_nums = [self.safe_int(m.group(1)) for m in seq_nums if m is not None]
            seq_num = max(seq_nums) if len(seq_nums) > 0 else 0
            seq = max(seq_files, seq_num)

        if numbered or (numbered is None and (shared.opts.save_images_add_number or '[seq]' in fn)):
            if '[seq]' not in fn:
                fn = os.path.join(os.path.dirname(fn), f"[seq]-{os.path.basename(fn)}")
            for _i in range(99999): # 99999/000001
                seq += 1
                dst = fn.replace('[seq]', f'{seq:05}') if expand is None else expand(f'{seq:05}')
                if not os.path.exists(dst):
                    x = dst
                    break
        return x

    def apply(self, x):
        res = ''
        for m in re_pattern.finditer(x):
            text, pattern = m.groups()
            debug_log(f'Filename apply: text="{text}" pattern="{pattern}"')
            if isinstance(pattern, list):
                pattern = ' '.join(pattern)
            if pattern is None or not isinstance(pattern, str) or pattern.strip() == '':
                debug_log(f'Filename skip: pattern="{pattern}"')
                res += text
                continue

            _pattern = pattern
            pattern_args = []
            while True:
                m = re_pattern_arg.match(_pattern)
                if m is None:
                    break
                _pattern, arg = m.groups()
                pattern_args.insert(0, arg)

            fun = self.replacements.get(_pattern.lower(), None)
            if fun is not None:
                try:
                    replacement = fun(self, *pattern_args)
                    debug_log(f'Filename apply: pattern="{pattern}" args={pattern_args} replacement="{replacement}"')
                except Exception as e:
                    replacement = None
                    errors.display(e, 'namegen')
                    log.error(f'Filename apply pattern: {x} {e}')
                if replacement == NOTHING:
                    continue
                if replacement is not None:
                    res += text + str(replacement).replace('/', '-').replace('\\', '-')
                    continue
            else:
                replacement = self.apply_p(pattern)
                if replacement != NOTHING:
                    res += text + str(replacement).replace('/', '-').replace('\\', '-')
                    continue
                replacement = self.apply_opt(pattern)
                if replacement != NOTHING:
                    res += text + str(replacement).replace('/', '-').replace('\\', '-')
                    continue
                res += text + f'[{pattern}]' # reinsert unknown pattern
        return res.replace(':', '_') # callers join this to the output folder; on windows a letter and a colon start a drive and os.path.join drops the folder


def get_next_sequence_number(path, basename): # pylint: disable=unused-argument
    global seq # pylint: disable=global-statement
    seq += 1
    return seq # unused
