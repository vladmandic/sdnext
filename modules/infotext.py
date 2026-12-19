import os
import re
import json


if os.environ.get('SD_PASTE_DEBUG', None) is not None:
    from modules.logger import log
    debug = log.trace
else:
    debug = lambda *args, **kwargs: None # pylint: disable=unnecessary-lambda-assignment
re_size = re.compile(r"^(\d+)x(\d+)$") # int x int
re_param = re.compile(r'(?<![\w -])\s*(\w[\w -]*):\s*("(?:[^"\\]|\\.)+"|[^,]*)(?:,|$)', re.DOTALL) # multi-word: value; key start and quoted value must stay unambiguous or matching goes super-linear
re_lora = re.compile("<lora:([^:]+):")


def quote(text):
    if ',' not in str(text) and '\n' not in str(text) and ':' not in str(text) and not str(text).lstrip().startswith('"'): # parse() reads a leading quote as an opening one
        return text
    return json.dumps(text, ensure_ascii=False)


def unquote(text):
    if text is None:
        return ''
    if len(text) == 0 or text[0] != '"' or text[-1] != '"':
        return text
    try:
        return json.loads(text)
    except Exception:
        return text


def parse(infotext):
    if not isinstance(infotext, str) or len(infotext.strip()) == 0:
        return {}
    debug(f'Raw: {infotext}')

    params = ['steps: ', 'seed: ', 'width: ', 'height: ', 'sampler: ', 'size: ', 'cfg scale: ', 'pipeline: '] # first param is one of those
    prompts = ['negative prompt: ', 'template: ', 'negative template: '] # first prompt field is implied
    search = params + prompts

    def extract(keyword, text): # attempt to extract prompt from params
        debug(f'Params extract: keyword="{keyword}" text="{text}"')
        if keyword not in text.lower():
            return '', text
        if text.lower().startswith(f'{keyword}:'):
            text = text[len(keyword) + 1:]
        text = text.strip("\n").strip()
        idxs = [text.lower().find(param) for param in search if param in text.lower()]
        idx = min(idxs) if len(idxs) > 0 else 0
        res = text[:idx]
        text = text[idx:]
        res = res.strip().strip(" ,\n") # legacy inline fields can have comma delimiters
        debug(f'Params extract: keyword="{keyword}" idx={idx} res="{res}"')
        return res, text

    body, newline, remaining = infotext.rstrip().rpartition('\n')
    prompt, negative_marker, negative = f'\n{body}'.partition('\nNegative prompt: ')
    fields = negative if negative_marker else prompt
    fields, _, negative_template = fields.partition('\nNegative template: ')
    fields, _, template = fields.partition('\nTemplate: ')
    prompt, negative = (prompt, fields) if negative_marker else (fields, '')
    # Without the writer's negative header, keep legacy inline fields and continued parameter lists.
    legacy_prompt = f'{prompt.rstrip().lower()} '
    legacy = not negative_marker and (body.rstrip().endswith(',') or any(label in legacy_prompt for label in prompts))
    if newline and remaining.startswith('Steps:') and not legacy:
        prompt, negative, template, negative_template = (value.strip() for value in (prompt, negative, template, negative_template))
    else:
        remaining = infotext.replace('\nSteps:', ' Steps:')
        prompt, remaining = extract('', remaining) # prompt is always first
        negative, remaining = extract('negative prompt', remaining)
        template, remaining = extract('template', remaining)
        negative_template, remaining = extract('negative template', remaining)

    params = dict(re_param.findall(remaining))
    if len(list(params)) == 0:
        params['Prompt'] = infotext
        return params
    # Literal fields take precedence over serialized parameters with the same name.
    text_fields = {'Prompt': prompt or None, 'Negative prompt': negative or None}
    if template and template != prompt:
        text_fields['Template'] = template
    if negative_template and negative_template != negative:
        text_fields['Negative template'] = negative_template
    params.update(text_fields)
    debug(f'Params: {params}')

    for key, val in params.copy().items():
        if key in text_fields:
            continue
        val = unquote(val).strip(" ,\n").replace('\\\n', '')
        size = re_size.match(val)
        if val.replace('.', '', 1).isdecimal(): # isdigit also accepts superscripts that int() rejects
            params[key] = float(val) if '.' in val else int(val)
        elif val == "True":
            params[key] = True
        elif val == "False":
            params[key] = False
        elif key == 'VAE' and val == 'TAESD':
            params["VAE type"] = 'Tiny'
        elif key == 'Sampler' and val == 'None':
            params[key] = 'Default' # legacy infotexts recorded the keep-current-scheduler sentinel, which is not a dropdown choice
        elif size is not None:
            params[f"{key}-1"] = int(size.group(1))
            params[f"{key}-2"] = int(size.group(2))
        elif isinstance(params[key], str):
            params[key] = val
        debug(f'Param parsed: type={type(params[key])} "{key}"="{params[key]}" raw="{val}"')

    return params


mapping = [
    # Models
    ('Model', 'sd_model_checkpoint'),
    ('Model hash', 'sd_model_checkpoint'),
    ('Refiner', 'sd_model_refiner'),
    ('VAE', 'sd_vae'),
    ('TE', 'sd_text_encoder'),
    ('Unet', 'sd_unet'),
    # Other
    ('Parser', 'prompt_attention'),
    ('Color correction', 'img2img_color_correction'),
    ('Color correction method', 'color_correction_method'),
    # Samplers
    ('Sampler eta delta', 'eta_noise_seed_delta'),
    ('Sampler timesteps', 'schedulers_timesteps'),
    ('Sampler spacing', 'schedulers_timestep_spacing'),
    ('Sampler sigma', 'schedulers_sigma'),
    ('Sampler order', 'schedulers_solver_order'),
    ('Sampler type', 'schedulers_prediction_type'),
    ('Sampler beta schedule', 'schedulers_beta_schedule'),
    ('Sampler low order', 'schedulers_use_loworder'),
    ('Sampler dynamic', 'schedulers_use_thresholding'),
    ('Sampler rescale', 'schedulers_rescale_betas'),
    ('Sampler beta start', 'schedulers_beta_start'),
    ('Sampler beta end', 'schedulers_beta_end'),
    ('Sampler range', 'schedulers_timesteps_range'),
    ('Sampler shift', 'schedulers_shift'),
    ('Sampler base seq', 'schedulers_base_image_seq_len'),
    ('Sampler max seq', 'schedulers_max_image_seq_len'),
    ('Sampler dynamic shift', 'schedulers_dynamic_shift'),
    # Token Merging
    ('ToMe', 'tome_ratio'),
    ('ToDo', 'todo_ratio'),
]


if __name__ == '__main__':
    import logging
    log = logging.getLogger(__name__)
    logging.basicConfig(level=logging.DEBUG, format='%(asctime)s %(levelname)s | %(message)s')
    debug = log.info

    import sys
    if len(sys.argv) > 1:
        if os.path.exists(sys.argv[1]):
            with open(sys.argv[1], encoding='utf8') as f:
                parse(f.read())
        else:
            parse(sys.argv[1])
