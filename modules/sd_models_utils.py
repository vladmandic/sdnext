import io
import os
import copy
import json
import inspect
from rich import progress # pylint: disable=redefined-builtin
import torch
import safetensors.torch

from modules import paths, shared, errors
from modules.logger import log, console
from modules.sd_checkpoint import CheckpointInfo # pylint: disable=unused-import


debug = log.trace if os.environ.get('SD_LOAD_DEBUG', None) is not None else lambda *args, **kwargs: None


class StateDictCache:
    _enabled: bool = False # on only inside native_adapter.try_load_chain; single-file converters pop from the dict they read
    _cache: dict[str, dict] = {}

    def get(self, key: str):
        if not self._enabled:
            return None
        return self._cache.get(key, None)

    def set(self, key: str, value: dict):
        if not self._enabled:
            return
        self._cache[key] = value

    def enable(self):
        self._enabled = True

    def disable(self):
        self._enabled = False
        self._cache.clear()

state_dict_cache = StateDictCache()


class NoWatermark:
    def apply_watermark(self, img):
        return img


def get_signature(cls):
    if cls is None or not hasattr(cls, '__init__'):
        return {}
    signature = inspect.signature(cls.__init__, follow_wrapped=True)
    return signature.parameters


def get_call(cls):
    if cls is None or not hasattr(cls, '__call__'): # noqa: B004
        return {}
    signature = inspect.signature(cls.__call__, follow_wrapped=True)
    return signature.parameters


def path_to_repo(checkpoint_info: CheckpointInfo | str):
    if isinstance(checkpoint_info, CheckpointInfo):
        if os.path.exists(checkpoint_info.path) and 'models--' not in checkpoint_info.path:
            return checkpoint_info.path # local models
        repo_id = checkpoint_info.name
    else:
        repo_id = checkpoint_info # fallback if fn is used with str param
    repo_orig = repo_id
    repo_id = repo_id.replace('\\', '/')

    remove_prefix = ['Diffusers', 'huggingface', 'models--', 'https://huggingface.co/', 'http://huggingface.co/']
    for opt in [shared.opts.ckpt_dir, shared.opts.diffusers_dir, shared.opts.hfcache_dir]:
        remove_prefix.append(opt.replace('\\', '/'))
        try:
            relative = os.path.relpath(opt, start=shared.models_path).replace('\\', '/')
            if not relative.startswith('.'):
                remove_prefix.append(relative)
        except Exception:
            pass
        basename = os.path.basename(opt).replace('\\', '/')
        if basename:
            remove_prefix.append(basename)

    debug(f'Path sanitize: prefixes={remove_prefix}')
    for prefix in remove_prefix:
        if repo_id.startswith(prefix):
            repo_id = repo_id.lstrip(prefix)
            break

    repo_id = repo_id.lstrip('/')
    repo_id = repo_id.replace('--', '/')
    if '+' in repo_id:
        repo_id = repo_id.split('+')[0]
    if repo_id.count('/') > 1:
        log.warning(f'Model: repo="{repo_id}" repository not recognized')
    debug(f'Path: from="{repo_orig}" to="{repo_id}"')
    return repo_id


def repo_to_path(repo_id):
    if repo_id.name.startswith('Diffusers'):
        folder = repo_id[len('Diffusers'):].lstrip('/')
        folder = 'models--' + repo_id.replace('/', '--')
        folder = os.path.join(shared.opts.diffusers_dir, repo_id)
        if os.path.exists(folder):
            return folder
    if os.path.exists(repo_id.filename):
        return repo_id.filename
    return ''


def convert_to_faketensors(tensor):
    try:
        fake_module = torch._subclasses.fake_tensor.FakeTensorMode(allow_non_fake_inputs=True) # pylint: disable=protected-access
        if hasattr(tensor, "weight"):
            tensor.weight = torch.nn.Parameter(fake_module.from_tensor(tensor.weight))
        return tensor
    except Exception:
        pass
    return tensor


def read_state_dict(checkpoint_file, map_location=None, what:str='model'): # pylint: disable=unused-argument
    cached = state_dict_cache.get(checkpoint_file)
    if cached is not None:
        return cached
    if not os.path.isfile(checkpoint_file):
        log.error(f'Load dict: file="{checkpoint_file}" not a file')
        return None
    _, extension = os.path.splitext(checkpoint_file)
    if extension.lower() == ".ckpt" and shared.opts.sd_disable_ckpt:
        log.warning(f'Load dict: file="{checkpoint_file}" checkpoint loading disabled')
        return None
    if shared.state.interrupted:
        log.warning(f'Load dict: file="{checkpoint_file}" interrupted before read')
        return None
    try:
        pl_sd = None
        # safetensors.torch.load_file opens its own handle by path, so wrapping
        # with progress.open leaves the bar stuck at 0/total. Skip the wrapper
        # on that path; other paths actually read through f and update.
        if extension.lower() == ".safetensors" and not shared.opts.stream_load:
            pl_sd = safetensors.torch.load_file(checkpoint_file, device='cpu')
        else:
            with progress.open(checkpoint_file, 'rb', description=f'[cyan]Load {what}: [yellow]{checkpoint_file}', auto_refresh=True, console=console) as f:
                if shared.opts.stream_load:
                    if extension.lower() == ".safetensors":
                        buffer = f.read()
                        pl_sd = safetensors.torch.load(buffer)
                    else:
                        buffer = io.BytesIO(f.read())
                        pl_sd = torch.load(buffer, map_location='cpu', weights_only=True)
                else:
                    pl_sd = torch.load(f, map_location='cpu', weights_only=True)
        sd = get_state_dict_from_checkpoint(pl_sd)
        state_dict_cache.set(checkpoint_file, sd)
        del pl_sd
    except Exception as e:
        errors.display(e, f'Load model: {checkpoint_file}')
        sd = None
    return sd


def get_state_dict_from_checkpoint(pl_sd):
    checkpoint_dict_replacements = {
        'cond_stage_model.transformer.embeddings.': 'cond_stage_model.transformer.text_model.embeddings.',
        'cond_stage_model.transformer.encoder.': 'cond_stage_model.transformer.text_model.encoder.',
        'cond_stage_model.transformer.final_layer_norm.': 'cond_stage_model.transformer.text_model.final_layer_norm.',
    }

    def transform_checkpoint_dict_key(k):
        for text, replacement in checkpoint_dict_replacements.items():
            if k.startswith(text):
                k = replacement + k[len(text):]
        return k

    pl_sd = pl_sd.pop("state_dict", pl_sd)
    pl_sd.pop("state_dict", None)
    sd = {}
    for k, v in pl_sd.items():
        new_key = transform_checkpoint_dict_key(k)
        if new_key is not None:
            sd[new_key] = v
    pl_sd.clear()
    pl_sd.update(sd)
    return pl_sd


def patch_diffuser_config(sd_model, model_file):
    def load_config(fn, k):
        model_file = os.path.splitext(fn)[0]
        cfg_file = f'{model_file}_{k}.json'
        try:
            if os.path.exists(cfg_file):
                with open(cfg_file, encoding='utf-8') as f:
                    return json.load(f)
            cfg_file = f'{os.path.join(paths.sd_configs_path, os.path.basename(model_file))}_{k}.json'
            if os.path.exists(cfg_file):
                with open(cfg_file, encoding='utf-8') as f:
                    return json.load(f)
        except Exception:
            pass
        return {}

    if sd_model is None:
        return sd_model
    if hasattr(sd_model, 'unet') and hasattr(sd_model.unet, 'config') and 'inpaint' in model_file.lower():
        sd_model.unet.config.in_channels = 9
    if not hasattr(sd_model, '_internal_dict'):
        return sd_model
    for c in sd_model._internal_dict.keys(): # pylint: disable=protected-access
        component = getattr(sd_model, c, None)
        if hasattr(component, 'config'):
            override = load_config(model_file, c)
            updated = {}
            for k, v in override.items():
                if k.startswith('_'):
                    continue
                if v != component.config.get(k, None):
                    if hasattr(component.config, '__frozen'):
                        component.config.__frozen = False # pylint: disable=protected-access
                    component.config[k] = v
                    updated[k] = v
    return sd_model


def apply_function_to_model(sd_model, function, options, op=None):
    if "Model" in options:
        if hasattr(sd_model, 'model') and (hasattr(sd_model.model, 'config') or isinstance(sd_model.model, torch.nn.Module)):
            sd_model.model = function(sd_model.model, op="model", sd_model=sd_model)
        if hasattr(sd_model, 'unet') and hasattr(sd_model.unet, 'config'):
            sd_model.unet = function(sd_model.unet, op="unet", sd_model=sd_model)
        if hasattr(sd_model, 'transformer') and hasattr(sd_model.transformer, 'config'):
            sd_model.transformer = function(sd_model.transformer, op="transformer", sd_model=sd_model)
        if hasattr(sd_model, 'dit') and hasattr(sd_model.dit, 'config'):
            sd_model.dit = function(sd_model.dit, op="dit", sd_model=sd_model)
        if hasattr(sd_model, 'transformer_2') and hasattr(sd_model.transformer_2, 'config'):
            sd_model.transformer_2 = function(sd_model.transformer_2, op="transformer_2", sd_model=sd_model)
        if hasattr(sd_model, 'transformer_3') and hasattr(sd_model.transformer_3, 'config'):
            sd_model.transformer_3 = function(sd_model.transformer_3, op="transformer_3", sd_model=sd_model)
        if hasattr(sd_model, 'decoder_pipe') and hasattr(sd_model, 'decoder'):
            sd_model.decoder = None
            sd_model.decoder = sd_model.decoder_pipe.decoder = function(sd_model.decoder_pipe.decoder, op="decoder_pipe.decoder", sd_model=sd_model)
        if hasattr(sd_model, 'prior_pipe') and hasattr(sd_model.prior_pipe, 'prior'):
            if op == "sdnq" and "StableCascade" in sd_model.__class__.__name__: # fixes dtype errors
                backup_clip_txt_pooled_mapper = copy.deepcopy(sd_model.prior_pipe.prior.clip_txt_pooled_mapper)
            sd_model.prior_pipe.prior = function(sd_model.prior_pipe.prior, op="prior_pipe.prior", sd_model=sd_model)
            if op == "sdnq" and "StableCascade" in sd_model.__class__.__name__:
                sd_model.prior_pipe.prior.clip_txt_pooled_mapper = backup_clip_txt_pooled_mapper

    if "TE" in options:
        if hasattr(sd_model, 'text_encoder') and hasattr(sd_model.text_encoder, 'config'):
            if hasattr(sd_model, 'decoder_pipe') and hasattr(sd_model.decoder_pipe, 'text_encoder') and hasattr(sd_model.decoder_pipe.text_encoder, 'config'):
                sd_model.decoder_pipe.text_encoder = function(sd_model.decoder_pipe.text_encoder, op="decoder_pipe.text_encoder", sd_model=sd_model)
            else:
                sd_model.text_encoder = function(sd_model.text_encoder, op="text_encoder", sd_model=sd_model)
        if hasattr(sd_model, 'text_encoder_2') and hasattr(sd_model.text_encoder_2, 'config'):
            sd_model.text_encoder_2 = function(sd_model.text_encoder_2, op="text_encoder_2", sd_model=sd_model)
        if hasattr(sd_model, 'text_encoder_3') and hasattr(sd_model.text_encoder_3, 'config'):
            sd_model.text_encoder_3 = function(sd_model.text_encoder_3, op="text_encoder_3", sd_model=sd_model)
        if hasattr(sd_model, 'text_encoder_4') and hasattr(sd_model.text_encoder_4, 'config'):
            sd_model.text_encoder_4 = function(sd_model.text_encoder_4, op="text_encoder_4", sd_model=sd_model)
        if hasattr(sd_model, 'mllm') and hasattr(sd_model.mllm, 'config'):
            sd_model.mllm = function(sd_model.mllm, op="text_encoder_mllm", sd_model=sd_model)
        if hasattr(sd_model, 'prior_pipe') and hasattr(sd_model.prior_pipe, 'text_encoder') and hasattr(sd_model.prior_pipe.text_encoder, 'config'):
            sd_model.prior_pipe.text_encoder = function(sd_model.prior_pipe.text_encoder, op="prior_pipe.text_encoder", sd_model=sd_model)

    if "VAE" in options:
        if hasattr(sd_model, 'vae') and hasattr(sd_model.vae, 'decode'):
            if op == "compile":
                if hasattr(sd_model.vae, 'decoder'):
                    sd_model.vae.decoder = function(sd_model.vae.decoder, op="vae_decoder", sd_model=sd_model)
                else:
                    sd_model.vae.decode = function(sd_model.vae.decode, op="vae_decode", sd_model=sd_model)
            else:
                sd_model.vae = function(sd_model.vae, op="vae", sd_model=sd_model)
        if hasattr(sd_model, 'vae') and hasattr(sd_model.vae, 'encode'):
            if op == "compile":
                if hasattr(sd_model.vae, 'encoder'):
                    sd_model.vae.encoder = function(sd_model.vae.encoder, op="vae_encoder", sd_model=sd_model)
                else:
                    sd_model.vae.encode = function(sd_model.vae.encode, op="vae_encode", sd_model=sd_model)
        if hasattr(sd_model, 'movq') and hasattr(sd_model.movq, 'decode'):
            if op == "compile":
                sd_model.movq.decode = function(sd_model.movq.decode, op="movq_decode", sd_model=sd_model)
                sd_model.movq.encode = function(sd_model.movq.encode, op="movq_encode", sd_model=sd_model)
            else:
                sd_model.movq = function(sd_model.movq, op="movq", sd_model=sd_model)
        if hasattr(sd_model, 'vqgan') and hasattr(sd_model.vqgan, 'decode'):
            if op == "compile":
                sd_model.vqgan.decode = function(sd_model.vqgan.decode, op="vqgan_decode", sd_model=sd_model)
                sd_model.vqgan.encode = function(sd_model.vqgan.encode, op="vqgan_encode", sd_model=sd_model)
            else:
                sd_model.vqgan = function(sd_model.vqgan, op="vqgan", sd_model=sd_model)
            if hasattr(sd_model, 'decoder_pipe') and hasattr(sd_model.decoder_pipe, 'vqgan'):
                if op == "compile":
                    sd_model.decoder_pipe.vqgan.decode = function(sd_model.decoder_pipe.vqgan.decode, op="vqgan_decode", sd_model=sd_model)
                    sd_model.decoder_pipe.vqgan.encode = function(sd_model.decoder_pipe.vqgan.encode, op="vqgan_encode", sd_model=sd_model)
                else:
                    sd_model.decoder_pipe.vqgan = sd_model.vqgan
        if hasattr(sd_model, 'image_encoder') and hasattr(sd_model.image_encoder, 'config'):
            sd_model.image_encoder = function(sd_model.image_encoder, op="image_encoder", sd_model=sd_model)

    return sd_model
