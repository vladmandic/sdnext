import os
import time
import threading
from collections import namedtuple
import torch
from PIL import Image
from modules import shared, processing, images, sd_samplers, timer, errors
from modules.logger import log
from modules.image import convert
from modules.image.util import collapse_alpha, draw_text


SamplerData = namedtuple('SamplerData', ['name', 'constructor', 'aliases', 'options'])
flow_models = ['f1', 'f2', 'f3', 'bluepixel', 'sd3', 'lumina', 'auraflow', 'sana', 'zimage', 'lumina2', 'cogview4', 'h1', 'cosmos', 'anima', 'chroma', 'omnigen', 'omnigen2', 'longcat', 'ideogram4', 'ideogram46', 'krea2', 'qwen21', 'mingimage', 'mossimage', 'fibo2']
warned = False
queue_lock = threading.Lock()
debug = os.environ.get('SD_VAE_DEBUG', None) is not None
preview_max_latent = 128*128
missing_img = None


def get_missing_img(msg: str | None = None):
    global missing_img # pylint: disable=global-statement
    if missing_img is None:
        missing_img = Image.open(os.path.join("ui", "assets", "missing.png")).convert("RGB")
        missing_img = missing_img.resize((1024, 1024), Image.Resampling.LANCZOS)
    img = missing_img.copy()
    if msg is not None:
        draw_text(img, str(msg), fontsize=16, color='#8b0000')
    return img


def warn_once(message='', e=None):
    global warned # pylint: disable=global-statement
    if not shared.sd_loaded:
        return
    if warned != shared.sd_model_type:
        log.warning(f'Decode: {message} {str(e) if e is not None else ""}')
        if e is not None:
            errors.display(e, 'Decode')
        warned = shared.sd_model_type


def setup_img2img_steps(p, steps=None):
    if shared.opts.img2img_fix_steps or steps is not None:
        requested_steps = (steps or p.steps)
        steps = int(requested_steps / min(p.denoising_strength, 0.999)) if p.denoising_strength > 0 else 0
        t_enc = requested_steps - 1
    else:
        steps = p.steps
        t_enc = int(min(p.denoising_strength, 0.999) * steps)

    return steps, t_enc


def single_sample_to_image(sample, approximation=None):
    with queue_lock: # only one preview can run at a time
        t0 = time.time()
        try:
            approximation = approximation or shared.opts.show_progress_type
            if debug:
                log.debug(f'Preview sample: shape={list(sample.shape)} dtype={sample.dtype} method={approximation}')

            if shared.opts.live_preview_downscale and (sample.ndim == 3 or sample.ndim == 4) and (sample.shape[-1]*sample.shape[-2] > preview_max_latent):
                try:
                    scale = preview_max_latent / (sample.shape[-1] * sample.shape[-2])
                    sample = torch.nn.functional.interpolate(sample.unsqueeze(0), scale_factor=[scale, scale], mode='bilinear', align_corners=False)[0]
                except Exception:
                    pass

            if approximation == "None":
                x_sample = get_missing_img()
            elif approximation == "Micro":
                from modules.vae import sd_vae_micro
                x_sample = sd_vae_micro.decode(sample)
            elif approximation == "Tiny":
                from modules.vae import sd_vae_taesd
                x_sample = sd_vae_taesd.decode(sample)
            elif approximation == "Full":
                shared.state.preview_thread = threading.get_ident()
                try:
                    x_sample = processing.decode_first_stage(shared.sd_model, sample.unsqueeze(0), output_type='pil', use_job=False)[0]
                finally:
                    shared.state.preview_thread = None
            else:
                warn_once(f"method={approximation} unknown")
                x_sample = get_missing_img('unknown method')

            if isinstance(x_sample, Image.Image):
                image = x_sample
            else:
                if x_sample.ndim in (1, 2, 5): # invalid
                    image = get_missing_img('invalid shape')
                else:
                    # x_sample = torch.nan_to_num(x_sample, nan=0.0, posinf=1, neginf=0) # let it fail instead
                    if (x_sample.ndim == 4) and (x_sample.shape[0] == 1 or x_sample.shape[0] > 4):
                        image = collapse_alpha(convert.to_pil(x_sample[0], quiet=True))
                    else:
                        image = collapse_alpha(convert.to_pil_batch(x_sample, quiet=True))
        except Exception as e:
            warn_once('exception', e)
            image = get_missing_img(str(e))
        t1 = time.time()
        timer.process.add('preview', t1 - t0)
        return image


def sample_to_image(samples, index=0, approximation=None):
    return single_sample_to_image(samples[index], approximation)


def samples_to_image_grid(samples, approximation=None):
    return images.image_grid([single_sample_to_image(sample, approximation) for sample in samples])


def samples_decode(samples, approximation=None):
    if samples is None:
        return get_missing_img('no latents')
    elif samples.ndim == 5:
        method = approximation or shared.opts.show_progress_type
        video = samples[:1] if method in ('Micro', 'Tiny') else samples[0]
        return single_sample_to_image(video, approximation) # video latent
    elif samples.ndim == 4: # batch of images
        return samples_to_image_grid(samples, approximation) # handle batch
    elif samples.ndim == 3: # single image
        return single_sample_to_image(samples, approximation)
    else:
        raise ValueError(f"Decode: type={approximation} shape={samples.shape} unsupported")


def store_latent(decoded):
    shared.state.current_latent = decoded
    if not shared.parallel_processing_allowed:
        image = sample_to_image(decoded)
        shared.state.assign_current_image(image)


def is_sampler_using_eta_noise_seed_delta(p):
    """returns whether sampler from config will use eta noise seed delta for image creation"""
    sampler_config = sd_samplers.find_sampler_config(p.sampler_name)
    eta = 0
    if hasattr(p, "eta"):
        eta = p.eta
    if not hasattr(p.sampler, "eta"):
        return False
    if eta is None and p.sampler is not None:
        eta = p.sampler.eta
    if eta is None and sampler_config is not None:
        eta = 0 if sampler_config.options.get("default_eta_is_0", False) else 1.0
    if eta == 0:
        return False
    return True


class InterruptedException(BaseException):
    pass
