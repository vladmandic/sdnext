import os
import re
import math
import time
import inspect
import torch
import numpy as np
from PIL import Image
from modules import shared, sd_models, processing, processing_vae, processing_helpers, sd_hijack_hypertile, sd_vae
from modules.logger import log
from modules.attention import context as attention_context
from modules.processing_callbacks import diffusers_callback_legacy, diffusers_callback, set_callbacks_p
from modules.processing_helpers import get_generator, apply_circular # pylint: disable=unused-import
from modules.processing_prompt import set_prompt
from modules.lora import network_pdd
from modules.api import helpers


debug_enabled = os.environ.get('SD_DIFFUSERS_DEBUG', None)
debug_log = log.trace if debug_enabled else lambda *args, **kwargs: None
disable_pbar = os.environ.get('SD_DISABLE_PBAR', None) is not None


def task_modular_kwargs(p, model):
    model_cls = model.__class__.__name__
    task_args = {}
    p.ops.append('modular')

    width, height = processing_helpers.resize_init_images(p)
    if model_cls == 'MingImageModularPipeline' and len(getattr(p, 'init_images', [])) > 0:
        p.width = max(16, 16 * ((p.width + 8) // 16))
        p.height = max(16, 16 * ((p.height + 8) // 16))
    task_args['width'] = p.width
    task_args['height'] = p.height
    if (sd_models.get_max_condition_images(model) > 0) and (len(getattr(p, 'init_images', [])) > 0): # a resized hires pass returns the hires size and leaves p.width and p.height at the base size
        task_args['width'], task_args['height'] = width, height
    if len(getattr(p, 'init_images', [])) > 0:
        task_args['image'] = p.init_images
        if model_cls != 'MingImageModularPipeline':
            task_args['strength'] = p.denoising_strength
        if (shared.sd_model_type == 'sdxl') and hasattr(model, 'register_to_config') and (model_cls not in sd_models.i2i_pipes):
            model.register_to_config(requires_aesthetics_score = False)

    mask_image = p.task_args.get('image_mask', None) or getattr(p, 'image_mask', None) or getattr(p, 'mask', None)
    if mask_image is not None:
        task_args['mask_image'] = mask_image

    if model_cls in ['MiniMaxH3ModularPipeline'] and task_args.get('image', None) is not None:
        if len(task_args.get('image', [])) > 2:
            task_args['normalized_references'] = task_args['image']
            task_args.pop('image', None) # remove image, only use normalized_references
        elif len(task_args.get('image', [])) > 1:
            task_args['last_image'] = task_args['image'][1]
        if len(task_args.get('image', [])) > 0:
            task_args['image'] = task_args['image'][0]

    if debug_enabled:
        debug_log(f'Process task specific args: {task_args}')
    return task_args


def task_specific_kwargs(p, model):
    model_cls = model.__class__.__name__
    vae_scale_factor = sd_vae.get_vae_scale_factor(model)
    task_args = {}
    requested_size = (getattr(p, 'width', None), getattr(p, 'height', None)) # resize_init_images overwrites the request with the image size
    is_img2img_model = bool('Zero123' in model_cls)
    task_type = sd_models.get_diffusers_task(model)
    if len(getattr(p, 'init_images', [])) > 0:
        if isinstance(p.init_images[0], str):
            p.init_images = [helpers.decode_base64_to_image(i, quiet=True) for i in p.init_images]
        if isinstance(p.init_images[0], Image.Image):
            p.init_images = [i.convert('RGB') if i.mode != 'RGB' else i for i in p.init_images if i is not None]
    width, height = processing_helpers.resize_init_images(p)
    if (task_type == sd_models.DiffusersTaskType.TEXT_2_IMAGE or len(getattr(p, 'init_images', [])) == 0) and not is_img2img_model and 'video' not in p.ops:
        p.ops.append('txt2img')
        if hasattr(p, 'width') and hasattr(p, 'height'):
            task_args = {
                'width': width,
                'height': height,
            }
    elif (task_type == sd_models.DiffusersTaskType.IMAGE_2_IMAGE or task_type == sd_models.DiffusersTaskType.MODULAR or is_img2img_model) and (len(getattr(p, 'init_images', [])) > 0):
        if (shared.sd_model_type == 'sdxl') and hasattr(model, 'register_to_config'):
            if model_cls in sd_models.i2i_pipes:
                pass
            else:
                model.register_to_config(requires_aesthetics_score = False)
        if 'hires' not in p.ops:
            p.ops.append('img2img')
        if p.vae_type == 'Remote':
            from modules.vae.sd_vae_remote import remote_encode
            p.init_images = remote_encode(p.init_images)
        task_args = {
            'image': p.init_images,
            'strength': p.denoising_strength,
        }
        mask_image = p.task_args.get('image_mask', None) or getattr(p, 'image_mask', None) or getattr(p, 'mask', None)
        if (mask_image is not None) and sd_models.pipe_serves_task(model, sd_models.DiffusersTaskType.INPAINTING): # one class registered for every task keeps this branch for inpaint requests
            task_args['mask_image'] = mask_image
        if model_cls == 'FluxImg2ImgPipeline' or model_cls == 'FluxKontextPipeline': # needs explicit width/height
            if torch.is_tensor(p.init_images[0]):
                latent_scale = sd_vae.get_vae_scale_factor(model, patch=False) # pixels per latent
                p.width = p.init_images[0].shape[-1] * latent_scale
                p.height = p.init_images[0].shape[-2] * latent_scale
            else:
                p.width = width
                p.height = height
            task_args['width'], task_args['height'] = p.width, p.height
        elif model_cls == 'OmniGenPipeline' or model_cls == 'OmniGen2Pipeline':
            p.width = width
            p.height = height
            task_args = {
                'width': p.width,
                'height': p.height,
                'input_images': [p.init_images], # omnigen expects list-of-lists
            }
        elif model_cls == 'LLaDAImagePipeline':
            task_args = {
                'generation_mode': 'editing',
                'image': p.init_images[0],
            }
    elif task_type == sd_models.DiffusersTaskType.INSTRUCT and len(getattr(p, 'init_images', [])) > 0:
        p.ops.append('instruct')
        task_args = {
            'width': width if hasattr(p, 'width') else None,
            'height': height if hasattr(p, 'height') else None,
            'image': p.init_images,
            'strength': p.denoising_strength,
        }
    elif (task_type == sd_models.DiffusersTaskType.INPAINTING or task_type == sd_models.DiffusersTaskType.MODULAR or is_img2img_model) and len(getattr(p, 'init_images', [])) > 0:
        if shared.sd_model_type == 'sdxl' and hasattr(model, 'register_to_config'):
            if model_cls in [sd_models.i2i_pipes]:
                pass
            else:
                model.register_to_config(requires_aesthetics_score = False)
        if p.detailer_enabled:
            p.ops.append('detailer')
        else:
            p.ops.append('inpaint')
        mask_image = p.task_args.get('image_mask', None) or getattr(p, 'image_mask', None) or getattr(p, 'mask', None)
        if p.vae_type == 'Remote':
            from modules.vae.sd_vae_remote import remote_encode
            p.init_images = remote_encode(p.init_images)
            # mask_image = remote_encode(mask_image)
        task_args = {
            'image': p.init_images,
            'mask_image': mask_image,
            'strength': p.denoising_strength,
            'height': height,
            'width': width,
        }

    fake_i2i = ['QwenImageEditPipeline', 'QwenImageEditPlusPipeline', 'WanImageToVideoPipeline', 'ChronoEditPipeline']
    can_i2i = ['QwenImageEditPipeline', 'QwenImageEditPlusPipeline', 'QwenImage21Pipeline', 'QwenImageLayeredPipeline', 'Kandinsky5I2IPipeline', 'QwenImageLayeredPipeline', 'WanImageToVideoPipeline','ChronoEditPipeline', 'GoogleNanoBananaPipeline', 'GlmImagePipeline', 'Step1XEditPipeline']

    # model specific args
    if (model_cls in fake_i2i) and (len(getattr(p, 'init_images', [])) == 0):
        log.debug(f'Model init: cls={model_cls} image=blank')
        p.init_images = [Image.new('RGB', (p.width, p.height), (0, 0, 0))] # monkey-patch so i2i pipeline does not error-out on t2i
    if (model_cls in can_i2i) and (len(getattr(p, 'init_images', [])) > 0):
        task_args['image'] = p.init_images
    if (sd_models.get_max_condition_images(model) > 0) and (len(getattr(p, 'init_images', [])) > 0): # otherwise set_pipeline_args sizes the call from the first condition image
        task_args['width'], task_args['height'] = width, height

    if ('QwenImageLayeredPipeline' in model_cls) and (task_args.get('image', None) is not None):
        image_items = task_args['image']
        if isinstance(image_items, list):
            task_args['image'] = [i.convert('RGBA') for i in image_items]
    if ('LatentConsistencyModelPipeline' in model_cls) and (len(p.init_images) > 0):
        p.ops.append('lcm')
        init_latents = [processing_vae.vae_encode(image, model=shared.sd_model).squeeze(dim=0) for image in p.init_images]
        init_latent = torch.stack(init_latents, dim=0).to(shared.device)
        init_noise = p.denoising_strength * processing.create_random_tensors(init_latent.shape[1:], seeds=p.all_seeds, p=p)
        init_latent = (1 - p.denoising_strength) * init_latent + init_noise
        task_args = {
            'latents': init_latent.to(model.dtype),
            'width': p.width,
            'height': p.height,
        }
    if ('WanVACEPipeline' in model_cls) and (p.init_images is not None) and (len(p.init_images) > 0):
        task_args['reference_images'] = p.init_images
        task_args.pop('mask_image', None) # vace takes a mask only together with video
    if model_cls == 'Ideogram46Pipeline' and len(getattr(p, 'init_images', [])) > 0:
        task_args.pop('image', None)
        task_args.pop('strength', None)
        task_args['reference_images'] = [[image] for image in p.init_images]
        task_args['width'], task_args['height'] = width, height
        p.ops[:] = [op for op in p.ops if op != 'txt2img']
        if 'img2img' not in p.ops:
            p.ops.append('img2img')
    if 'BlipDiffusionPipeline' in model_cls:
        if len(p.init_images) == 0:
            log.error('BLiP diffusion requires init image')
            return task_args
        task_args = {
            'reference_image': p.init_images[0],
            'source_subject_category': (getattr(p, 'negative_prompt', '').split() or [''])[-1],
            'target_subject_category': (getattr(p, 'prompt', '').split() or [''])[-1],
            'output_type': 'pil',
        }

    if (len(getattr(p, 'init_images', [])) > 0) and (None not in requested_size) and (not p.is_hr_pass) and (not getattr(p, 'size_from_input', False)) and ('Size source' not in p.extra_generation_params): # the hires pass upscales its image itself, control sizes from its processed input
        output_size = (task_args.get('width', width), task_args.get('height', height)) # a call without a size runs at the image size
        if any(abs(o - r) >= vae_scale_factor for o, r in zip(output_size, requested_size)): # beyond alignment, so nothing fitted the image to the request
            log.warning(f'Size: source=image requested={requested_size[0]}x{requested_size[1]} image={output_size[0]}x{output_size[1]}')
            p.extra_generation_params['Size source'] = 'image'

    if debug_enabled:
        debug_log(f'Process task specific args: {task_args}')
    return task_args


def get_params(model):
    possible = []
    if hasattr(model, 'blocks') and hasattr(model.blocks, 'inputs'): # modular pipeline
        possible = [input_param.name for input_param in model.blocks.inputs]
        possible += ['output'] # __call__ param selecting which state values to return, not a block input
    else:
        signature = inspect.signature(type(model).__call__, follow_wrapped=True)
        possible = list(signature.parameters)
    possible = [p for p in possible if p not in ['self', 'kwargs', None]]
    return possible


def get_guidance_params(model, guidance_name: str = 'Default') -> set[str]:
    """Guidance parameters that reach the pipeline: guidance_scale, true_cfg_scale, guidance_rescale and negative_prompt among its call
    parameters, plus on a modular pipeline with a guider the guidance_scale, guidance_rescale, start and stop the chosen guider takes."""
    from modules import modular
    params = set(get_params(model)) & {'guidance_scale', 'true_cfg_scale', 'guidance_rescale', 'negative_prompt'}
    if modular.is_modular(model) and modular.is_guider(model):
        from modules import modular_guiders
        guider_cls = modular_guiders.guider_class(model, guidance_name)
        if guider_cls is not None:
            params |= set(inspect.signature(guider_cls.__init__).parameters) & {'guidance_scale', 'guidance_rescale', 'start', 'stop'}
    return params


def get_defaults(model, kwargs):
    remove = ['return_dict', 'output_type', 'num_images_per_prompt', 'callback', 'callback_on_step_end_tensor_inputs']
    default_cfg = 0
    try:
        model_name = model.sd_checkpoint_info.name or model.sd_model_checkpoint
    except Exception:
        model_name = "unknown"
    try:
        defaults = {}
        if hasattr(model, 'blocks') and hasattr(model.blocks, 'inputs'):
            for input_param in model.blocks.inputs:
                if input_param.name is None:
                    continue
                if input_param.default is None:
                    continue
                if input_param.name in kwargs or input_param.name in remove:
                    continue
                defaults[input_param.name] = input_param.default

        if not defaults:
            signature = inspect.signature(type(model).__call__, follow_wrapped=True)
            defaults = {k: v.default for k, v in signature.parameters.items() if v.default is not inspect.Parameter.empty and v.default is not None} # get all defaults

        defaults = {k: v for k, v in defaults.items() if k not in kwargs} # only log defaults that are not already set by kwargs
        defaults = {k: v for k, v in defaults.items() if k not in remove} # remove common args that are not useful to log
        log.debug(f'Pipeline: cls={model.__class__.__name__} model="{model_name}" defaults={defaults}')
        default_cfg = defaults.get('guidance_scale', 0)
    except Exception as e:
        log.error(f'Pipeline defaults: {e}')
    try:
        is_turbo = getattr(getattr(model, 'config', None), 'is_distilled', False) or 'turbo' in model_name.lower()
        if is_turbo and default_cfg > 1:
            log.warning(f'Pipeline: cls={model.__class__.__name__} model="{model_name}" type=turbo default guidance={default_cfg}')
    except Exception:
        pass


def set_pipeline_args(p, model, prompts:list, negative_prompts:list, prompts_2:list | None=None, negative_prompts_2:list | None=None, prompt_attention:str | None=None, desc:str | None='', **kwargs):
    t0 = time.time()
    shared.sd_model = sd_models.apply_balanced_offload(shared.sd_model)
    argsid = shared.state.begin('Params')
    apply_circular(p.tiling, model)
    args = {}
    has_vae = hasattr(model, 'vae') or (hasattr(model, 'pipe') and hasattr(model.pipe, 'vae'))
    cls = model.__class__.__name__
    if hasattr(model, 'pipe') and not hasattr(model, 'no_recurse'): # recurse
        model = model.pipe
        has_vae = has_vae or hasattr(model, 'vae')
    # Wan 2.2 MoE: apply the high/low-noise expert boundary at generation time so it is tunable without
    # a reload. Both experts resident (transformer + transformer_2) is the combined stage; single-expert
    # stages keep their load-time boundary. -1 means use the value the checkpoint shipped with.
    if getattr(model, 'transformer', None) is not None and getattr(model, 'transformer_2', None) is not None and getattr(getattr(model, 'config', None), 'boundary_ratio', None) is not None and hasattr(model, 'register_to_config'):
        if not hasattr(model, 'wan_boundary_default'):
            model.wan_boundary_default = model.config.boundary_ratio
        boundary_target = shared.opts.model_wan_boundary if shared.opts.model_wan_boundary >= 0 else model.wan_boundary_default
        if boundary_target is not None and model.config.boundary_ratio != boundary_target:
            model.register_to_config(boundary_ratio=boundary_target)
    if hasattr(model, "set_progress_bar_config"):
        if disable_pbar:
            model.set_progress_bar_config(bar_format='Progress {rate_fmt}{postfix} {bar:15} {percentage:3.0f}% {n_fmt}/{total_fmt} {elapsed} {remaining} ' + '\x1b[38;5;71m' + desc, ncols=120, colour='#327fba', disable=disable_pbar)
        else:
            model.set_progress_bar_config(bar_format='Progress {rate_fmt}{postfix} {bar:15} {percentage:3.0f}% {n_fmt}/{total_fmt} {elapsed} {remaining} ' + '\x1b[38;5;71m' + desc, ncols=120, colour='#327fba')

    possible = get_params(model)

    pinned = network_pdd.pin(p, model) # installed parallel-decoding heads fix the step count and schedule
    if pinned is not None and 'num_inference_steps' in possible:
        kwargs['num_inference_steps'] = pinned

    debug_log(f'Pipeline: cls={cls} possible={possible}')
    steps = kwargs.get("num_inference_steps", None) or len(getattr(p, 'timesteps', ['1']))
    clip_skip = kwargs.pop("clip_skip", 1)

    prompt_attention, args = set_prompt(p, args, possible, cls, prompt_attention, steps, clip_skip, prompts, negative_prompts, prompts_2, negative_prompts_2)

    if 'clip_skip' in possible:
        if clip_skip == 1:
            pass # clip_skip = None
        else:
            args['clip_skip'] = clip_skip - 1

    if 'complex_human_instruction' in possible:
        chi = shared.opts.te_complex_human_instruction
        p.extra_generation_params["CHI"] = chi
        if not chi:
            args['complex_human_instruction'] = None
    if 'use_resolution_binning' in possible:
        args['use_resolution_binning'] = False
    if 'use_mask_in_transformer' in possible:
        args['use_mask_in_transformer'] = shared.opts.te_use_mask

    sched_timesteps = getattr(p, 'schedulers_timesteps', None)
    if sched_timesteps is None:
        sched_timesteps = shared.opts.schedulers_timesteps
    timesteps = re.split(',| ', sched_timesteps)
    if len(timesteps) > 2:
        if ('timesteps' in possible) and hasattr(model.scheduler, 'set_timesteps') and ("timesteps" in set(inspect.signature(model.scheduler.set_timesteps).parameters.keys())):
            p.timesteps = [int(x) for x in timesteps if x.isdigit()]
            p.steps = len(timesteps)
            args['timesteps'] = p.timesteps
            log.debug(f'Sampler: steps={len(p.timesteps)} timesteps={p.timesteps}')
        elif ('sigmas' in possible) and hasattr(model.scheduler, 'set_timesteps') and ("sigmas" in set(inspect.signature(model.scheduler.set_timesteps).parameters.keys())):
            p.timesteps = [float(x)/1000.0 for x in timesteps if x.isdigit()]
            p.steps = len(p.timesteps)
            args['sigmas'] = p.timesteps
            log.debug(f'Sampler: steps={len(p.timesteps)} sigmas={p.timesteps}')
        else:
            log.warning(f'Sampler: cls={model.scheduler.__class__.__name__} timesteps not supported')

    if hasattr(model, 'scheduler') and hasattr(model.scheduler, 'noise_sampler_seed') and hasattr(model.scheduler, 'noise_sampler'):
        model.scheduler.noise_sampler = None # noise needs to be reset instead of using cached values
        model.scheduler.noise_sampler_seed = p.seeds # some schedulers have internal noise generator and do not use pipeline generator

    if ('seed' in possible) and (p.seed is not None) and (p.seed > -1):
        args['seed'] = p.seed
    if ('noise_sampler_seed' in possible) and (p.seeds is not None):
        args['noise_sampler_seed'] = p.seeds
    if ('guidance_scale' in possible) and (p.cfg_scale is not None) and (p.cfg_scale > -1):
        args['guidance_scale'] = p.cfg_scale
    if ('img_guidance_scale' in possible) and hasattr(p, 'cfg_image') and (p.cfg_image is not None) and (p.cfg_image > -1):
        args['img_guidance_scale'] = p.cfg_image

    if getattr(getattr(model, 'config', None), 'is_distilled', False) and args.get('guidance_scale', 0) > 1 and not getattr(p, 'distilled_warned', False):
        log.warning(f'Pipeline: cls={model.__class__.__name__} distilled=True cfg_scale={args["guidance_scale"]} ignored, forced to 1')
        p.distilled_warned = True

    if 'generator' in possible:
        generator = get_generator(p)
        args['generator'] = generator
    else:
        generator = None
    if 'latents' in possible and getattr(p, "init_latent", None) is not None:
        if sd_models.get_diffusers_task(model) == sd_models.DiffusersTaskType.TEXT_2_IMAGE:
            args['latents'] = p.init_latent
    if 'output_type' in possible:
        if not has_vae:
            kwargs['output_type'] = 'np' # only set latent if model has vae

    # model specific
    if 'Kandinsky' in model.__class__.__name__ or 'Cosmos2' in model.__class__.__name__ or 'OmniGen2' in model.__class__.__name__:
        kwargs['output_type'] = 'np' # only set latent if model has vae
    if model.__class__.__name__.startswith('Wan') and 'video' not in p.ops:
        # Image passes need decoded single frames, independent of the loading route.
        kwargs['num_frames'] = 1
        kwargs['output_type'] = 'np'
    if 'StableCascade' in model.__class__.__name__:
        kwargs.pop("num_inference_steps") # remove
        if 'prior_num_inference_steps' in possible:
            args["prior_num_inference_steps"] = p.steps
            args["num_inference_steps"] = p.refiner_steps
        if 'prior_guidance_scale' in possible and (p.cfg_scale is not None) and (p.cfg_scale > -1):
            args["prior_guidance_scale"] = p.cfg_scale
        if 'decoder_guidance_scale' in possible and (p.cfg_image is not None) and (p.cfg_image > -1):
            args["decoder_guidance_scale"] = p.cfg_image
    if 'Flex2' in model.__class__.__name__:
        if len(getattr(p, 'init_images', [])) > 0:
            args['inpaint_image'] = p.init_images[0] if isinstance(p.init_images, list) else p.init_images
            args['inpaint_mask'] = Image.new('L', args['inpaint_image'].size, int(p.denoising_strength * 255))
            args['control_image'] = args['inpaint_image'].convert('L').convert('RGB') # will be interpreted as depth
            args['control_strength'] = p.denoising_strength
            args['width'] = p.width
            args['height'] = p.height
    if 'WanVACEPipeline' in model.__class__.__name__:
        if isinstance(args['prompt'], list):
            args['prompt'] = args['prompt'][0] if len(args['prompt']) > 0 else ''
        if isinstance(args.get('negative_prompt', None), list):
            args['negative_prompt'] = args['negative_prompt'][0] if len(args['negative_prompt']) > 0 else ''
        if isinstance(args['generator'], list) and len(args['generator']) > 0:
            args['generator'] = args['generator'][0]
    if 'MiniMaxH3' in model.__class__.__name__:
        if isinstance(args.get('prompt', None), list): # packs one request into one sequence, str only
            args['prompt'] = args['prompt'][0] if len(args['prompt']) > 0 else ''
        if not str(args.get('prompt', '') or '').strip():
            args['prompt'] = ' ' # an empty prompt tokenizes to zero tokens, which the conditioner cannot reshape
        args.pop('negative_prompt', None) # guidance-distilled, no negative prompt
        if isinstance(args.get('generator', None), list) and len(args['generator']) > 0:
            args['generator'] = args['generator'][0] # >1-element list breaks the audio noise draw
    if sd_models.takes_single_prompt(model):
        if isinstance(args.get('prompt', None), list) and len(args['prompt']) > 1 and 'num_images_per_prompt' in possible: # the text encoder step takes one prompt per call
            args['num_images_per_prompt'] = len(args['prompt'])
        for key in ('prompt', 'negative_prompt'):
            if isinstance(args.get(key, None), list):
                if len(set(args[key])) > 1:
                    log.warning(f'Pipeline: cls={model.__class__.__name__} {key} differs within the batch, every image gets the first: batch={len(args[key])}')
                args[key] = args[key][0] if len(args[key]) > 0 else ''
        if not args.get('negative_prompt', None):
            args.pop('negative_prompt', None) # an empty negative is omitted, the base text encoder warns about one it will not use
    if any(isinstance(n, str) and n.strip() for n in (negative_prompts or [])) and not any(k.startswith('negative_prompt') for k in args) and not getattr(p, 'negative_warned', False):
        log.warning(f'Pipeline: cls={model.__class__.__name__} negative prompt ignored, the pipeline takes none')
        p.negative_warned = True

    # set callbacks
    if 'prior_callback_steps' in possible:  # Wuerstchen / Cascade
        args['prior_callback_steps'] = 1
    elif 'callback_steps' in possible:
        args['callback_steps'] = 1

    set_callbacks_p(p)
    attention_context.new_pass(steps)
    if 'prior_callback_on_step_end' in possible: # Wuerstchen / Cascade
        args['prior_callback_on_step_end'] = diffusers_callback
        if 'prior_callback_on_step_end_tensor_inputs' in possible:
            args['prior_callback_on_step_end_tensor_inputs'] = ['latents']
    elif 'callback_on_step_end' in possible:
        args['callback_on_step_end'] = diffusers_callback
        if 'callback_on_step_end_tensor_inputs' in possible:
            if 'HiDreamImage' in model.__class__.__name__: # uses prompt_embeds_t5 and prompt_embeds_llama3 instead
                args['callback_on_step_end_tensor_inputs'] = model._callback_tensor_inputs # pylint: disable=protected-access
            elif 'prompt_embeds' in possible and 'negative_prompt_embeds' in possible and hasattr(model, '_callback_tensor_inputs'):
                args['callback_on_step_end_tensor_inputs'] = model._callback_tensor_inputs # pylint: disable=protected-access
            else:
                args['callback_on_step_end_tensor_inputs'] = ['latents']
    elif 'callback' in possible:
        args['callback'] = diffusers_callback_legacy

    if 'image' in kwargs and kwargs['image'] is not None:
        if isinstance(kwargs['image'], list) and len(kwargs['image']) > 0 and isinstance(kwargs['image'][0], Image.Image):
            p.init_images = kwargs['image']
        elif isinstance(kwargs['image'], Image.Image):
            p.init_images = [kwargs['image']]
        elif isinstance(kwargs['image'], torch.Tensor):
            p.init_images = kwargs['image']

    # handle remaining args
    for arg in kwargs:
        if arg in possible: # add kwargs
            if type(kwargs[arg]) == float or type(kwargs[arg]) == int:
                if kwargs[arg] <= -1: # skip -1 as default value
                    continue
            if kwargs[arg] is None: # skip None values
                continue
            args[arg] = kwargs[arg]

    # optional preprocess
    if hasattr(model, 'preprocess') and callable(model.preprocess):
        model.preprocess(p, args)

    # handle task specific args
    if sd_models.get_diffusers_task(model) == sd_models.DiffusersTaskType.MODULAR:
        task_kwargs = task_modular_kwargs(p, model)
    else:
        task_kwargs = task_specific_kwargs(p, model)

    pipe_args = getattr(p, 'task_args', {})
    model_args = getattr(model, 'task_args', {})
    task_kwargs.update(pipe_args or {})
    task_kwargs.update(model_args or {})
    if ('image' in task_kwargs) and ('image' not in possible) and ('images' in possible): # JoyImageEditPlusPipeline and GoogleNanoBananaPipeline take the list as images
        task_kwargs['images'] = task_kwargs.pop('image')
    if ('mask_image' in task_kwargs) and ('mask_image' not in possible) and ('mask' in possible): # BriaFibo2Pipeline takes the inpaint mask as mask
        task_kwargs['mask'] = task_kwargs.pop('mask_image')
    if debug_enabled:
        debug_log(f'Process task args: {task_kwargs}')
    for k, v in task_kwargs.items():
        if k in possible:
            args[k] = v
        else:
            debug_log(f'Process unknown task args: {k}={v}')

    # handle cross-attention args
    cross_attention_args = getattr(p, 'cross_attention_kwargs', {})
    if debug_enabled:
        debug_log(f'Process cross-attention args: {cross_attention_args}')
    for k, v in cross_attention_args.items():
        if args.get('cross_attention_kwargs', None) is None:
            args['cross_attention_kwargs'] = {}
        args['cross_attention_kwargs'][k] = v

    # handle missing resolution
    if args.get('image', None) is not None and ('width' not in args or 'height' not in args):
        if 'width' in possible and 'height' in possible:
            vae_scale_factor = sd_vae.get_vae_scale_factor(model, init_image=True)
            if isinstance(args['image'], torch.Tensor) or isinstance(args['image'], np.ndarray):
                if args['image'].shape[-1] == 3: # nhwc
                    args['width'] = args['image'].shape[-2]
                    args['height'] = args['image'].shape[-3]
                elif args['image'].shape[-3] == 3: # nchw
                    args['width'] = args['image'].shape[-1]
                    args['height'] = args['image'].shape[-2]
                else: # assume latent
                    args['width'] = vae_scale_factor * args['image'].shape[-1]
                    args['height'] = vae_scale_factor * args['image'].shape[-2]
            elif isinstance(args['image'], Image.Image):
                args['width'] = args['image'].width
                args['height'] = args['image'].height
            elif isinstance(args['image'][0], torch.Tensor) or isinstance(args['image'][0], np.ndarray):
                args['width'] = vae_scale_factor * args['image'][0].shape[-1]
                args['height'] = vae_scale_factor * args['image'][0].shape[-2]
            else:
                args['width'] = vae_scale_factor * math.ceil(args['image'][0].width / vae_scale_factor)
                args['height'] = vae_scale_factor * math.ceil(args['image'][0].height / vae_scale_factor)
    if 'max_area' in possible and 'width' in args and 'height' in args and 'max_area' not in args:
        args['max_area'] = args['width'] * args['height']

    # handle implicit controlnet
    if ('control_image' in possible) and ('control_image' not in args) and ('image' in args):
        if sd_models.get_diffusers_task(model) != sd_models.DiffusersTaskType.MODULAR:
            debug_log('Process: set control image')
            args['control_image'] = args['image']

    sd_hijack_hypertile.hypertile_set(p, hr=len(getattr(p, 'init_images', [])) > 0)

    get_defaults(model, args)

    # debug info
    clean = args.copy()
    clean.pop('cross_attention_kwargs', None)
    clean.pop('callback', None)
    clean.pop('callback_steps', None)
    clean.pop('callback_on_step_end', None)
    clean.pop('callback_on_step_end_tensor_inputs', None)
    if 'prompt' in clean and clean['prompt'] is not None:
        clean['prompt'] = len(clean['prompt'])
    if 'negative_prompt' in clean and clean['negative_prompt'] is not None:
        clean['negative_prompt'] = len(clean['negative_prompt'])
    if generator is not None:
        clean['generator'] = f'{generator[0].device}:{[g.initial_seed() for g in generator]}'
    clean['parser'] = prompt_attention
    clean['ref'] = sd_models.get_max_condition_images(model) > 0
    for k, v in clean.copy().items():
        if v is None:
            clean[k] = None
        elif isinstance(v, torch.Tensor) or isinstance(v, np.ndarray):
            clean[k] = v.shape
        elif isinstance(v, list) and len(v) > 0 and (isinstance(v[0], torch.Tensor) or isinstance(v[0], np.ndarray)):
            clean[k] = [x.shape for x in v]
        elif isinstance(v, list) and len(v) > 0 and hasattr(v[0], 'kind'): # media references carry decoded frames and waveforms
            clean[k] = [getattr(x, 'kind', type(x).__name__) for x in v]
        elif not debug_enabled and k.endswith('_embeds'):
            del clean[k]
            clean['prompt'] = 'embeds'
    task = str(sd_models.get_diffusers_task(model)).replace('DiffusersTaskType.', '')
    log.info(f'{desc}: pipeline={model.__class__.__name__} task={task} batch={p.iteration + 1}/{p.n_iter}x{p.batch_size} set={clean}')

    if p.hdr_clamp or p.hdr_maximize or p.hdr_brightness != 0 or p.hdr_color != 0 or p.hdr_sharpen != 0:
        log.debug(f'HDR: clamp={p.hdr_clamp} maximize={p.hdr_maximize} brightness={p.hdr_brightness} color={p.hdr_color} sharpen={p.hdr_sharpen} threshold={p.hdr_threshold} boundary={p.hdr_boundary} max={p.hdr_max_boundary} center={p.hdr_max_center}')
    if shared.cmd_opts.profile:
        t1 = time.time()
        log.debug(f'Profile: pipeline args: {t1-t0:.2f}')
    if debug_enabled:
        debug_log(f'Process pipeline args: {args}')

    _args = {}
    for k, v in args.items(): # pipeline may modify underlying args
        if isinstance(v, Image.Image):
            _args[k] = v.copy()
        elif (isinstance(v, list) and len(v) > 0 and isinstance(v[0], Image.Image)):
            _args[k] = [i.copy() for i in v]
        else:
            _args[k] = v

    shared.state.end(argsid)
    return _args
