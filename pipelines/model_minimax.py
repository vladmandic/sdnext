import diffusers
from modules import shared, devices, sd_models
from modules.logger import log


def load_minimax(checkpoint_info, diffusers_load_config = None, workflow: str | None = None):
    from modules.video_models import video_load
    from modules.modular_load import load_modular_pipe
    repo_id = sd_models.path_to_repo(checkpoint_info)
    sd_models.hf_auth_check(checkpoint_info)
    if repo_id is None or repo_id.lower() == 'none':
        return None

    offline_args = {'local_files_only': True} if shared.opts.offline_mode else {}
    workflow = (workflow or getattr(checkpoint_info, 'subfolder', None) or 'fl2va').lower() # one repo holds both checkpoint partitions; reference entries select ref2va via the subfolder tag
    log.debug(f'Load model: type=MiniMaxH3 repo="{repo_id}" workflow={workflow} offload={shared.opts.diffusers_offload_mode} dtype={devices.dtype}')

    loaded = {}
    if 'nunchaku-lite' in repo_id.lower():
        from pipelines.minimax.minimax_nunchaku import load_nunchaku
        transformer = load_nunchaku(repo_id, load_config=diffusers_load_config)
        if transformer is not None:
            loaded['transformer'] = transformer
        repo_id = 'OzzyGT/MiniMax_H3_sdnq_dynamic_4bit' # nunchaku repo does not contain non-transformer modules
    from modules.modular_load import modular_cache_dir
    from pipelines.minimax.minimax_vae import load_vae
    loaded['vae'] = load_vae(repo_id, modular_cache_dir(True), offline_args=offline_args)

    sd_models.warn_group_offload(min_vram=20)
    repo_cls = diffusers.MiniMaxH3ModularPipeline
    pipe = load_modular_pipe(
        repo_cls,
        repo_id,
        workflow=workflow,
        offline_args=offline_args,
        base=True,
        load_config=diffusers_load_config,
        loaded=loaded,
    )
    if pipe is None:
        return None

    pipe.sd_checkpoint_info = checkpoint_info
    pipe.is_video = True
    pipe.sdnext_force_offload = True # very large model, so each stage ends with an on-demand offload sweep
    if hasattr(pipe, 'min_duration') and hasattr(pipe, 'fps'):
        pipe.sdnext_supported_min_frames = int(pipe.min_duration * pipe.fps) # fresh pipes report the true floor; still mode gates per instance

    video_load.loaded_model = None # image-path load invalidates the video tab's name cache
    if hasattr(pipe, 'vae') and hasattr(pipe.vae, 'enable_tiling'):
        pipe.vae.enable_tiling()

    from pipelines.minimax.minimax_latents import unpack_latents
    pipe.custom_unpack_latents = unpack_latents # add a helper to unpack the video latents from the block state
    devices.torch_gc(force=True, reason='load')
    return pipe


def load_minimax_image(checkpoint_info, diffusers_load_config = None):
    from modules.modular_load import load_modular_pipe
    repo_id = sd_models.path_to_repo(checkpoint_info)
    sd_models.hf_auth_check(checkpoint_info)

    offline_args = {'local_files_only': True} if shared.opts.offline_mode else {}
    log.debug(f'Load model: type=MiniMaxH3Image repo="{repo_id}" offload={shared.opts.diffusers_offload_mode} dtype={devices.dtype}')
    if repo_id is None or repo_id.lower() == 'none':
        return None
    sd_models.warn_group_offload(min_vram=20)
    pipe = load_modular_pipe(
        diffusers.MiniMaxH3ImageModularPipeline,
        repo_id,
        offline_args=offline_args,
        base=True,
        load_config=diffusers_load_config,
    )
    if pipe is None:
        return None

    pipe.sd_checkpoint_info = checkpoint_info
    pipe.sdnext_force_offload = True # very large model, so each stage ends with an on-demand offload sweep
    pipe.num_timesteps = len(pipe.config.sample_sigmas) - 1 # the sampling grid is fixed, one output head per step
    pipe.max_condition_images = 16 # references keep their own resolution, the request sets the output size
    from pipelines.minimax.minimax_latents import unpack_image_latents
    pipe.custom_unpack_latents = unpack_image_latents # live previews need the packed rows back in latent shape
    devices.torch_gc(force=True, reason='load')
    return pipe


def load_p_h3_image(checkpoint_info, diffusers_load_config = None):
    from modules.modular_load import load_modular_pipe, modular_cache_dir
    repo_id = sd_models.path_to_repo(checkpoint_info)
    sd_models.hf_auth_check(checkpoint_info)

    offline_args = {'local_files_only': True} if shared.opts.offline_mode else {}
    repo_cls = getattr(diffusers, 'PImageOSSModularPipeline', None) or getattr(diffusers, 'PH3ImageModularPipeline', None)
    log.debug(f'Load model: type=PH3Image repo="{repo_id}" cls={repo_cls} offload={shared.opts.diffusers_offload_mode} dtype={devices.dtype}')
    if repo_id is None or repo_id.lower() == 'none':
        return None
    repo_cls = getattr(diffusers, 'PImageOSSModularPipeline', None) or getattr(diffusers, 'PH3ImageModularPipeline', None)
    if repo_cls is None:
        log.error(f'Load model: type=PH3Image repo="{repo_id}" pipeline class not found: diffusers too old')
        return None

    sd_models.warn_group_offload(min_vram=20)
    config_pipe = diffusers.ModularPipeline.from_pretrained(
        repo_id,
        cache_dir=modular_cache_dir(True),
        **offline_args,
    )
    blocks = config_pipe.blocks
    blocks.sub_blocks.pop('prompt_upsampler', None)
    del config_pipe

    pipe = load_modular_pipe(
        repo_cls,
        repo_id,
        blocks=blocks,
        offline_args=offline_args,
        base=True,
        load_config=diffusers_load_config,
    )
    if pipe is None:
        return None

    pipe.sd_checkpoint_info = checkpoint_info
    pipe.sdnext_force_offload = True # very large model, so each stage ends with an on-demand offload sweep
    pipe.num_timesteps = len(pipe.config.sample_sigmas) - 1
    pipe.max_condition_images = 8
    from pipelines.minimax.minimax_latents import unpack_p_h3_image_latents
    pipe.custom_unpack_latents = unpack_p_h3_image_latents # live previews need the packed rows back in latent shape
    devices.torch_gc(force=True, reason='load')
    return pipe
