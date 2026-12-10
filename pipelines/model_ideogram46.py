import diffusers
import transformers
from modules import shared, devices, sd_models, model_quant, sd_hijack_te, sd_hijack_vae
from modules.logger import log
from pipelines import generic
from pipelines.ideogram import IDEOGRAM46_SPEC


def load_ideogram46(checkpoint_info, diffusers_load_config=None):
    if diffusers_load_config is None:
        diffusers_load_config = {}
    repo_id = sd_models.path_to_repo(checkpoint_info)
    sd_models.hf_auth_check(checkpoint_info)
    load_args, _ = model_quant.get_dit_args(diffusers_load_config)
    log.debug(f'Load model: type=Ideogram46 repo="{repo_id}" offload={shared.opts.diffusers_offload_mode} dtype={devices.dtype} args={load_args}')
    if repo_id is None or repo_id.lower() == 'none':
        return None

    transformer = generic.load_transformer(
        repo_id,
        cls_name=diffusers.Ideogram46Transformer2DModel,
        load_config=diffusers_load_config,
        native_spec=IDEOGRAM46_SPEC,
    )
    text_encoder = generic.load_text_encoder(
        repo_id,
        cls_name=transformers.Qwen3VLModel,
        load_config=diffusers_load_config,
    )
    if transformer is None or text_encoder is None:
        log.error(f'Load model: type=Ideogram46 repo="{repo_id}" transformer={transformer is not None} text_encoder={text_encoder is not None}')
        return None

    pipe = diffusers.Ideogram46Pipeline.from_pretrained(
        repo_id,
        cache_dir=shared.opts.diffusers_dir,
        transformer=transformer,
        text_encoder=text_encoder,
        **load_args,
    )
    pipe.task_args = {'output_type': 'np'}
    pipe.max_condition_images = 1

    diffusers.pipelines.auto_pipeline.AUTO_TEXT2IMAGE_PIPELINES_MAPPING['ideogram46'] = diffusers.Ideogram46Pipeline
    diffusers.pipelines.auto_pipeline.AUTO_IMAGE2IMAGE_PIPELINES_MAPPING['ideogram46'] = diffusers.Ideogram46Pipeline

    del transformer, text_encoder
    sd_hijack_te.init_hijack(pipe)
    sd_hijack_vae.init_hijack(pipe)
    devices.torch_gc(force=True, reason='load')
    return pipe
