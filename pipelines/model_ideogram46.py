import diffusers
import transformers
import torch
from modules import shared, devices, sd_models, model_quant, sd_hijack_te, sd_hijack_vae
from modules.logger import log
from pipelines import generic
from pipelines.ideogram import IDEOGRAM46_SPEC


class PromptEnhancerModule(torch.nn.Module):
    _supports_group_offloading = False # autoregressive generation re-enters forward for every token

    def __init__(self, pipeline: diffusers.ModularPipeline, shared_text_encoder: torch.nn.Module | None = None):
        super().__init__()
        object.__setattr__(self, '_pipeline', pipeline)
        self.inner_modules = torch.nn.ModuleDict({
            name: component for name, component in pipeline.components.items()
            if isinstance(component, torch.nn.Module) and component is not shared_text_encoder
        })

    @property
    def text_encoder(self):
        return self._pipeline.text_encoder

    def forward(self, *args, **kwargs):
        return self._pipeline(*args, **kwargs)


class Ideogram46Pipeline(diffusers.Ideogram46Pipeline): # wrapper that adds the upsampler as an optional component
    _optional_components = [*diffusers.Ideogram46Pipeline._optional_components, 'upsampler']

    def __init__(self, scheduler, vae, text_encoder, tokenizer, transformer, min_image_side: int = 256,
                 mu: float = 1.25, std: float = 2.25, alpha: float = 0.25, max_sequence_length: int = 2048,
                 upsampler: PromptEnhancerModule | None = None):
        super().__init__(
            scheduler=scheduler,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            transformer=transformer,
            min_image_side=min_image_side,
            mu=mu,
            std=std,
            alpha=alpha,
            max_sequence_length=max_sequence_length,
        )
        self.register_modules(upsampler=upsampler)


def prompt_enhance(prompt: str) -> str: # triggered by hijack_encode_prompt
    if not shared.opts.model_ideogram4_enable_pe:
        return prompt
    import time
    if not hasattr(shared.sd_model, "upsampler"):
        init_prompt_enhancer(shared.sd_model)
    t0 = time.time()
    upsampler: PromptEnhancerModule = shared.sd_model.upsampler
    try:
        upsampler.text_encoder.enable_adapters()
        upsampled_prompt = upsampler(prompt=prompt, output="prompt")
    finally:
        upsampler.text_encoder.disable_adapters()
    t1 = time.time()
    log.debug(f'Encode: enhance original="{prompt}" time={t1 - t0:.2f}')
    return upsampled_prompt


def offload_prompt_enhancer(embeddings):
    sd_models.offload_ondemand(shared.sd_model, include=['text_encoder', 'upsampler'], reason='text encode')
    return embeddings


def init_prompt_enhancer(pipe: Ideogram46Pipeline, diffusers_load_config=None):
    if pipe is None or not hasattr(pipe, "text_encoder"):
        return
    from peft.tuners.tuners_utils import cast_adapter_dtype

    if diffusers_load_config is None:
        diffusers_load_config = {}
    pipe.text_encoder._supports_group_offloading = False # pylint: disable=protected-access
    upsampler_repo_id = "ideogram-ai/Ideogram-4.6-dev-prompt-enhancer"
    pe_load_args, _ = model_quant.get_dit_args(diffusers_load_config, module='TE', device_map=True, allow_quant=False)
    log.debug(f'Load model: upsampler="{upsampler_repo_id}" text_encoder=shared quant={getattr(pipe.text_encoder, "quantization_method", None)} args={pe_load_args}')
    upsampler = diffusers.ModularPipeline.from_pretrained(
        upsampler_repo_id,
        trust_remote_code=True,
        cache_dir=shared.opts.hfcache_dir,
        **pe_load_args,
    )
    upsampler.update_components(text_encoder=pipe.text_encoder)
    upsampler.load_components(dtype=devices.dtype, cache_dir=shared.opts.hfcache_dir, trust_remote_code=True)

    lora_repo_id = "ideogram-ai/Ideogram-4.6-dev"
    log.debug(f'Load model: magic_prompt="{lora_repo_id}/magic_prompt_lora"')
    lora = {"adapter_name": "magic_prompt", "adapter_kwargs": {"subfolder": "magic_prompt_lora", "cache_dir": shared.opts.hfcache_dir}}
    upsampler.text_encoder.load_adapter(lora_repo_id, **lora)
    cast_adapter_dtype(upsampler.text_encoder, "magic_prompt")
    upsampler.text_encoder.load_adapter(lora_repo_id, **lora, hotswap=True)

    pipe.register_modules(upsampler=PromptEnhancerModule(upsampler, shared_text_encoder=pipe.text_encoder))
    pipe.before_prompt_encode = prompt_enhance
    pipe.after_prompt_encode = offload_prompt_enhancer
    del upsampler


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

    pipe = Ideogram46Pipeline.from_pretrained(
        repo_id,
        cache_dir=shared.opts.diffusers_dir,
        transformer=transformer,
        text_encoder=text_encoder,
        **load_args,
    )

    if shared.opts.model_ideogram4_enable_pe:
        init_prompt_enhancer(pipe, diffusers_load_config)

    pipe.task_args = {'output_type': 'np'}
    pipe.max_condition_images = 5

    diffusers.pipelines.auto_pipeline.AUTO_TEXT2IMAGE_PIPELINES_MAPPING['ideogram46'] = Ideogram46Pipeline
    diffusers.pipelines.auto_pipeline.AUTO_IMAGE2IMAGE_PIPELINES_MAPPING['ideogram46'] = Ideogram46Pipeline

    del transformer, text_encoder
    sd_hijack_te.init_hijack(pipe)
    sd_hijack_vae.init_hijack(pipe)
    devices.torch_gc(force=True, reason='load')
    return pipe
