import torch
from PIL import Image

from modules import shared, devices, sd_models
from modules.logger import log
from modules.sd_offload_aux import register_aux, deregister_aux, move_aux_to_gpu, offload_aux


MODEL_REPO = 'pixai-labs/pixai-tagger-v1.0'

model = None
processor = None


def load():
    global model, processor  # pylint: disable=global-statement
    if model is None:
        import transformers
        loaded_model = transformers.AutoModel.from_pretrained(
            MODEL_REPO,
            trust_remote_code=True,
            cache_dir=shared.opts.hfcache_dir,
            torch_dtype=devices.dtype,
            use_safetensors=True,
            low_cpu_mem_usage=True,
            local_files_only=shared.opts.offline_mode,
        )
        loaded_processor = transformers.AutoImageProcessor.from_pretrained(
            MODEL_REPO,
            trust_remote_code=True,
            cache_dir=shared.opts.hfcache_dir,
            local_files_only=shared.opts.offline_mode,
        )
        loaded_model.eval()
        model = loaded_model
        processor = loaded_processor
        register_aux('pixai', loaded_model, unload_callback=unload)
        log.info(f'LLM: type=vlm model="PixAI Tagger v1.0" repo="{MODEL_REPO}" tags={len(loaded_model.config.tags)}')
    move_aux_to_gpu('pixai')


def unload():
    global model, processor  # pylint: disable=global-statement
    if model is not None:
        log.debug('PixAI Tagger unload')
        deregister_aux('pixai')
        sd_models.move_model(model, devices.cpu, force=True)
        model = None
        processor = None
        devices.torch_gc(force=True)


def predict(image: Image.Image) -> str:
    load()
    try:
        inputs = processor(images=image, return_tensors='pt')
        pixel_values = inputs['pixel_values'].to(device=devices.device, dtype=devices.dtype)
        with devices.llm_context():
            probabilities = model(pixel_values).sigmoid()[0].float().cpu()
    finally:
        offload_aux('pixai')

    tags = model.config.tags
    thresholds = model.config.category_best_threshold
    selected = []
    start = 0
    for category, count in model.config.tags_split:
        category_probabilities = probabilities[start:start + count]
        for index in torch.nonzero(category_probabilities > thresholds[category]).flatten().tolist():
            selected.append((tags[start + index], category_probabilities[index].item()))
        start += count
    selected.sort(key=lambda item: item[1], reverse=True)

    if shared.opts.tagger_show_scores:
        return ', '.join(f'{tag}:{score:.2f}' for tag, score in selected)
    return ', '.join(tag for tag, _ in selected)
