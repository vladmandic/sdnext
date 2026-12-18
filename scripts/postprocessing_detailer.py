import numpy as np
from PIL import Image
from modules import scripts_postprocessing, shared
from modules.logger import log


def matching_processed_result(source):
    from modules import processing
    processed = processing.processed
    if processed is None or not processed.images or not isinstance(processed.images[-1], Image.Image):
        return None
    if not np.array_equal(np.asarray(processed.images[-1].convert('RGB')), np.asarray(source.convert('RGB'))):
        return None
    return processed


def sync_processed_result(source, image, raw):
    processed = matching_processed_result(source)
    if processed is None:
        return
    processed.images[-1] = image
    if raw is not None and isinstance(processed.raw, list) and processed.raw:
        processed.raw[-1] = raw


class ScriptPostprocessingDetailer(scripts_postprocessing.ScriptPostprocessing):
    name = "Detailer"
    order = 15000

    def ui(self):
        # The detailer accordion (built by yolo.ui) now contains the Sampler sub-accordion too, so for 'extras'
        # it returns a 7th element: a dict of the sampler-block controls. Spread it into the control map; their
        # values are stamped onto the synthetic p in process()/make_processing(), applying to this pass only.
        enabled, prompt, negative, steps, strength, resolution, classes, sampler_block = shared.detailer.ui('extras')
        return {
            "enabled": enabled,
            "prompt": prompt,
            "negative": negative,
            "steps": steps,
            "strength": strength,
            "resolution": resolution,
            "classes": classes,
            **sampler_block,
        }

    def process(self, pp: scripts_postprocessing.PostprocessedImage, # pylint: disable=arguments-differ
                enabled=False, prompt='', negative='', steps=10, strength=0.3, resolution=1024, classes='',
                sampler='Default', prediction='default', shift=3.0, cfg_scale=6.0, options=None, seed=-1):
        if not enabled:
            return pp
        if pp.image is None:
            return pp
        if not shared.sd_loaded:
            log.warning('Detailer postprocess: SD model not loaded')
            pp.info["Detailer"] = "skipped (SD model not loaded)"
            return pp
        if shared.sd_model is None or not hasattr(shared.sd_model, 'sd_checkpoint_info'):
            log.warning('Detailer postprocess: no base model selected')
            pp.info["Detailer"] = "skipped (no base model selected)"
            return pp

        # The sampler block is stamped onto the synthetic p. The schedulers_* values become per-job overrides in
        # processing_helpers (they beat the global opts for this pass only); a named sampler is required for them
        # to take effect, 'Default' keeps the model scheduler. cfg_scale and hr_sampler_name apply directly.
        options = options or []
        overrides = {
            'hr_sampler_name': sampler,
            'schedulers_prediction_type': prediction,
            'schedulers_shift': shift,
            'cfg_scale': cfg_scale,
            'schedulers_use_loworder': 'low order' in options,
            'schedulers_use_thresholding': 'thresholding' in options,
            'schedulers_dynamic_shift': 'dynamic' in options,
            'schedulers_rescale_betas': 'rescale' in options,
        }
        log.info(f'Detailer postprocess: strength={strength} steps={steps} resolution={resolution} sampler={sampler} cfg={cfg_scale}')
        jobid = shared.state.begin(self.name)
        try:
            source = pp.image
            processed = matching_processed_result(source)
            raw_input = processed.raw[-1] if processed is not None and isinstance(processed.raw, list) and processed.raw else None
            p = shared.detailer.make_processing(pp.image,
                                                prompt=prompt,
                                                negative=negative,
                                                steps=steps,
                                                strength=strength,
                                                resolution=resolution,
                                                classes=classes,
                                                seed=int(seed) if seed is not None else -1,
                                                overrides=overrides,
                                               )
            try:
                result, raw = shared.detailer.restore(np.array(pp.image), p, raw_image=raw_input)
            except Exception as e:
                log.error(f'Detailer postprocess: {e}')
                return pp
            # The image result is a list[ndarray] (detailed image at [0], annotated debug at [1] when enabled)
            # on success, or a single ndarray on early-return paths. The postprocessing pipeline is one
            # image per input, so the annotated debug image is dropped here; use /sdapi/v1/detail for it.
            if isinstance(result, list) and len(result) > 0:
                pp.image = Image.fromarray(result[0])
            elif isinstance(result, np.ndarray):
                pp.image = Image.fromarray(result)
            sync_processed_result(source, pp.image, raw)

            pp.info["Detailer"] = "Enabled"
            pp.info["Detailer strength"] = strength
            pp.info["Detailer steps"] = steps
            pp.info["Detailer resolution"] = resolution
            pp.info["Detailer sampler"] = sampler
            if prompt:
                pp.info["Detailer prompt"] = prompt
            if negative:
                pp.info["Detailer negative"] = negative
        finally:
            shared.state.end(jobid)
        return pp
