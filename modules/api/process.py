from threading import Lock
from uuid import uuid4
from pydantic import BaseModel, Field # pylint: disable=no-name-in-module
from fastapi.responses import JSONResponse
from fastapi.exceptions import HTTPException
from modules.api.helpers import decode_base64_to_image, encode_pil_to_base64
from modules import errors, shared, postprocessing, progress
from modules.ui_common import infotext_to_html
from modules.api import models, helpers


processor = None # cached instance of processor
errors.install()


class ReqPreprocess(BaseModel):
    image: str = Field(title="Image", description="The base64 encoded image")
    model: str = Field(title="Model", description="The model to use for preprocessing")
    params: dict | None = Field(default={}, title="Settings", description="Preprocessor settings")

class ResPreprocess(BaseModel):
    model: str = Field(default='', title="Model", description="The processor model used")
    image: str = Field(default='', title="Image", description="The processed image in base64 format")


class ReqMask(BaseModel):
    image: str = Field(title="Image", description="The base64 encoded image")
    type: str = Field(title="Mask type", description="Type of masking image to return")
    mask: str | None = Field(title="Mask", description="If optional mask image is not provided auto-masking will be performed")
    model: str | None = Field(title="Model", description="The model to use for preprocessing")
    params: dict | None = Field(default={}, title="Settings", description="Preprocessor settings")

class ResMask(BaseModel):
    mask: str = Field(default='', title="Image", description="The processed image in base64 format")


class ReqFace(BaseModel):
    image: str = Field(title="Image", description="The base64 encoded image")
    model: str | None = Field(title="Model", description="The model to use for detection")

class ResFace(BaseModel):
    classes: list[int] = Field(title="Class", description="The class of detected item")
    labels: list[str] = Field(title="Label", description="The label of detected item")
    boxes: list[list[int]] = Field(title="Box", description="The bounding box of detected item")
    images: list[str] = Field(title="Image", description="The base64 encoded images of detected faces")
    scores: list[float] = Field(title="Scores", description="The scores of the detected faces")


class ItemPreprocess(BaseModel):
    name: str = Field(title="Name", description="Preprocessor name")
    group: str = Field(default="Other", title="Group", description="Category group")
    params: dict = Field(title="Params", description="Configurable parameters for this preprocessor")

class ItemMask(BaseModel):
    models: list[str] = Field(title="Models", description="Available segmentation model names")
    colormaps: list[str] = Field(title="Color maps", description="Available color map options for mask visualization")
    params: dict = Field(title="Params", description="Current masking parameters")
    types: list[str] = Field(title="Types", description="Available mask return types")


class APIProcess:
    def __init__(self, queue_lock: Lock):
        self.queue_lock = queue_lock

    def get_preprocess(self):
        """List available image preprocessors with their configurable parameters."""
        from modules.control import processors
        items = []
        for k, v in processors.config.items():
            items.append(ItemPreprocess(name=k, group=v.get('group', 'Other'), params=v.get('params', {})))
        return items

    def post_preprocess(self, req: ReqPreprocess):
        """Run an image preprocessor (e.g., canny, depth, pose) on the input image and return the processed result."""
        global processor # pylint: disable=global-statement
        from modules.control import processors
        processors_list = list(processors.config)
        model = processors.aliases.get(req.model, req.model)
        if model not in processors_list:
            return JSONResponse(status_code=400, content={"error": f"Processor model not found: id={req.model}"})
        image = decode_base64_to_image(req.image)
        for k, v in (req.params or {}).items():
            if k not in processors.config[model]['params']:
                return JSONResponse(status_code=400, content={"error": f"Processor invalid parameter: id={req.model} {k}={v}"})
        jobid = shared.state.begin('API-PreProcess', api=True)
        try:
            with self.queue_lock:
                if processor is None or processor.processor_id != model:
                    processor = processors.Processor(model)
                processed = processor(image, local_config=req.params)
        finally:
            shared.state.end(jobid, api=False)
        image = encode_pil_to_base64(processed)
        return ResPreprocess(model=processor.processor_id, image=image)

    def get_mask(self):
        """List available masking models, color maps, parameters, and mask types."""
        from modules import masking
        return ItemMask(models=list(masking.MODELS), colormaps=masking.COLORMAP, params=vars(masking.opts), types=masking.TYPES)

    def post_mask(self, req: ReqMask):
        """Generate a segmentation mask for the input image. Auto-masks if no mask is provided."""
        from modules import masking
        if req.model:
            if req.model not in masking.MODELS:
                return JSONResponse(status_code=400, content={"error": f"Mask model not found: id={req.model}"})
            else:
                masking.init_model(req.model)
        if req.type not in masking.TYPES:
            return JSONResponse(status_code=400, content={"error": f"Mask type not found: id={req.type}"})
        image = decode_base64_to_image(req.image)
        mask = decode_base64_to_image(req.mask) if req.mask else None
        for k, v in (req.params or {}).items():
            if not hasattr(masking.opts, k):
                return JSONResponse(status_code=400, content={"error": f"Mask invalid parameter: {k}={v}"})
        original_opts = {k: getattr(masking.opts, k) for k in (req.params or {})}
        try:
            for k, v in (req.params or {}).items():
                setattr(masking.opts, k, v)
            jobid = shared.state.begin('API-Mask', api=True)
            try:
                with self.queue_lock:
                    processed = masking.run_mask(input_image=image, input_mask=mask, return_type=req.type)
            finally:
                shared.state.end(jobid, api=False)
        finally:
            for k, v in original_opts.items():
                setattr(masking.opts, k, v)
        if processed is None:
            return JSONResponse(status_code=400, content={"error": "Mask is none"})
        image = encode_pil_to_base64(processed)
        return ResMask(mask=image)

    def post_detect(self, req: ReqFace):
        """Detect faces/objects in an image using YOLO. Returns bounding boxes, labels, scores, and cropped images."""
        image = decode_base64_to_image(req.image)
        jobid = shared.state.begin('API-Face', api=True)
        images = []
        scores = []
        classes = []
        boxes = []
        labels = []
        with self.queue_lock:
            items = shared.detailer.predict(req.model, req.model, image)
            for item in items:
                if item.item is None: # a detector may report a box without a crop
                    continue
                images.append(encode_pil_to_base64(item.item))
                scores.append(item.score)
                classes.append(item.cls)
                labels.append(item.label)
                boxes.append([int(coord) for coord in item.box])
        shared.state.end(jobid, api=False)
        return ResFace(classes=classes, labels=labels, scores=scores, boxes=boxes, images=images)

    def post_detail(self, req: models.ReqDetail):
        """Run the YOLO detailer on a single image as a standalone operation; no base generation pass.

        Per-request fields override shared.opts.detailer_* via detailer_opt(p, attr) precedence
        in modules/postprocess/yolo.py. Fields left as None fall through to the global setting.
        """
        import numpy as np
        from PIL import Image

        if shared.sd_model is None or not hasattr(shared.sd_model, 'sd_checkpoint_info'):
            return JSONResponse(status_code=400, content={"error": "no base model selected"})
        image = decode_base64_to_image(req.image)
        if image is None:
            return JSONResponse(status_code=400, content={"error": "invalid image"})

        # Per-request overrides for the non-primary detailer fields; None values fall through to opts
        # via detailer_opt(p, attr) -> shared.opts.<attr>.
        overrides = {attr: getattr(req, attr) for attr in (
            'detailer_models', 'detailer_classes', 'detailer_conf',
            'detailer_iou', 'detailer_max', 'detailer_min_size',
            'detailer_max_size', 'detailer_blur', 'detailer_padding',
            'detailer_segmentation', 'detailer_merge', 'detailer_sort',
            'detailer_sigma_adjust', 'detailer_sigma_adjust_max',
            'detailer_include_detections',
        ) if getattr(req, attr, None) is not None}

        # Sampler block: request field names differ from the p attributes they set, so map explicitly.
        # schedulers_* become per-job overrides (need a named sampler to take effect); cfg/sampler apply directly.
        for req_attr, p_attr in (
            ('detailer_sampler', 'hr_sampler_name'),
            ('detailer_prediction', 'schedulers_prediction_type'),
            ('detailer_shift', 'schedulers_shift'),
            ('detailer_cfg_scale', 'cfg_scale'),
            ('detailer_loworder', 'schedulers_use_loworder'),
            ('detailer_thresholding', 'schedulers_use_thresholding'),
            ('detailer_dynamic', 'schedulers_dynamic_shift'),
            ('detailer_rescale', 'schedulers_rescale_betas'),
        ):
            val = getattr(req, req_attr, None)
            if val is not None:
                overrides[p_attr] = val

        jobid = shared.state.begin('API-Detail', api=True)
        try:
            p = shared.detailer.make_processing(
                image,
                prompt=req.detailer_prompt or '',
                negative=req.detailer_negative or '',
                steps=req.detailer_steps if req.detailer_steps is not None else 10,
                strength=req.detailer_strength if req.detailer_strength is not None else 0.3,
                resolution=req.detailer_resolution if req.detailer_resolution is not None else 1024,
                seed=req.seed if req.seed is not None else -1,
                classes=req.detailer_classes if req.detailer_classes is not None else None,
                overrides=overrides,
            )

            with self.queue_lock:
                from modules import call_queue # pylint: disable=import-outside-toplevel
                result, _raw = call_queue.run_on_gpu_thread(shared.detailer.restore, np.array(image), p)

            annotated_b64 = None
            if isinstance(result, list) and len(result) > 0:
                out_image = Image.fromarray(result[0])
                if len(result) > 1 and result[1] is not None:
                    annotated = result[1] if isinstance(result[1], Image.Image) else Image.fromarray(result[1])
                    annotated_b64 = encode_pil_to_base64(annotated)
            elif isinstance(result, np.ndarray):
                out_image = Image.fromarray(result)
            else:
                return JSONResponse(status_code=500, content={"error": "detailer produced no result"})

            return models.ResDetail(image=encode_pil_to_base64(out_image), detections=annotated_b64, seed=p.all_seeds[0])
        finally:
            shared.state.end(jobid, api=False)

    def post_prompt_enhance(self, req: models.ReqPromptEnhance):
        """Enhance a prompt using an LLM. Supports text, image-conditioned, and video prompt enhancement modes."""
        from modules import processing_helpers
        seed = req.seed or -1
        seed = processing_helpers.get_fixed_seed(seed)
        prompt = ''
        from modules.scripts_manager import scripts_control
        default_model = 'google/gemma-3-4b-it' if req.type == 'image' else 'google/gemma-3-1b-it'
        model = default_model if req.model is None or len(req.model) < 4 else req.model
        instance = [s for s in scripts_control.scripts if 'prompt_enhance_ext.py' in s.filename]
        if len(instance) == 0:
            raise HTTPException(status_code=500, detail="Prompt enhancement script not found")
        instance = instance[0]
        decoded = decode_base64_to_image(req.image) if req.image else None
        with self.queue_lock: # serialize with generations so the enhance model does not compete for gpu/VRAM mid-sampling
            prompt = instance.enhance(
                model=model,
                prompt=req.prompt,
                system=req.system_prompt,
                prefix=req.prefix,
                suffix=req.suffix,
                sample=req.do_sample,
                min_tokens=req.min_tokens,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                penalty=req.repetition_penalty,
                top_k=req.top_k,
                top_p=req.top_p,
                thinking=req.thinking,
                keep_thinking=req.keep_thinking,
                use_vision=req.use_vision,
                prefill=req.prefill or '',
                keep_prefill=req.keep_prefill,
                image=decoded,
                seed=seed,
                nsfw=req.nsfw,
                custom_args=req.custom_args,
                process_words=req.process_words,
                semantic_threshold=req.semantic_threshold,
                embedding_similarity=req.embedding_similarity
            )
        res = models.ResPromptEnhance(prompt=prompt, seed=seed)
        return res

    def get_prompt_enhance_models(self):
        """
        List available prompt enhancement models.

        Returns model repository IDs with capability flags indicating vision
        (image-conditioned enhancement) and thinking (reasoning mode) support.
        """
        from scripts.prompt_enhance.options import Options
        from scripts.prompt_enhance.helpers import is_vision_model, is_thinking_model
        result = []
        for repo in Options.models.keys():
            result.append({
                "name": repo,
                "vision": is_vision_model(repo),
                "thinking": is_thinking_model(repo),
            })
        return result

    def set_upscalers(self, req: dict):
        reqDict = vars(req)
        script_args = reqDict.pop('script_args', None)
        primary = reqDict.pop('upscaler_1', None)
        secondary = reqDict.pop('upscaler_2', None)
        visibility = reqDict['extras_upscaler_2_visibility']
        if script_args and script_args.get('Upscale'):
            # run_extras applies script overrides last. Consume the names here so they cannot undo validation.
            if not isinstance(script_args['Upscale'], dict):
                raise HTTPException(status_code=400, detail="Invalid Upscale arguments")
            upscale = script_args['Upscale'].copy()
            script_args['Upscale'] = upscale
            primary = upscale.pop('upscaler_1_name', primary)
            secondary = upscale.pop('upscaler_2_name', secondary)
            visibility = upscale.get('upscaler_2_visibility', visibility)
        names = [x.name for x in shared.sd_upscalers]
        primary = helpers.validate_upscaler_name(primary, names)
        if primary and primary != 'None' and secondary and secondary != 'None':
            if not isinstance(visibility, (int, float)) or not 0 <= visibility <= 1:
                raise HTTPException(status_code=400, detail="Invalid upscaler visibility")
            if visibility > 0:
                secondary = helpers.validate_upscaler_name(secondary, names)
        reqDict['extras_upscaler_1'] = primary
        reqDict['extras_upscaler_2'] = secondary
        return reqDict, script_args

    def extras_single_image_api(self, req: models.ReqProcessImage):
        """Upscale or postprocess a single image using the configured upscaler pipeline."""
        reqDict, script_args = self.set_upscalers(req)
        reqDict['image'] = helpers.decode_base64_to_image(reqDict['image'])
        with self.queue_lock:
            from modules import call_queue # pylint: disable=import-outside-toplevel
            result = call_queue.run_on_gpu_thread(
                progress.run_tracked_task,
                f'task(api-process-{uuid4().hex})',
                'Process',
                postprocessing.run_extras,
                extras_mode=0, image_folder="", input_dir="", output_dir="", video="", save_output=False, script_args=script_args, **reqDict,
            )
        if len(result) != 4:
            raise HTTPException(status_code=500, detail="Invalid processing response")
        outputs, _video, info, _params = result
        if outputs is None or len(outputs) == 0:
            raise HTTPException(status_code=500, detail="Invalid processing response")
        return models.ResProcessImage(image=helpers.encode_pil_to_base64(outputs[0]), html_info=info)

    def extras_batch_images_api(self, req: models.ReqProcessBatch):
        """Upscale or postprocess a batch of images using the configured upscaler pipeline."""
        reqDict, script_args = self.set_upscalers(req)
        image_list = reqDict.pop('imageList', [])
        image_folder = [helpers.decode_base64_to_image(x.data) for x in image_list]
        with self.queue_lock:
            from modules import call_queue # pylint: disable=import-outside-toplevel
            result = call_queue.run_on_gpu_thread(
                progress.run_tracked_task,
                f'task(api-process-{uuid4().hex})',
                'Process',
                postprocessing.run_extras,
                extras_mode=1, image_folder=image_folder, image="", input_dir="", output_dir="", video="", save_output=False, script_args=script_args, **reqDict,
            )
        if len(result) != 4:
            raise HTTPException(status_code=500, detail="Invalid processing response")
        outputs, _video, info, _params = result
        if outputs is None or len(outputs) == 0:
            raise HTTPException(status_code=500, detail="Invalid processing response")
        return models.ResProcessBatch(images=list(map(helpers.encode_pil_to_base64, outputs)), html_info=infotext_to_html(info))
