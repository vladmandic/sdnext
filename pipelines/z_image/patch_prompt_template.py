from modules.logger import log


_targets = (
    ('pipeline_z_image', 'ZImagePipeline', '_encode_prompt'),
    ('pipeline_z_image_img2img', 'ZImageImg2ImgPipeline', 'encode_prompt'),
    ('pipeline_z_image_inpaint', 'ZImageInpaintPipeline', 'encode_prompt'),
    ('pipeline_z_image_controlnet', 'ZImageControlNetPipeline', 'encode_prompt'),
    ('pipeline_z_image_controlnet_inpaint', 'ZImageControlNetInpaintPipeline', 'encode_prompt'),
)

_applied = False


def apply_patches():
    """Stop the diffusers Z-Image pipelines from templating the caller's prompt list in place.

    Upstream applies the Qwen chat template inside the encode methods with an in-place
    write-back (`prompt[i] = prompt_item`), so the caller's list is mutated. SD.Next
    shares one prompt list across passes (`p.prompts`), so a following encode - typically
    the hires pass after the task switch to `ZImageImg2ImgPipeline` - templates the
    already-templated string again and the model receives a doubled
    `<|im_start|>` wrapper. The patch hands the original method a shallow copy of the
    prompt list; the write-back then lands on the private copy and the caller sees the
    raw prompts unchanged. The template write-back is only used by the tokenizer call
    that follows it, so no behavior depends on the mutation. Tolerates renamed classes
    and stays a no-op when a target is missing.
    """
    global _applied # pylint: disable=global-statement
    if _applied:
        return
    _applied = True
    from modules import patches as sdnext_patches
    for module_name, class_name, method_name in _targets:
        try:
            module = __import__(f'diffusers.pipelines.z_image.{module_name}', fromlist=[''])
            cls = getattr(module, class_name, None)
            if cls is None or not hasattr(cls, method_name):
                log.debug(f'ZImage: prompt template patch skipped: {class_name}.{method_name} not found')
                continue
            original = getattr(cls, method_name)

            def _patched(self, *args, _original=original, **kwargs): # pylint: disable=unused-argument
                if args and isinstance(args[0], list):
                    args = (list(args[0]), *args[1:])
                elif isinstance(kwargs.get('prompt', None), list):
                    kwargs = {**kwargs, 'prompt': list(kwargs['prompt'])}
                return _original(self, *args, **kwargs)

            sdnext_patches.patch(module_name, cls, method_name, _patched)
        except ImportError: # upstream renamed or removed the pipeline module
            log.debug(f'ZImage: prompt template patch skipped: module {module_name} not found')
