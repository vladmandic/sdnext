import torch
from modules.logger import log


_applied = False


def apply_patches():
    """Fix the VAE dtype mismatch in the diffusers ZImage img2img pipeline.

    HiRes/refine converts the pipeline to `ZImageImg2ImgPipeline`. Upstream, that
    pipeline encodes the init image with `prepare_latents(..., dtype=prompt_embeds[0].dtype)`,
    so a bf16 prompt embedding feeds a bf16 image into a fp32 VAE (kept upcast by the
    preceding decode in the same job) and conv raises
    `Input type (c10::BFloat16) and bias type (float) should be the same`.

    Upstream re-casts the image with the caller-supplied `dtype` parameter itself
    (`image = image.to(device=device, dtype=dtype)`), so pre-casting the image tensor
    alone is undone. The patch swaps the `dtype` parameter to the actual vae dtype for
    the whole call and casts the returned latents back to the caller dtype, keeping the
    denoise loop unchanged. Zero change for vae dtype == prompt dtype. The patch
    tolerates pipelines without `ZImageImg2ImgPipeline` and stays a no-op when the
    class is renamed upstream.
    """
    global _applied # pylint: disable=global-statement
    if _applied:
        return
    _applied = True
    import diffusers.pipelines.z_image.pipeline_z_image_img2img as m
    cls = getattr(m, 'ZImageImg2ImgPipeline', None)
    if cls is None or not hasattr(cls, 'prepare_latents'):
        log.debug('ZImage: img2img prepare_latents patch skipped: class or method not found')
        return

    original = cls.prepare_latents

    def _patched_prepare_latents(self, image, *args, **kwargs): # pylint: disable=unused-argument
        vae_dtype = getattr(self.vae, 'dtype', None)
        orig_dtype = kwargs.get('dtype', args[5] if len(args) > 5 else None) # prepare_latents signature: (image, timestep, batch_size, num_channels_latents, height, width, dtype, device, generator, latents)
        if (not torch.is_tensor(image)) or (vae_dtype is None) or (orig_dtype is None) or (vae_dtype == orig_dtype):
            return original(self, image, *args, **kwargs)
        if len(args) > 5 and ('dtype' not in kwargs):
            args = (*args[:5], vae_dtype, *args[6:])
        else:
            kwargs = {**kwargs, 'dtype': vae_dtype}
        latents = original(self, image, *args, **kwargs)
        if torch.is_tensor(latents) and latents.dtype != orig_dtype: # hand back the dtype the pipeline denoises with
            latents = latents.to(dtype=orig_dtype)
        return latents

    from modules import patches as sdnext_patches
    sdnext_patches.patch(__name__, cls, 'prepare_latents', _patched_prepare_latents)
