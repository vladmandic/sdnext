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

    Patch `prepare_latents` to cast the image to the actual vae dtype before encoding,
    matching every other vae call site; the returned latents are cast downstream anyway.
    Zero change for vae dtype == prompt dtype. The patch tolerates pipelines without
    `ZImageImg2ImgPipeline` and stays a no-op when the class is renamed upstream.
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
        if torch.is_tensor(image) and vae_dtype is not None and image.dtype != vae_dtype:
            image = image.to(dtype=vae_dtype)
        return original(self, image, *args, **kwargs)

    from modules import patches as sdnext_patches
    sdnext_patches.patch(__name__, cls, 'prepare_latents', _patched_prepare_latents)
