"""Krea 2 reference-image conditioning, adapted from the Apache-2.0 reference blocks."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.image_processor import PipelineImageInput
from diffusers.pipelines.pipeline_utils import ImagePipelineOutput
from einops import rearrange, repeat
from PIL import Image
from transformers import Qwen3VLProcessor, Qwen3VLVideoProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast

from pipelines.krea2.pipeline_krea2 import Krea2Pipeline


REFERENCE_MODE_VISION = "off"
REFERENCE_MODE_APPEND = "append"
REFERENCE_MODE_PREPEND = "prepend"
REFERENCE_MODES = (REFERENCE_MODE_VISION, REFERENCE_MODE_APPEND, REFERENCE_MODE_PREPEND)
VISION_MAX_PIXELS = 1024 * 1024
VISION_EDIT_MAX_PIXELS = 384 * 384
REFERENCE_LATENTS_MAX_PIXELS = 1024 * 1024
PREPEND_GROUNDING_PIXELS = 768


def _image_list(images: PipelineImageInput | None) -> list:
    if images is None:
        return []
    if isinstance(images, (list, tuple)):
        return [image for image in images if image is not None]
    if torch.is_tensor(images) and images.ndim == 4:
        return list(images)
    if isinstance(images, np.ndarray) and images.ndim == 4:
        return list(images)
    return [images]


def _to_rgb(image) -> Image.Image:
    if not isinstance(image, Image.Image):
        if torch.is_tensor(image):
            image = image.detach().cpu().numpy()
            if image.ndim == 3 and image.shape[0] in (1, 3, 4):
                image = np.moveaxis(image, 0, -1)
        image = np.asarray(image)
        if image.dtype != np.uint8:
            if np.issubdtype(image.dtype, np.floating) and image.size and image.max() <= 1:
                image = image * 255
            image = np.clip(image, 0, 255).astype(np.uint8)
        image = Image.fromarray(image)
    return image.convert("RGB")


def _cap_area(image, max_pixels: int) -> Image.Image:
    image = _to_rgb(image)
    pixels = image.width * image.height
    if pixels > max_pixels:
        scale = math.sqrt(max_pixels / pixels)
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))))
    return image


def _cap_longest_side(image, longest_side: int) -> Image.Image:
    image = _to_rgb(image)
    longest = max(image.width, image.height)
    if longest > longest_side:
        scale = longest_side / longest
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))))
    return image


def _image_prompt(mode: str, image_count: int) -> str:
    if mode == REFERENCE_MODE_PREPEND:
        return "".join("<|vision_start|><|image_pad|><|vision_end|>" for _ in range(image_count))
    if mode == REFERENCE_MODE_APPEND or image_count > 1:
        return "".join(
            f"Picture {index + 1}: <|vision_start|><|image_pad|><|vision_end|>"
            for index in range(image_count)
        )
    return "<|vision_start|><|image_pad|><|vision_end|>"


def _scale_image_features(output, strength: float):
    pooled = getattr(output, "pooler_output", None)
    if isinstance(pooled, (list, tuple)):
        output.pooler_output = type(pooled)(features * strength for features in pooled)
    deepstack = getattr(output, "deepstack_features", None)
    if deepstack:
        output.deepstack_features = type(deepstack)(
            type(layer)(features * strength for features in layer) for layer in deepstack
        )
    return output


class Krea2RefPipeline(Krea2Pipeline):
    """Krea 2 reference conditioning through Qwen3-VL and optional clean VAE tokens."""

    model_cpu_offload_seq = "text_encoder->transformer->vae"

    def __init__(self, transformer, text_encoder, tokenizer, vae, scheduler):
        super().__init__(transformer, text_encoder, tokenizer, vae, scheduler)
        self._reference_processor: Qwen3VLProcessor | None = None
        self._reference_processor_tokenizer = None

    def _get_reference_processor(self) -> Qwen3VLProcessor:
        tokenizer = self.tokenizer
        if (
            self._reference_processor is None
            or self._reference_processor_tokenizer is not tokenizer
        ):
            vision_config = self.text_encoder.config.vision_config
            image_processor = Qwen2VLImageProcessorFast(
                patch_size=vision_config.patch_size,
                merge_size=vision_config.spatial_merge_size,
                temporal_patch_size=vision_config.temporal_patch_size,
            )
            self._reference_processor = Qwen3VLProcessor(
                image_processor=image_processor,
                tokenizer=tokenizer,
                video_processor=Qwen3VLVideoProcessor(),
            )
            self._reference_processor_tokenizer = tokenizer
        if self._reference_processor is None:
            raise RuntimeError("Krea 2 reference processor was not initialized.")
        return self._reference_processor

    @staticmethod
    def _vision_images(images: list, mode: str) -> list[Image.Image]:
        if mode == REFERENCE_MODE_APPEND:
            return [_cap_area(image, VISION_EDIT_MAX_PIXELS) for image in images]
        if mode == REFERENCE_MODE_PREPEND:
            return [_cap_longest_side(image, PREPEND_GROUNDING_PIXELS) for image in images]
        return [_cap_area(image, VISION_MAX_PIXELS) for image in images]

    @torch.no_grad()
    def encode_prompt(
        self,
        prompts: list[str] | str,
        device: torch.device,
        reference_images: list | None = None,
        reference_mode: str = REFERENCE_MODE_VISION,
        strength: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not reference_images:
            return super().encode_prompt(prompts, device)
        if reference_mode not in REFERENCE_MODES:
            raise ValueError(f"Unknown Krea 2 reference mode: {reference_mode!r}.")

        prompts = [prompts] if isinstance(prompts, str) else list(prompts)
        if not prompts or not all(isinstance(prompt, str) for prompt in prompts):
            raise ValueError("prompt must be a string or a nonempty list of strings.")
        images = self._vision_images(reference_images, reference_mode)
        image_prompt = _image_prompt(reference_mode, len(images))
        texts = [
            self.PROMPT_TEMPLATE_PREFIX + image_prompt + prompt + self.PROMPT_TEMPLATE_SUFFIX
            for prompt in prompts
        ]
        processor = self._get_reference_processor()
        model_inputs = processor(
            text=texts,
            images=images * len(prompts),
            padding=True,
            return_tensors="pt",
        ).to(device)

        text_encoder = self.text_encoder
        original_get_image_features = text_encoder.get_image_features
        if float(strength) != 1.0:
            def scaled_get_image_features(*args, **kwargs):
                return _scale_image_features(original_get_image_features(*args, **kwargs), float(strength))

            text_encoder.get_image_features = scaled_get_image_features
        try:
            outputs = text_encoder(
                input_ids=model_inputs["input_ids"],
                attention_mask=model_inputs["attention_mask"],
                pixel_values=model_inputs.get("pixel_values"),
                image_grid_thw=model_inputs.get("image_grid_thw"),
                mm_token_type_ids=model_inputs.get("mm_token_type_ids"),
                output_hidden_states=True,
            )
        finally:
            if float(strength) != 1.0:
                text_encoder.get_image_features = original_get_image_features

        hidden = torch.stack([outputs.hidden_states[index] for index in self.SELECT_LAYERS], dim=2)
        mask = model_inputs["attention_mask"].bool()
        if self._krea2_dense:
            keep = mask.any(dim=0)
            hidden = hidden[:, keep]
            mask = mask[:, keep]
        return hidden[:, self.PREFIX_TOKENS:], mask[:, self.PREFIX_TOKENS:]

    def _encode_reference_latents(
        self, images: list, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        snap = self.vae_compression * self.patch
        tokens = []
        positions = []
        config = self.vae.config
        for index, image in enumerate(images):
            image = _cap_area(image, REFERENCE_LATENTS_MAX_PIXELS)
            ratio = image.height / image.width
            if image.height * image.width > REFERENCE_LATENTS_MAX_PIXELS:
                height = math.sqrt(REFERENCE_LATENTS_MAX_PIXELS * ratio)
                width = math.sqrt(REFERENCE_LATENTS_MAX_PIXELS / ratio)
            else:
                height, width = float(image.height), float(image.width)
            height = max(snap, int(round(height / snap)) * snap)
            width = max(snap, int(round(width / snap)) * snap)

            pixels = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1)
            pixels = pixels.unsqueeze(0) / 127.5 - 1.0
            if pixels.shape[-2:] != (height, width):
                pixels = F.interpolate(pixels, size=(height, width), mode="bilinear", align_corners=False)
            pixels = pixels.unsqueeze(2).to(device=device, dtype=self.vae.dtype)
            raw = self.vae.encode(pixels).latent_dist.mode()
            mean = torch.as_tensor(config.latents_mean, device=device, dtype=raw.dtype).view(1, -1, 1, 1, 1)
            std = torch.as_tensor(config.latents_std, device=device, dtype=raw.dtype).view(1, -1, 1, 1, 1)
            latent = ((raw - mean) / std)[:, :, 0]
            tokens.append(
                rearrange(
                    latent,
                    "b c (h ph) (w pw) -> b (h w) (c ph pw)",
                    ph=self.patch,
                    pw=self.patch,
                ).to(dtype)
            )

            grid_height = latent.shape[-2] // self.patch
            grid_width = latent.shape[-1] // self.patch
            ids = torch.zeros(grid_height, grid_width, 3, device=device)
            ids[..., 0] = index + 1
            ids[..., 1] = torch.arange(grid_height, device=device)[:, None]
            ids[..., 2] = torch.arange(grid_width, device=device)[None, :]
            positions.append(ids.reshape(-1, 3))

        return torch.cat(tokens, dim=1), torch.cat(positions, dim=0)

    @staticmethod
    def _append_reference_sequence(
        image_tokens: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        text_length: int,
        reference_tokens: torch.Tensor | None,
        reference_position_ids: torch.Tensor | None,
        mode: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        if reference_tokens is None or mode == REFERENCE_MODE_VISION:
            return image_tokens, position_ids, attention_mask, 0

        batch = image_tokens.shape[0]
        reference_tokens = reference_tokens.to(device=image_tokens.device, dtype=image_tokens.dtype)
        if reference_tokens.shape[0] != batch:
            reference_tokens = reference_tokens.expand(batch, -1, -1)
        reference_position_ids = repeat(
            reference_position_ids.to(device=position_ids.device),
            "n c -> b n c",
            b=batch,
        )
        reference_mask = torch.ones(
            batch, reference_tokens.shape[1], dtype=attention_mask.dtype, device=attention_mask.device
        )
        if mode == REFERENCE_MODE_PREPEND:
            image_tokens = torch.cat([reference_tokens, image_tokens], dim=1)
            position_ids = torch.cat(
                [position_ids[:, :text_length], reference_position_ids, position_ids[:, text_length:]],
                dim=1,
            )
            attention_mask = torch.cat(
                [attention_mask[:, :text_length], reference_mask, attention_mask[:, text_length:]],
                dim=1,
            )
        else:
            image_tokens = torch.cat([image_tokens, reference_tokens], dim=1)
            position_ids = torch.cat([position_ids, reference_position_ids], dim=1)
            attention_mask = torch.cat([attention_mask, reference_mask], dim=1)
        return image_tokens, position_ids, attention_mask, reference_tokens.shape[1]

    @staticmethod
    def _target_prediction(prediction: torch.Tensor, mode: str, reference_length: int, target_length: int):
        if mode == REFERENCE_MODE_PREPEND:
            return prediction[:, reference_length:]
        if mode == REFERENCE_MODE_APPEND:
            return prediction[:, :target_length]
        return prediction

    @torch.no_grad()
    def __call__(
        self,
        prompt: str | list[str] | None = None,
        negative_prompt: str | list[str] | None = None,
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int = 28,
        guidance_scale: float | None = None,
        num_images_per_prompt: int = 1,
        generator: torch.Generator | list[torch.Generator] | None = None,
        latents: torch.Tensor | None = None,
        image: PipelineImageInput | None = None,
        strength: float = 0.6,
        output_type: str = "pil",
        return_dict: bool = True,
        dense_mask: bool = False,
        attention_kwargs: dict | None = None,
        callback_on_step_end=None,
        callback_on_step_end_tensor_inputs: list[str] | None = None,
        reference_mode: str = REFERENCE_MODE_VISION,
    ):
        if reference_mode not in REFERENCE_MODES:
            raise ValueError(f"Unknown Krea 2 reference mode: {reference_mode!r}.")
        images = _image_list(image)
        if not images:
            if reference_mode != REFERENCE_MODE_VISION:
                raise ValueError(f"Krea 2 reference mode {reference_mode!r} requires an image.")
            return super().__call__(
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                num_images_per_prompt=num_images_per_prompt,
                generator=generator,
                latents=latents,
                image=None,
                strength=strength,
                output_type=output_type,
                return_dict=return_dict,
                dense_mask=dense_mask,
                attention_kwargs=attention_kwargs,
                callback_on_step_end=callback_on_step_end,
                callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
            )

        align = self.vae_compression * self.patch
        height = (height // align) * align
        width = (width // align) * align
        prompts = [prompt] if isinstance(prompt, str) else list(prompt or [])
        if not prompts or not all(isinstance(value, str) for value in prompts):
            raise ValueError("prompt must be a string or a nonempty list of strings.")

        device = self._execution_device
        dtype = self.transformer.dtype
        self._interrupt = False
        self._krea2_dense = dense_mask

        is_distilled = bool(getattr(self.transformer.config, "is_distilled", False))
        if guidance_scale is None:
            guidance_scale = 1.0 if is_distilled else 4.5
        self._guidance_scale = guidance_scale
        do_cfg = guidance_scale > 1 and not is_distilled

        text, text_mask = self.encode_prompt(
            prompts,
            device,
            reference_images=images,
            reference_mode=reference_mode,
            strength=strength,
        )
        text = text.to(dtype)
        if do_cfg:
            if isinstance(negative_prompt, list):
                if len(negative_prompt) != len(prompts):
                    raise ValueError("negative_prompt must have the same batch size as prompt.")
                negatives = negative_prompt
            else:
                negatives = [negative_prompt or ""] * len(prompts)
            if reference_mode == REFERENCE_MODE_PREPEND:
                negative_embeds, negative_mask = self.encode_prompt(
                    negatives,
                    device,
                    reference_images=images,
                    reference_mode=reference_mode,
                    strength=1.0,
                )
            else:
                negative_embeds, negative_mask = self.encode_prompt(negatives, device)
            negative_embeds = negative_embeds.to(dtype)

        batch = len(prompts) * num_images_per_prompt
        text = text.repeat_interleave(num_images_per_prompt, dim=0)
        text_mask = text_mask.repeat_interleave(num_images_per_prompt, dim=0)
        if do_cfg:
            negative_embeds = negative_embeds.repeat_interleave(num_images_per_prompt, dim=0)
            negative_mask = negative_mask.repeat_interleave(num_images_per_prompt, dim=0)

        reference_tokens = reference_position_ids = None
        if reference_mode != REFERENCE_MODE_VISION:
            reference_tokens, reference_position_ids = self._encode_reference_latents(images, device, dtype)

        cfg = self.scheduler.config
        grid_h = height // (self.vae_compression * self.patch)
        grid_w = width // (self.vae_compression * self.patch)
        mu = self.calculate_shift(
            grid_h * grid_w,
            cfg.get("base_image_seq_len", 256),
            cfg.get("max_image_seq_len", 6400),
            cfg.get("base_shift", 0.5),
            cfg.get("max_shift", 1.15),
        )
        self.scheduler.set_timesteps(num_inference_steps, device=device, mu=mu)  # pylint: disable=unexpected-keyword-arg
        timesteps = self.scheduler.timesteps
        target_latents = self.prepare_latents(batch, height, width, dtype, device, generator, latents)
        target_tokens, position_ids, attention_mask = self.pack_sequence(target_latents, text_mask)
        target_length = target_tokens.shape[1]
        if do_cfg:
            _, negative_positions, negative_attention_mask = self.pack_sequence(target_latents, negative_mask)

        self._num_timesteps = len(timesteps)
        num_train = cfg.get("num_train_timesteps", 1000)
        with self.progress_bar(total=len(timesteps)) as progress_bar:
            for index, timestep in enumerate(timesteps):
                if self.interrupt:
                    continue
                model_tokens, model_positions, model_mask, reference_length = self._append_reference_sequence(
                    target_tokens,
                    position_ids,
                    attention_mask,
                    text.shape[1],
                    reference_tokens,
                    reference_position_ids,
                    reference_mode,
                )
                if dense_mask and text_mask.all():
                    model_mask = None
                model_timestep = (
                    (timestep.float() / num_train)
                    .reshape(1)
                    .expand(batch)
                    .to(device=device, dtype=model_tokens.dtype)
                )
                model_kwargs = {
                    "hidden_states": model_tokens,
                    "timestep": model_timestep,
                    "attention_mask": model_mask,
                    "return_dict": False,
                }
                cond = self.transformer(
                    encoder_hidden_states=text,
                    position_ids=model_positions,
                    reference_seq_len=reference_length if reference_mode == REFERENCE_MODE_APPEND else 0,
                    **model_kwargs,
                )[0]
                cond = self._target_prediction(cond, reference_mode, reference_length, target_length)
                if do_cfg:
                    negative_tokens, negative_model_positions, negative_model_mask, _ = self._append_reference_sequence(
                        target_tokens,
                        negative_positions,
                        negative_attention_mask,
                        negative_embeds.shape[1],
                        reference_tokens,
                        reference_position_ids,
                        reference_mode,
                    )
                    if dense_mask and negative_mask.all():
                        negative_model_mask = None
                    negative_prediction = self.transformer(
                        encoder_hidden_states=negative_embeds,
                        position_ids=negative_model_positions,
                        reference_seq_len=reference_length if reference_mode == REFERENCE_MODE_APPEND else 0,
                        **{
                            **model_kwargs,
                            "hidden_states": negative_tokens,
                            "attention_mask": negative_model_mask,
                        },
                    )[0]
                    negative_prediction = self._target_prediction(
                        negative_prediction, reference_mode, reference_length, target_length
                    )
                    # The Krea reference workflows use the original, conditional-anchored CFG formulation.
                    velocity = cond + guidance_scale * (cond - negative_prediction)
                else:
                    velocity = cond
                target_tokens = self.scheduler.step(velocity, timestep, target_tokens, return_dict=False)[0]

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    if "latents" in (callback_on_step_end_tensor_inputs or ["latents"]):
                        callback_kwargs["latents"] = rearrange(
                            target_tokens,
                            "b (h w) (c ph pw) -> b c (h ph) (w pw)",
                            h=grid_h,
                            w=grid_w,
                            ph=self.patch,
                            pw=self.patch,
                        )
                    callback_on_step_end(self, index, timestep, callback_kwargs)
                progress_bar.update()

        latent = rearrange(
            target_tokens,
            "b (h w) (c ph pw) -> b c (h ph) (w pw)",
            h=grid_h,
            w=grid_w,
            ph=self.patch,
            pw=self.patch,
        )
        if output_type == "latent":
            output = latent
        else:
            output = self.decode_latents(latent.to(dtype))
            output = self.image_processor.postprocess(output, output_type=output_type)

        self.maybe_free_model_hooks()
        if not return_dict:
            return (output,)
        return ImagePipelineOutput(images=output)
