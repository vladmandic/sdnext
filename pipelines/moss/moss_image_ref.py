"""MOSS-Image reference-only generation using the Qwen3.5 vision tower."""

import math

import numpy as np
import torch
from diffusers.image_processor import PipelineImageInput, VaeImageProcessor
from PIL import Image
from transformers import Qwen3_5Config, Qwen3_5Model

from pipelines.moss.moss_image import MOSSImagePipeline, vae_precision


REFERENCE_MAX_PIXELS = 1024 * 1024


REFERENCE_MODES = ('vision-only', 'append', 'prepend')
REFERENCE_LATENTS_MAX_PIXELS = 1024 * 1024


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
    return image.convert('RGB')


def _cap_area(image, max_pixels: int) -> Image.Image:
    image = _to_rgb(image)
    pixels = image.width * image.height
    if pixels > max_pixels:
        scale = math.sqrt(max_pixels / pixels)
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))))
    return image


def _reference_groups(reference_count: int, prompt_count: int, image_per_prompt: bool) -> list[list[int]]:
    if image_per_prompt and reference_count > 1 and prompt_count > 1:
        if reference_count != prompt_count:
            raise ValueError('Provide one reference image or one image per prompt.')
        return [[index] for index in range(reference_count)]
    if image_per_prompt and reference_count == 1:
        return [[0] for _ in range(prompt_count)]
    return [list(range(reference_count)) for _ in range(prompt_count)]


class MossRefPipeline(MOSSImagePipeline):
    """MOSS-Image reference conditioning; the reference image does not initialize latents."""

    model_cpu_offload_seq = "vision_encoder->text_encoder->transformer->vae"

    @torch.no_grad()
    def encode_prompt(
        self,
        prompt,
        max_sequence_length: int = 4096,
        reference_images: PipelineImageInput | None = None,
        reference_max_pixels: int = REFERENCE_MAX_PIXELS,
        image_per_prompt: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if reference_images is None:
            return super().encode_prompt(prompt, max_sequence_length)
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError("Text encoder and tokenizer are required for reference prompts.")
        if self.vision_encoder is None or self.vision_processor is None:
            raise ValueError("Vision encoder and processor are required for reference prompts.")
        if type(reference_max_pixels) is not int or reference_max_pixels < 1:  # pylint: disable=unidiomatic-typecheck
            raise ValueError("reference_max_pixels must be a positive integer.")

        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        if not prompts or not all(isinstance(value, str) for value in prompts):
            raise ValueError("prompt must be a string or a nonempty list of strings.")
        max_sequence_length = min(max(int(max_sequence_length), 1), 4096)
        references = _image_list(reference_images)
        if not references:
            raise ValueError("reference_images must contain at least one image.")
        reference_groups = _reference_groups(len(references), len(prompts), image_per_prompt)

        device = self._execution_device
        pixels = self.vision_processor(
            images=references,
            return_tensors="pt",
            size={"shortest_edge": 56 * 56, "longest_edge": reference_max_pixels},
        )
        image_grid_thw = pixels["image_grid_thw"].to(device)
        image_embeds = self.vision_encoder(
            pixels["pixel_values"].to(device=device, dtype=self.vision_encoder.dtype),
            grid_thw=image_grid_thw,
            return_dict=True,
        ).pooler_output
        image_token_counts = (image_grid_thw.prod(-1) // self.vision_processor.merge_size**2).tolist()
        if sum(image_token_counts) != image_embeds.shape[0]:
            raise ValueError(
                f"Vision token count mismatch: processor produced {sum(image_token_counts)}, "
                f"encoder returned {image_embeds.shape[0]}."
            )

        image_offsets = [0]
        for count in image_token_counts:
            image_offsets.append(image_offsets[-1] + count)

        image_token_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        vision_start_id = self.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        vision_end_id = self.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        config = Qwen3_5Config.from_dict(
            {
                "text_config": self.text_encoder.config.to_dict(),
                "vision_config": self.vision_encoder.config.to_dict(),
                "image_token_id": image_token_id,
                "vision_start_token_id": vision_start_id,
                "vision_end_token_id": vision_end_id,
            }
        )
        with torch.device("meta"):
            vlm = Qwen3_5Model(config)

        rows = []
        for prompt_index, value in enumerate(prompts):
            group_indices = reference_groups[prompt_index]
            pictures = "".join(
                f"Picture {index + 1}: <|vision_start|>"
                f"{'<|image_pad|>' * image_token_counts[index]}<|vision_end|>"
                for index in group_indices
            )
            formatted = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": pictures + value.strip()}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            input_ids = self.tokenizer(formatted, return_tensors="pt").input_ids.to(device)
            if input_ids.shape[1] > max_sequence_length:
                end_positions = (input_ids[0] == vision_end_id).nonzero()
                if end_positions.numel() == 0:
                    raise ValueError("Reference prompt is missing its vision_end token.")
                last_image_token = int(end_positions.max())
                if max_sequence_length <= last_image_token:
                    raise ValueError(
                        f"Reference images require at least {last_image_token + 1} tokens, "
                        f"exceeding max_sequence_length={max_sequence_length}."
                    )
                input_ids = input_ids[:, :max_sequence_length]
            attention_mask = torch.ones_like(input_ids)
            embed_tokens = self.text_encoder.get_input_embeddings()
            inputs_embeds = embed_tokens(input_ids.to(embed_tokens.weight.device)).to(device)
            image_mask = (input_ids == image_token_id).unsqueeze(-1)
            group_embeds = torch.cat(
                [
                    image_embeds[image_offsets[index]:image_offsets[index + 1]]
                    for index in group_indices
                ],
                dim=0,
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, group_embeds.to(inputs_embeds.dtype))
            group_grid = image_grid_thw[group_indices]
            position_ids, _ = vlm.get_rope_index(
                input_ids,
                mm_token_type_ids=(input_ids == image_token_id).int(),
                image_grid_thw=group_grid,
                attention_mask=attention_mask,
            )
            output = self.text_encoder(
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            rows.append(output.last_hidden_state[0])

        length = max(row.shape[0] for row in rows)
        embeds = rows[0].new_zeros(len(rows), length, rows[0].shape[-1])
        mask = torch.zeros(len(rows), length, device=embeds.device, dtype=torch.bool)
        for index, row in enumerate(rows):
            embeds[index, :row.shape[0]] = row
            mask[index, :row.shape[0]] = True
        return embeds, mask

    @torch.no_grad()
    def _encode_reference_latents(self, references: list, groups: list[list[int]]) -> list[list[torch.Tensor]]:
        if self.vae is None:
            raise ValueError('A VAE is required for append and prepend reference modes.')
        from pipelines.moss.moss_image_i2i import _pack_latents

        processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)
        device = self._execution_device
        encoded = []
        for reference in references:
            image = _cap_area(reference, REFERENCE_LATENTS_MAX_PIXELS)
            height = max(16, int(round(image.height / 16)) * 16)
            width = max(16, int(round(image.width / 16)) * 16)
            pixels = processor.preprocess(image, height=height, width=width).to(device=device)
            with vae_precision(self.vae):
                pixels = pixels.to(dtype=self.vae.dtype)
                latents = self.vae.encode(pixels).latent_dist.mode()
            packed = _pack_latents(latents)
            batch_norm = self.vae.bn
            mean = batch_norm.running_mean.view(1, -1, 1, 1).to(device=device, dtype=torch.float32)
            std = torch.sqrt(
                batch_norm.running_var.view(1, -1, 1, 1).to(device=device, dtype=torch.float32)
                + self.vae.config.batch_norm_eps
            )
            normalized = ((packed.float() - mean) / std).to(dtype=self.transformer.dtype)
            latent_channels = getattr(self.transformer.config, 'latent_channels', None)
            if latent_channels is None:
                latent_channels = self.transformer.config.in_channels
            if normalized.shape[1] != latent_channels:
                raise ValueError(f'Expected {latent_channels} packed latent channels, got {normalized.shape[1]}.')
            encoded.append(normalized)
        return [[encoded[index] for index in group] for group in groups]

    @torch.no_grad()
    def __call__(  # pylint: disable=arguments-differ
        self,
        prompt=None,
        *,
        image: PipelineImageInput | None = None,
        reference_images: PipelineImageInput | None = None,
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int = 50,
        guidance_scale: float = 3.0,
        negative_prompt="",
        num_images_per_prompt: int = 1,
        generator=None,
        latents: torch.Tensor | None = None,
        prompt_embeds: torch.Tensor | None = None,
        prompt_attention_mask: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        negative_prompt_attention_mask: torch.Tensor | None = None,
        max_sequence_length: int = 4096,
        reference_max_pixels: int = REFERENCE_MAX_PIXELS,
        output_type: str = "pil",
        return_dict: bool = True,
        uncond_skip_layers=(22,),
        slg_layers=None,
        slg_scale: float = 0.0,
        slg_start: float = 0.0,
        slg_stop: float = 1.0,
        callback_on_step_end=None,
        callback_on_step_end_tensor_inputs: list[str] | None = None,
        reference_mode: str = 'vision-only',
    ):
        if image is not None and reference_images is not None:
            raise ValueError("Provide image or reference_images, not both.")
        if reference_mode not in REFERENCE_MODES:
            raise ValueError(f"Unknown MOSS reference mode: {reference_mode!r}.")
        references = reference_images if reference_images is not None else image
        call_args = {
            "height": height,
            "width": width,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "negative_prompt": negative_prompt,
            "num_images_per_prompt": num_images_per_prompt,
            "generator": generator,
            "latents": latents,
            "prompt_embeds": prompt_embeds,
            "prompt_attention_mask": prompt_attention_mask,
            "negative_prompt_embeds": negative_prompt_embeds,
            "negative_prompt_attention_mask": negative_prompt_attention_mask,
            "max_sequence_length": max_sequence_length,
            "output_type": output_type,
            "return_dict": return_dict,
            "uncond_skip_layers": uncond_skip_layers,
            "slg_layers": slg_layers,
            "slg_scale": slg_scale,
            "slg_start": slg_start,
            "slg_stop": slg_stop,
            "callback_on_step_end": callback_on_step_end,
            "callback_on_step_end_tensor_inputs": callback_on_step_end_tensor_inputs,
            "reference_mode": reference_mode,
        }
        if references is None:
            if reference_mode != 'vision-only':
                raise ValueError(f"MOSS reference mode {reference_mode!r} requires an image.")
            return super().__call__(prompt, **call_args)
        if prompt is None or prompt_embeds is not None or prompt_attention_mask is not None:
            raise ValueError("Reference generation requires prompt text without precomputed prompt embeddings.")
        prompts = [prompt] if isinstance(prompt, str) else list(prompt or [])
        if not prompts or not all(isinstance(value, str) for value in prompts):
            raise ValueError("prompt must be a string or a nonempty list of strings.")
        reference_groups = _reference_groups(len(_image_list(references)), len(prompts), image is not None)
        call_args["prompt_embeds"], call_args["prompt_attention_mask"] = self.encode_prompt(
            prompt,
            max_sequence_length,
            reference_images=references,
            reference_max_pixels=reference_max_pixels,
            image_per_prompt=image is not None,
        )
        if guidance_scale > 1.0:
            if isinstance(negative_prompt, list):
                if len(negative_prompt) != len(prompts):
                    raise ValueError("negative_prompt must have the same batch size as prompt.")
                negatives = negative_prompt
            else:
                negatives = [negative_prompt or ""] * len(prompts)
            call_args["negative_prompt_embeds"], call_args["negative_prompt_attention_mask"] = (
                MOSSImagePipeline.encode_prompt(self, negatives, max_sequence_length)
            )
        if reference_mode in ('append', 'prepend'):
            call_args['reference_latents'] = self._encode_reference_latents(
                _image_list(references),
                reference_groups,
            )
        return super().__call__(None, **call_args)
