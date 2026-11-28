"""MOSS-Image reference-only generation using the Qwen3.5 vision tower."""

import numpy as np
import torch
from diffusers.image_processor import PipelineImageInput
from transformers import Qwen3_5Config, Qwen3_5Model

from pipelines.moss.moss_image import MOSSImagePipeline


REFERENCE_MAX_PIXELS = 1024 * 1024


def _image_list(images: PipelineImageInput) -> list:
    if isinstance(images, (list, tuple)):
        return list(images)
    if torch.is_tensor(images) and images.ndim == 4:
        return list(images)
    if isinstance(images, np.ndarray) and images.ndim == 4:
        return list(images)
    return [images]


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
        if image_per_prompt and len(references) > 1 and len(prompts) > 1:
            if len(references) != len(prompts):
                raise ValueError("Provide one reference image or one image per prompt.")
            reference_groups = [[image] for image in references]
        elif image_per_prompt and len(references) == 1:
            reference_groups = [references] * len(prompts)
        else:
            reference_groups = [references] * len(prompts)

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
            group = reference_groups[prompt_index]
            if len(group) == len(references):
                group_indices = list(range(len(references)))
            else:
                group_indices = [prompt_index]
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
    def __call__(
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
    ):
        if image is not None and reference_images is not None:
            raise ValueError("Provide image or reference_images, not both.")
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
        }
        if references is None:
            return super().__call__(prompt, **call_args)
        if prompt is None or prompt_embeds is not None or prompt_attention_mask is not None:
            raise ValueError("Reference generation requires prompt text without precomputed prompt embeddings.")
        call_args["prompt_embeds"], call_args["prompt_attention_mask"] = self.encode_prompt(
            prompt,
            max_sequence_length,
            reference_images=references,
            reference_max_pixels=reference_max_pixels,
            image_per_prompt=image is not None,
        )
        return super().__call__(None, **call_args)
