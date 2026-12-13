"""Tiled one-step Diffusers pipeline for Kandinsky ImageSR 2.0."""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DiffusionPipeline
from diffusers.utils import BaseOutput
from PIL import Image

from modules.kansinskysr.baked_transformer import KandinskyImageSRBakedTransformer3DModel
from modules.kansinskysr.image_processor import image_to_tensor, tensor_to_pil
from modules.kansinskysr.tiling import boundary_aware_window, pad_to_min_tile, tile_positions

CREATIVITY_TIMESTEPS = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
DEFAULT_TIMESTEPS = {factor: values[4] for factor, values in CREATIVITY_TIMESTEPS.items()}


@dataclass
class KandinskyImageSROutput(BaseOutput):
    """Pipeline output containing one super-resolved image."""

    images: list[Image.Image] | np.ndarray | torch.Tensor


class KandinskyImageSRPipeline(DiffusionPipeline):
    """Prompt-free one-step pipeline for the Kandinsky ImageSR transformer."""

    model_cpu_offload_seq = "transformer->vae"
    _optional_components: list[str] = []
    _exclude_from_cpu_offload: list[str] = []

    def __init__(
        self,
        transformer: torch.nn.Module,
        vae: torch.nn.Module,
        upscale_factors: tuple[int, ...] | list[int] = (1, 2, 4),
        one_step_t_by_factor: dict[str, float] | None = None,
        tile_size: int = 1024,
        overlap: float = 0.25,
        text_sequence_length: int = 4,
        scale_factor: tuple[float, float, float] | list[float] = (1.0, 1.0, 1.0),
    ) -> None:
        super().__init__()
        self.register_modules(transformer=transformer, vae=vae)
        factors = tuple(int(value) for value in upscale_factors)
        timesteps = one_step_t_by_factor or DEFAULT_TIMESTEPS
        self.register_to_config(
            upscale_factors=list(factors),
            one_step_t_by_factor={str(key): float(value) for key, value in timesteps.items()},
            tile_size=int(tile_size),
            overlap=float(overlap),
            text_sequence_length=int(text_sequence_length),
            scale_factor=list(scale_factor),
        )

    @property
    def upscale_factors(self) -> tuple[int, ...]:
        return tuple(int(value) for value in self.config.get("upscale_factors", (1, 2, 4)))

    def _resolve_timestep(self, upscale_factor: int, creativity: int) -> float:
        if type(creativity) is not int or not 0 <= creativity <= 8:
            raise ValueError(f"creativity must be an integer from 0 to 8, got {creativity!r}")
        values = CREATIVITY_TIMESTEPS.get(upscale_factor)
        if values is None:
            raise ValueError(f"creativity presets are unavailable for x{upscale_factor}")
        timestep = values[creativity]
        baked_timesteps = getattr(self.transformer.config, "baked_timesteps", None)
        if baked_timesteps is not None and not any(abs(timestep - float(value)) <= 1e-6 for value in baked_timesteps):
            raise ValueError(
                f"creativity {creativity} at x{upscale_factor} selects an unsupported baked timestep {timestep}"
            )
        return timestep

    def _model_dtype(self) -> torch.dtype:
        if self.transformer.config.get("baked_visual_modulation", False):
            return torch.bfloat16
        visual_embeddings = getattr(self.transformer, "visual_embeddings", self.transformer)
        return next(visual_embeddings.parameters()).dtype

    def _vae_dtype(self) -> torch.dtype:
        return next(self.vae.parameters()).dtype

    def _inference_device(self) -> torch.device:
        offload_device = getattr(self, "_offload_device", None)
        return torch.device(offload_device) if offload_device is not None else self.device

    @staticmethod
    def _autocast(device: torch.device, dtype: torch.dtype):
        if device.type == "cpu" and dtype == torch.bfloat16:
            return torch.autocast(device_type="cpu", dtype=dtype)
        if device.type in ("cuda", "mps") and dtype in (torch.float16, torch.bfloat16):
            return torch.autocast(device_type=device.type, dtype=dtype)
        return nullcontext()

    def _encode(self, pixels: torch.Tensor, device: torch.device) -> torch.Tensor:
        vae_input = (pixels * 2.0 - 1.0).to(device=device, dtype=self._vae_dtype())
        encoded = self.vae.encode(vae_input)
        latent_dist = encoded.latent_dist if hasattr(encoded, "latent_dist") else encoded[0]
        return latent_dist.mode().float() * float(self.vae.config.scaling_factor)

    def _decode(self, latents: torch.Tensor) -> torch.Tensor:
        scaled = (latents / float(self.vae.config.scaling_factor)).to(dtype=self._vae_dtype())
        with self._autocast(latents.device, self._vae_dtype()):
            decoded = self.vae.decode(scaled)
        if hasattr(decoded, "sample"):
            decoded = decoded.sample
        elif isinstance(decoded, tuple):
            decoded = decoded[0]
        return (decoded.float().clamp(-1.0, 1.0) + 1.0) * 0.5

    def _infer_tile(self, pixels: torch.Tensor, timestep: float, device: torch.device) -> torch.Tensor:
        latents = self._encode(pixels, device)
        batch, _, height, width = latents.shape
        hidden_states = latents.permute(0, 2, 3, 1).unsqueeze(1)
        visual_condition = bool(getattr(self.transformer.config, "visual_cond", False))
        if visual_condition:
            mask = torch.ones(batch, 1, height, width, 1, device=device, dtype=hidden_states.dtype)
            hidden_states = torch.cat([hidden_states, hidden_states, mask], dim=-1)

        model_dtype = self._model_dtype()
        baked = getattr(self.transformer.config, "baked_timesteps", None) is not None
        text_length = int(self.config.get("text_sequence_length", 4))
        if baked:
            text = pooled = text_rope_pos = None
        else:
            text_dim = int(getattr(self.transformer.config, "in_text_dim", 3584))
            pooled_dim = int(getattr(self.transformer.config, "in_text_dim2", 768))
            text = torch.zeros(batch, text_length, text_dim, device=device, dtype=model_dtype)
            pooled = torch.zeros(batch, pooled_dim, device=device, dtype=model_dtype)
            text_rope_pos = torch.arange(text_length, device=device)

        patch_t, patch_h, patch_w = tuple(int(value) for value in self.transformer.config.patch_size)
        visual_rope_pos = (
            torch.arange(1 // patch_t, device=device),
            torch.arange(height // patch_h, device=device),
            torch.arange(width // patch_w, device=device),
        )
        model_t = torch.full((batch,), timestep * 1000.0, device=device, dtype=torch.float32)
        baked_args = {}
        if isinstance(self.transformer, KandinskyImageSRBakedTransformer3DModel):
            baked_args["baked_timestep_indices"] = self.transformer.timestep_indices(model_t)
        with self._autocast(device, model_dtype):
            prediction = self.transformer(
                hidden_states=hidden_states.to(dtype=model_dtype),
                encoder_hidden_states=text,
                timestep=model_t,
                pooled_projections=pooled,
                visual_rope_pos=visual_rope_pos,
                text_rope_pos=text_rope_pos,
                scale_factor=tuple(float(value) for value in self.config.get("scale_factor", (1.0, 1.0, 1.0))),
                return_dict=False,
                **baked_args,
            )
        if isinstance(prediction, tuple):
            prediction = prediction[0]
        elif hasattr(prediction, "sample"):
            prediction = prediction.sample
        prediction = prediction.squeeze(1).permute(0, 3, 1, 2).float()
        return self._decode(latents - timestep * prediction)

    @torch.no_grad()
    def __call__(
        self,
        image: Image.Image | np.ndarray | torch.Tensor | str,
        *,
        upscale_factor: int = 4,
        creativity: int = 4,
        overlap: float | None = None,
        output_type: str = "pil",
        return_dict: bool = True,
    ) -> KandinskyImageSROutput | tuple[Any]:
        upscale_factor = int(upscale_factor)
        if upscale_factor not in self.upscale_factors:
            raise ValueError(f"this model supports upscale factors {self.upscale_factors}, got {upscale_factor}")
        timestep = self._resolve_timestep(upscale_factor, creativity)
        tile_size = int(self.config.get("tile_size", 1024))
        overlap = float(self.config.get("overlap", 0.25) if overlap is None else overlap)
        if not 0.0 <= overlap < 1.0:
            raise ValueError("overlap must lie in [0, 1)")
        if tile_size <= 0 or tile_size % upscale_factor:
            raise ValueError("tile_size must be positive and divisible by upscale_factor")
        baked_latent_size = getattr(self.transformer.config, "baked_latent_size", None)
        if baked_latent_size is not None and tile_size != int(baked_latent_size) * 8:
            raise ValueError(f"this baked model requires tile_size={int(baked_latent_size) * 8}, got {tile_size}")

        input_tensor = image_to_tensor(image)
        input_tile = tile_size // upscale_factor
        stride = max(1, int(input_tile * (1.0 - overlap)))
        padded, original_h, original_w = pad_to_min_tile(input_tensor, input_tile)
        tops = tile_positions(padded.shape[-2], input_tile, stride)
        lefts = tile_positions(padded.shape[-1], input_tile, stride)
        device = self._inference_device()
        output_h, output_w = padded.shape[-2] * upscale_factor, padded.shape[-1] * upscale_factor
        accumulator = torch.zeros(1, 3, output_h, output_w, device=device)
        weights = torch.zeros(1, 1, output_h, output_w, device=device)

        from modules.logger import get_console
        from rich.progress import BarColumn, MofNCompleteColumn, Progress, TaskProgressColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn

        total_tiles = len(tops) * len(lefts)
        with Progress(
            TextColumn("[cyan]KandinskySR:"),
            BarColumn(),
            MofNCompleteColumn(),
            TaskProgressColumn(),
            TimeRemainingColumn(),
            TimeElapsedColumn(),
            TextColumn("[cyan]{task.description}"),
            console=get_console(),
        ) as progress:
            task = progress.add_task(total=total_tiles, description="starting...")
            for row, top in enumerate(tops):
                for col, left in enumerate(lefts):
                    tile = padded[:, :, top : top + input_tile, left : left + input_tile]
                    if upscale_factor != 1:
                        tile = F.interpolate(tile, size=(tile_size, tile_size), mode="bicubic", align_corners=False)
                    prediction = self._infer_tile(tile.clamp(0.0, 1.0), timestep, device)
                    window = boundary_aware_window(
                        tile_size,
                        tile_size,
                        top=row == 0,
                        bottom=row == len(tops) - 1,
                        left=col == 0,
                        right=col == len(lefts) - 1,
                        device=device,
                    )[None, None]
                    top_hr, left_hr = top * upscale_factor, left * upscale_factor
                    accumulator[:, :, top_hr : top_hr + tile_size, left_hr : left_hr + tile_size] += prediction * window
                    weights[:, :, top_hr : top_hr + tile_size, left_hr : left_hr + tile_size] += window
                    progress.update(
                        task,
                        advance=1,
                        description=f"tile={row + 1}/{len(tops)}x{col + 1}/{len(lefts)}",
                    )

        result = (accumulator / weights.clamp_min(1e-6))[
            :, :, : original_h * upscale_factor, : original_w * upscale_factor
        ].cpu()
        if output_type == "pil":
            images: list[Image.Image] | np.ndarray | torch.Tensor = [tensor_to_pil(result)]
        elif output_type == "np":
            images = result.permute(0, 2, 3, 1).numpy()
        elif output_type == "pt":
            images = result
        else:
            raise ValueError("output_type must be 'pil', 'np', or 'pt'")
        if not return_dict:
            return (images,)
        return KandinskyImageSROutput(images=images)
