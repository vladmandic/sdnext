"""KandinskySR baked-modulation precision regression; no model weights or GPU required.

Run: python test/test-kandinskysr-precision.py
"""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.kansinskysr.baked_transformer import KandinskyImageSRBakedTransformer3DModel
from modules.kansinskysr.pipeline import KandinskyImageSRPipeline


class LatentDistribution:
    def __init__(self, value):
        self.value = value

    def mode(self):
        return self.value


class FakeVae(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(scaling_factor=1.0)

    def encode(self, pixels):
        return SimpleNamespace(latent_dist=LatentDistribution(F.avg_pool2d(pixels, 8)))

    def decode(self, latents):
        return SimpleNamespace(sample=F.interpolate(latents, scale_factor=8, mode="nearest"))


class TestKandinskySRPrecision(unittest.TestCase):
    def test_baked_modulation_uses_bf16_independent_of_weight_dtype(self):
        transformer = KandinskyImageSRBakedTransformer3DModel(
            in_visual_dim=3,
            out_visual_dim=3,
            time_dim=8,
            patch_size=(1, 1, 1),
            model_dim=12,
            ff_dim=24,
            num_visual_blocks=1,
            axes_dims=(2, 2, 2),
            baked_timesteps=(0.15,),
            baked_latent_size=2,
            baked_visual_modulation=True,
        )
        pipeline = KandinskyImageSRPipeline(transformer, FakeVae(), tile_size=16)

        self.assertEqual(next(transformer.visual_embeddings.parameters()).dtype, torch.float32)
        self.assertEqual(pipeline._model_dtype(), torch.bfloat16) # pylint: disable=protected-access
        result = pipeline._infer_tile(torch.zeros(1, 3, 16, 16), 0.15, torch.device("cpu")) # pylint: disable=protected-access

        self.assertEqual(result.shape, (1, 3, 16, 16))
        self.assertTrue(torch.isfinite(result).all())
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            direct = transformer(
                hidden_states=torch.zeros(1, 1, 2, 2, 3, dtype=torch.bfloat16),
                encoder_hidden_states=None,
                timestep=torch.tensor([150.0]),
                pooled_projections=None,
                visual_rope_pos=(torch.arange(1), torch.arange(2), torch.arange(2)),
                text_rope_pos=None,
                return_dict=False,
            )
        self.assertEqual(direct.shape, (1, 1, 2, 2, 3))


if __name__ == "__main__":
    unittest.main()
