"""Focused tests for MOSS-Image img2img latent and schedule handling."""

from types import SimpleNamespace

import pytest
import torch
from PIL import Image

import pipelines.moss.moss_image_ref as moss_image_ref
from pipelines.moss.moss_image import MOSSImageFlowMatchScheduler, MOSSImagePipeline, MOSSImageTransformer
from pipelines.moss.moss_image_i2i import _encode_image, _pack_latents, _prepare_mask, _prepare_schedule
from pipelines.moss.moss_image_ref import MossRefPipeline, REFERENCE_MAX_PIXELS
from pipelines.moss.moss_image_inpaint import MOSSImageInpaintPipeline
from pipelines.moss.moss_transformer_2d import MOSSImageTransformer2DModel
from pipelines.model_moss import _normalize_reference_mode


def test_moss_reference_mode_preserves_legacy_boolean_values():
    assert _normalize_reference_mode(False) == 'disabled'
    assert _normalize_reference_mode(True) == 'vision-only'
    for mode in ('disabled', 'vision-only', 'append', 'prepend'):
        assert _normalize_reference_mode(mode) == mode
    with pytest.raises(ValueError, match='Unsupported MOSS reference mode'):
        _normalize_reference_mode('unknown')


def test_sdnq_text_encoder_class_matches_checkpoint_config():
    import transformers
    from pipelines.generic_text_encoder import get_shared

    cls = transformers.Qwen3_5TextModel
    assert cls.config_class.__name__ == 'Qwen3_5TextConfig'
    target_repo, args = get_shared(
        cls,
        'OzzyGT/MOSS_Image_SFT_sdnq_dynamic_4bit',
        subfolder='text_encoder',
    )
    assert target_repo == 'OzzyGT/MOSS_Image_Base_sdnq_dynamic_4bit'
    assert args.get('subfolder') == 'text_encoder'


def test_img2img_encoding_accepts_transformer_in_channels_config():
    class FakeVae:
        dtype = torch.float32
        bn = torch.nn.BatchNorm2d(128)
        config = SimpleNamespace(batch_norm_eps=1e-5)

        def encode(self, pixels):
            latents = torch.zeros(pixels.shape[0], 32, 4, 4, device=pixels.device)
            return SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda generator: latents))

    pipe = SimpleNamespace(
        vae=FakeVae(),
        vae_scale_factor=8,
        patch_size=2,
        transformer=SimpleNamespace(dtype=torch.float32, config=SimpleNamespace(in_channels=128)),
    )

    encoded = _encode_image(pipe, Image.new('RGB', (16, 16)), 16, 16, torch.device('cpu'), None)

    assert encoded.shape == (1, 128, 2, 2)


def test_upstream_transformer_layout_runs_with_padded_prompt_masks():
    transformer = MOSSImageTransformer2DModel(
        in_channels=4,
        num_layers=1,
        num_refiner_layers=1,
        num_attention_heads=2,
        attention_head_dim=8,
        ffn_dim=16,
        text_embed_dim=12,
        timestep_embed_dim=8,
    )
    expected_keys = {
        'context_refiner.0.attn.to_qkv.weight',
        'transformer_blocks.0.attn.to_q.weight',
        'transformer_blocks.0.ff_in.weight',
    }
    assert expected_keys <= set(transformer.state_dict())

    output = transformer(
        torch.randn(2, 4, 2, 2),
        torch.tensor([500, 300]),
        torch.randn(2, 3, 12),
        torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool),
    )

    assert output.sample.shape == (2, 4, 2, 2)


def test_moss_transformers_accept_appended_and_prepended_reference_latents():
    cases = (
        (
            MOSSImageTransformer(
                dim=16,
                ffn_dim=32,
                num_heads=2,
                num_layers=1,
                text_dim=12,
                freq_dim=8,
                latent_channels=4,
            ),
            12,
        ),
        (
            MOSSImageTransformer2DModel(
                in_channels=4,
                num_layers=1,
                num_refiner_layers=1,
                num_attention_heads=2,
                attention_head_dim=8,
                ffn_dim=16,
                text_embed_dim=12,
                timestep_embed_dim=8,
            ),
            12,
        ),
    )
    for transformer, text_dim in cases:
        hidden = torch.randn(1, 4, 2, 3)
        prompt = torch.randn(1, 3, text_dim)
        reference = torch.randn(1, 4, 2, 2)
        for mode in ('append', 'prepend'):
            output = transformer(
                hidden,
                torch.tensor([500]),
                prompt,
                reference_latents=[[reference]],
                reference_mode=mode,
            )
            assert output.sample.shape == hidden.shape


def test_moss_append_reference_tokens_use_zero_timestep_modulation():
    class CaptureModulation(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.values = []

        def forward(self, hidden_states, rope, modulation, skip=False):
            self.values.append(modulation.detach().clone())
            return hidden_states

    transformer = MOSSImageTransformer(
        dim=16,
        ffn_dim=32,
        num_heads=2,
        num_layers=1,
        text_dim=12,
        freq_dim=8,
        latent_channels=4,
    )
    capture = CaptureModulation()
    transformer.layers[0] = capture
    hidden = torch.randn(1, 4, 2, 2)
    prompt = torch.randn(1, 2, 12)

    transformer(hidden, torch.tensor([0]), prompt)
    zero_modulation = capture.values.pop()
    transformer(
        hidden,
        torch.tensor([500]),
        prompt,
        reference_latents=[[torch.randn(1, 4, 1, 2)]],
        reference_mode='append',
    )
    append_modulation = capture.values.pop()

    assert append_modulation.shape == (1, 8, 6, 16)
    torch.testing.assert_close(append_modulation[:, 4:6], zero_modulation.unsqueeze(1).expand(-1, 2, -1, -1))


def test_moss_reference_latent_encoding_normalizes_packed_vae_output():
    class FakeVae:
        dtype = torch.float32
        bn = torch.nn.BatchNorm2d(128)
        config = SimpleNamespace(batch_norm_eps=1e-5, force_upcast=False)

        def encode(self, pixels):
            height, width = pixels.shape[-2] // 8, pixels.shape[-1] // 8
            latents = torch.zeros(pixels.shape[0], 32, height, width)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latents))

    pipe = SimpleNamespace(
        vae=FakeVae(),
        vae_scale_factor=8,
        transformer=SimpleNamespace(dtype=torch.float32, config=SimpleNamespace(in_channels=128)),
        _execution_device=torch.device('cpu'),
    )

    reference_latents = MossRefPipeline._encode_reference_latents(
        pipe,
        [Image.new('RGB', (32, 32))],
        [[0]],
    )

    assert len(reference_latents) == 1
    assert len(reference_latents[0]) == 1
    assert reference_latents[0][0].shape == (1, 128, 2, 2)


def test_pack_latents_is_inverse_of_pipeline_unpatchify():
    raw_latents = torch.randn(2, 32, 8, 12)
    packed = _pack_latents(raw_latents)
    bn = torch.nn.BatchNorm2d(128)
    bn.running_mean.copy_(torch.randn_like(bn.running_mean))
    bn.running_var.copy_(torch.rand_like(bn.running_var) + 0.5)
    epsilon = 1e-5
    standard_deviation = torch.sqrt(bn.running_var + epsilon).view(1, -1, 1, 1)
    mean = bn.running_mean.view(1, -1, 1, 1)
    normalized = (packed - mean) / standard_deviation
    pipe = SimpleNamespace(vae=SimpleNamespace(bn=bn, config=SimpleNamespace(batch_norm_eps=epsilon)))

    decoded_latents = MOSSImagePipeline.unpack_latents(pipe, normalized)

    torch.testing.assert_close(decoded_latents, raw_latents)


def test_img2img_strength_selects_fraction_of_denoising_schedule():
    for strength in (0.3, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0):
        scheduler = MOSSImageFlowMatchScheduler()
        actual_sigma, original = _prepare_schedule(scheduler, 50, strength, torch.device("cpu"))
        total_steps = len(original[0])
        expected_steps = max(1, int(total_steps * strength**0.5))
        start_index = total_steps - expected_steps

        assert len(scheduler.timesteps) == expected_steps
        assert scheduler.sigmas[0].item() == actual_sigma == original[1][start_index].item()
        assert scheduler.sigmas[-1].item() == 0
        assert len(scheduler.sigmas) == len(scheduler.timesteps) + 1


def test_inpaint_mask_matches_packed_latent_grid():
    pipe = SimpleNamespace(vae_scale_factor=8, patch_size=2)
    mask = torch.ones(1, 1, 1024, 1024)

    prepared = _prepare_mask(pipe, mask, 1024, 1024, torch.device("cpu"))

    assert prepared.shape == (1, 1, 64, 64)


def test_reference_pipeline_passes_image_as_condition_without_img2img_latents(monkeypatch):
    image = Image.new("RGB", (32, 32))
    encoded = (torch.zeros(1, 2, 4), torch.ones(1, 2, dtype=torch.bool))
    recorded = {}

    pipe = object.__new__(MossRefPipeline)
    pipe.encode_prompt = lambda prompt, max_sequence_length, **kwargs: recorded.update(
        prompt=prompt,
        max_sequence_length=max_sequence_length,
        **kwargs,
    ) or encoded

    def fake_call(self, prompt=None, **kwargs):
        return prompt, kwargs

    monkeypatch.setattr(MOSSImagePipeline, "__call__", fake_call)

    prompt, kwargs = MossRefPipeline.__call__(pipe, "edit prompt", image=image, guidance_scale=1.0)

    assert prompt is None
    assert recorded["reference_images"] is image
    assert recorded["image_per_prompt"] is True
    assert recorded["reference_max_pixels"] == REFERENCE_MAX_PIXELS
    assert kwargs["latents"] is None
    assert kwargs["prompt_embeds"] is encoded[0]
    assert "image" not in kwargs


def test_reference_modes_pass_vae_tokens_and_require_an_image(monkeypatch):
    image = Image.new("RGB", (32, 32))
    encoded = (torch.zeros(1, 2, 4), torch.ones(1, 2, dtype=torch.bool))
    reference_latents = [[torch.zeros(1, 128, 2, 2)]]
    pipe = object.__new__(MossRefPipeline)
    pipe.encode_prompt = lambda *args, **kwargs: encoded
    pipe._encode_reference_latents = lambda references, groups: reference_latents

    def fake_call(self, prompt=None, **kwargs):
        return prompt, kwargs

    monkeypatch.setattr(MOSSImagePipeline, "__call__", fake_call)

    prompt, kwargs = MossRefPipeline.__call__(
        pipe,
        "edit prompt",
        image=image,
        reference_mode="append",
        guidance_scale=1.0,
    )

    assert prompt is None
    assert kwargs["reference_mode"] == "append"
    assert kwargs["reference_latents"] == reference_latents
    assert kwargs["latents"] is None

    with pytest.raises(ValueError, match="requires an image"):
        MossRefPipeline.__call__(pipe, "prompt", reference_mode="prepend")


def test_reference_pipeline_without_image_keeps_text_to_image_call(monkeypatch):
    recorded = {}
    pipe = object.__new__(MossRefPipeline)

    def fake_call(self, prompt=None, **kwargs):
        recorded.update(prompt=prompt, kwargs=kwargs)
        return "t2i"

    monkeypatch.setattr(MOSSImagePipeline, "__call__", fake_call)

    assert MossRefPipeline.__call__(pipe, "plain prompt") == "t2i"
    assert recorded["prompt"] == "plain prompt"
    assert recorded["kwargs"]["latents"] is None


def test_reference_prompt_inserts_vision_embeddings(monkeypatch):
    class FakeTokenizer:
        token_ids = {"<|image_pad|>": 3, "<|vision_start|>": 4, "<|vision_end|>": 5}

        def convert_tokens_to_ids(self, token):
            return self.token_ids[token]

        def apply_chat_template(self, *args, **kwargs):
            return "formatted prompt"

        def __call__(self, prompt, return_tensors):
            return SimpleNamespace(input_ids=torch.tensor([[1, 4, 3, 5, 2]]))

    class FakeVisionEncoder:
        dtype = torch.float32
        config = SimpleNamespace(to_dict=lambda: {})

        def __call__(self, pixel_values, grid_thw, return_dict):
            return SimpleNamespace(pooler_output=torch.full((1, 4), 7.0))

    class FakeVisionProcessor:
        merge_size = 1

        def __call__(self, images, return_tensors, size):
            assert size["longest_edge"] == REFERENCE_MAX_PIXELS
            return {
                "pixel_values": torch.zeros(1, 3, 28, 28),
                "image_grid_thw": torch.tensor([[1, 1, 1]]),
            }

    class FakeTextEncoder:
        config = SimpleNamespace(to_dict=lambda: {})

        def __init__(self):
            self.embedding = torch.nn.Embedding(8, 4)

        def get_input_embeddings(self):
            return self.embedding

        def __call__(self, inputs_embeds, **kwargs):
            return SimpleNamespace(last_hidden_state=inputs_embeds)

    class FakeQwen3_5Model:
        def __init__(self, config):
            pass

        def get_rope_index(self, input_ids, **kwargs):
            positions = torch.arange(input_ids.shape[1]).view(1, 1, -1).expand(3, 1, -1)
            return positions, None

    monkeypatch.setattr(moss_image_ref, "Qwen3_5Model", FakeQwen3_5Model)
    pipe = SimpleNamespace(
        _execution_device=torch.device("cpu"),
        text_encoder=FakeTextEncoder(),
        tokenizer=FakeTokenizer(),
        vision_encoder=FakeVisionEncoder(),
        vision_processor=FakeVisionProcessor(),
    )

    embeds, mask = MossRefPipeline.encode_prompt(
        pipe,
        "a prompt",
        reference_images=Image.new("RGB", (32, 32)),
    )

    torch.testing.assert_close(embeds[0, 2], torch.full((4,), 7.0))
    assert mask.tolist() == [[True, True, True, True, True]]


def test_inpaint_task_switch_preserves_reference_components():
    class FakeVisionEncoder(torch.nn.Linear):
        @property
        def dtype(self):
            return self.weight.dtype

    class FakeVisionProcessor:
        pass

    transformer = MOSSImageTransformer(
        dim=16,
        ffn_dim=32,
        num_heads=2,
        num_layers=1,
        text_dim=8,
        freq_dim=8,
        latent_channels=4,
    )
    vision_encoder = FakeVisionEncoder(4, 4)
    vision_processor = FakeVisionProcessor()
    pipe = MossRefPipeline(
        transformer=transformer,
        scheduler=MOSSImageFlowMatchScheduler(),
        vision_encoder=vision_encoder,
        vision_processor=vision_processor,
    )

    inpaint_pipe = MOSSImageInpaintPipeline.from_pipe(pipe)

    assert inpaint_pipe.vision_encoder is vision_encoder
    assert inpaint_pipe.vision_processor is vision_processor
