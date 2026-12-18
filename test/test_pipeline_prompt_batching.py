from types import MethodType, SimpleNamespace

import torch

from pipelines.f_lite.pipeline import FLitePipeline
from pipelines.meissonic.pipeline import MeissonicPipeline


class StubTokenizer:
    def __call__(self, prompts, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([[sum(map(ord, text))] for text in prompts]))


class StubTextEncoder:
    def __call__(self, input_ids, **kwargs):
        ids = input_ids.float()
        hidden = ids.unsqueeze(-1)
        return SimpleNamespace(hidden_states=[hidden] * 8, text_embeds=ids)


def test_flite_negative_prompt_string_broadcasts_and_list_length_is_checked():
    pipeline = SimpleNamespace(
        _execution_device=torch.device("cpu"),
        tokenizer=StubTokenizer(),
        text_encoder=StubTextEncoder(),
    )
    pipeline.encode_prompt = MethodType(FLitePipeline.encode_prompt, pipeline)

    _, negative_embeds = pipeline.encode_prompt(
        ["prompt 1", "prompt 2"], "negative", dtype=torch.float32, return_index=-1
    )

    assert negative_embeds.shape[0] == 2
    torch.testing.assert_close(negative_embeds[0], negative_embeds[1])

    try:
        pipeline.encode_prompt(
            ["prompt 1", "prompt 2"], ["negative"], dtype=torch.float32, return_index=-1
        )
    except ValueError as exc:
        assert "batch size 1" in str(exc)
        assert "batch size 2" in str(exc)
    else:
        raise AssertionError("F-Lite accepted a mismatched negative prompt list")


class StubScheduler:
    config = SimpleNamespace(mask_token_id=0)
    order = 1
    timesteps = []

    def set_timesteps(self, steps, temperature, device):
        self.timesteps = [1]

    def step(self, model_output, timestep, sample, generator=None):
        return SimpleNamespace(prev_sample=sample)


class StubTransformer:
    config = SimpleNamespace(sample_size=4)

    def __call__(self, **kwargs):
        self.inputs = kwargs
        return torch.zeros_like(kwargs["hidden_states"])


class StubProgressBar:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def update(self):
        pass


def make_meissonic_call():
    transformer = StubTransformer()
    pipeline = SimpleNamespace(
        tokenizer=StubTokenizer(),
        text_encoder=StubTextEncoder(),
        transformer=transformer,
        scheduler=StubScheduler(),
        vae_scale_factor=2,
        _execution_device=torch.device("cpu"),
        progress_bar=lambda **kwargs: StubProgressBar(),
        maybe_free_model_hooks=lambda: None,
    )
    return MethodType(MeissonicPipeline.__call__, pipeline), transformer


def test_meissonic_negative_prompt_broadcast_and_repeat_interleave_order():
    call, transformer = make_meissonic_call()
    call(
        prompt=["prompt 1", "prompt 2"],
        negative_prompt="negative",
        num_images_per_prompt=2,
        num_inference_steps=1,
        height=8,
        width=8,
        guidance_scale=2,
        output_type="latent",
    )

    inputs = transformer.inputs
    negative_id = sum(map(ord, "negative"))
    prompt_ids = [sum(map(ord, prompt)) for prompt in ["prompt 1", "prompt 2"]]
    expected_order = [negative_id] * 4 + [prompt_ids[0]] * 2 + [prompt_ids[1]] * 2
    torch.testing.assert_close(inputs["pooled_projections"][:, 0], torch.tensor(expected_order, dtype=torch.float32))
    torch.testing.assert_close(
        inputs["encoder_hidden_states"][:, 0, 0], torch.tensor(expected_order, dtype=torch.float32)
    )


def test_meissonic_negative_prompt_list_length_is_checked():
    call, _ = make_meissonic_call()

    try:
        call(
            prompt=["prompt 1", "prompt 2"],
            negative_prompt=["negative"],
            num_images_per_prompt=1,
            num_inference_steps=1,
            height=8,
            width=8,
            guidance_scale=2,
            output_type="latent",
        )
    except ValueError as exc:
        assert "batch size 1" in str(exc)
        assert "batch size 2" in str(exc)
    else:
        raise AssertionError("Meissonic accepted a mismatched negative prompt list")


def test_meissonic_precomputed_prompt_embeddings_repeat_interleave_in_lockstep():
    call, transformer = make_meissonic_call()
    call(
        prompt_embeds=torch.tensor([[10.0], [20.0]]),
        encoder_hidden_states=torch.tensor([[[100.0]], [[200.0]]]),
        negative_prompt_embeds=torch.tensor([[30.0], [40.0]]),
        negative_encoder_hidden_states=torch.tensor([[[300.0]], [[400.0]]]),
        num_images_per_prompt=2,
        num_inference_steps=1,
        height=8,
        width=8,
        guidance_scale=2,
        output_type="latent",
    )

    inputs = transformer.inputs
    torch.testing.assert_close(
        inputs["pooled_projections"][:, 0],
        torch.tensor([30.0, 30.0, 40.0, 40.0, 10.0, 10.0, 20.0, 20.0]),
    )
    torch.testing.assert_close(
        inputs["encoder_hidden_states"][:, 0, 0],
        torch.tensor([300.0, 300.0, 400.0, 400.0, 100.0, 100.0, 200.0, 200.0]),
    )
