from types import SimpleNamespace

import torch

from pipelines.krea2.pipeline_krea2_ref import (
    REFERENCE_MODE_APPEND,
    REFERENCE_MODE_PREPEND,
    Krea2RefPipeline,
    _scale_image_features,
)
from pipelines.krea2.transformer_krea2 import Krea2Transformer2DModel, time_embed


def test_reference_sequence_order_matches_mode():
    image_tokens = torch.tensor([[[10.0], [11.0]]])
    position_ids = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0, 2.0, 2.0]]])
    attention_mask = torch.ones(1, 3, dtype=torch.bool)
    reference_tokens = torch.tensor([[[99.0]]])
    reference_position_ids = torch.tensor([[1.0, 0.0, 0.0]])

    appended = Krea2RefPipeline._append_reference_sequence(
        image_tokens, position_ids, attention_mask, 1, reference_tokens, reference_position_ids, REFERENCE_MODE_APPEND
    )
    prepended = Krea2RefPipeline._append_reference_sequence(
        image_tokens, position_ids, attention_mask, 1, reference_tokens, reference_position_ids, REFERENCE_MODE_PREPEND
    )

    assert appended[0].flatten().tolist() == [10.0, 11.0, 99.0]
    assert appended[1][0].tolist() == [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 1.0],
        [0.0, 2.0, 2.0],
        [1.0, 0.0, 0.0],
    ]
    assert prepended[0].flatten().tolist() == [99.0, 10.0, 11.0]
    assert prepended[1][0].tolist() == [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 1.0],
        [0.0, 2.0, 2.0],
    ]
    assert appended[2].all() and prepended[2].all()
    assert appended[3] == prepended[3] == 1


def test_reference_strength_scales_both_qwen_vision_channels():
    output = SimpleNamespace(
        pooler_output=(torch.ones(2, 3), torch.full((1, 3), 2.0)),
        deepstack_features=((torch.ones(3, 4), torch.full((1, 4), 2.0)),),
    )

    scaled = _scale_image_features(output, 0.25)

    torch.testing.assert_close(scaled.pooler_output[0], torch.full((2, 3), 0.25))
    torch.testing.assert_close(scaled.pooler_output[1], torch.full((1, 3), 0.5))
    torch.testing.assert_close(scaled.deepstack_features[0][0], torch.full((3, 4), 0.25))
    torch.testing.assert_close(scaled.deepstack_features[0][1], torch.full((1, 4), 0.5))


def test_append_mode_uses_zero_timestep_for_reference_tokens_only():
    model = Krea2Transformer2DModel(
        features=128,
        tdim=32,
        txtdim=64,
        heads=4,
        kvheads=2,
        multiplier=4,
        layers=1,
        patch=2,
        channels=4,
        txtlayers=3,
        txtheads=2,
        txtkvheads=2,
    ).eval()
    batch, text_length, target_length, reference_length = 1, 3, 4, 2
    image_length = target_length + reference_length
    timestep = torch.tensor([0.5])
    captured = []
    handle = model.blocks[0].register_forward_pre_hook(lambda _module, args: captured.append(args[1].detach()))
    try:
        with torch.no_grad():
            output = model(
                hidden_states=torch.randn(batch, image_length, model.config.channels * model.config.patch**2),
                encoder_hidden_states=torch.randn(batch, text_length, model.config.txtlayers, model.config.txtdim),
                timestep=timestep,
                position_ids=torch.zeros(batch, text_length + image_length, 3),
                attention_mask=torch.ones(batch, text_length + image_length, dtype=torch.bool),
                reference_seq_len=reference_length,
                return_dict=False,
            )[0]
    finally:
        handle.remove()

    real_tvec = model.tproj(
        model.tmlp(time_embed(timestep, model.tdim, device=model.device, dtype=model.dtype))
    )
    zero_tvec = model.tproj(
        model.tmlp(time_embed(torch.zeros_like(timestep), model.tdim, device=model.device, dtype=model.dtype))
    )
    expected = torch.cat(
        [
            real_tvec.expand(batch, text_length + target_length, -1),
            zero_tvec.expand(batch, reference_length, -1),
        ],
        dim=1,
    )
    torch.testing.assert_close(captured[0][:, : expected.shape[1]], expected)
    assert output.shape == (batch, image_length, model.config.channels * model.config.patch**2)
