import torch
from diffusers import AutoModel

from pipelines.native_transformer import DEFAULT_ACCEPTABLE_MISSING, TransformerSpec, split_fused_rows


KEY_RENAMES = (
    ("token_refiner.blocks.", "token_refiner.refiner_blocks."),
    ("time_embedder.proj_in.", "time_embedder.linear_1."),
    ("time_embedder.proj_out.", "time_embedder.linear_2."),
    ("video_patch_proj.", "proj_in."),
    ("audio_patch_proj.", "audio_proj_in."),
    ("condition_proj.", "context_embedder."),
    ("final_layer.norm.", "norm_out.norm."),
    ("final_layer.adaln_proj.linear.", "norm_out.linear."),
    ("final_layer.video_out.", "proj_out."),
    ("final_layer.audio_out.", "audio_proj_out."),
    (".attn.q_norm.", ".attn.norm_q."),
    (".attn.k_norm.", ".attn.norm_k."),
    (".attn.out_proj.", ".attn.to_out.0."),
    (".mlp.fc1.", ".ff.net.0.proj."),
    (".mlp.fc2.", ".ff.net.2."),
)
QKV_TARGETS = ("to_q", "to_k", "to_v")


def rename_key(key: str) -> str:
    if key == "adaln_t_table":
        return "time_embedder.table"
    if key.startswith("blocks."):
        key = f"transformer_blocks.{key[len('blocks.'):]}"
    for source, target in KEY_RENAMES:
        key = key.replace(source, target)
    return key


def convert_minimax_h3_pruned_state_dict(state_dict: dict) -> dict:
    """Convert pruned MiniMax-H3 single-file keys, keeping quantized QKV sidecars aligned."""
    converted = {}
    qkv_groups = {}

    for key, value in state_dict.items():
        if key == "rope.inv_freq":
            continue
        prefix, separator, suffix = key.partition(".attn.qkv_proj.")
        if separator:
            qkv_groups[(prefix, suffix)] = key
            continue

        new_key = rename_key(key)
        if new_key.endswith(".ff.net.0.proj.weight"):
            if value.ndim == 0 or value.shape[0] % 2:
                raise ValueError(f"MiniMax-H3 gated FFN weight must have two equal row groups: {key}")
            gate, value = torch.chunk(value, 2, dim=0)
            value = torch.cat((value, gate), dim=0)
        converted[new_key] = value

    for (prefix, suffix), key in qkv_groups.items():
        if suffix == "weight" and (state_dict[key].ndim == 0 or state_dict[key].shape[0] % 3):
            raise ValueError(f"MiniMax-H3 fused QKV weight must have three equal row groups: {key}")
        attention = rename_key(f"{prefix}.attn")
        targets = tuple(f"{attention}.{name}" for name in QKV_TARGETS)
        converted.update(split_fused_rows(state_dict, f"{prefix}.attn.qkv_proj", suffix, targets))

    return converted


def infer_minimax_h3_pruned_config(state_dict: dict) -> dict:
    table = state_dict.get("adaln_t_table")
    if table is None:
        return {}
    if table.ndim != 2:
        raise ValueError(f"MiniMax-H3 AdaLN table must be 2-D, got shape {tuple(table.shape)}")

    rank = table.shape[1]
    projection_ranks = {
        value.shape[1]
        for key, value in state_dict.items()
        if key.endswith(".adaln_proj.linear.weight") and value.ndim == 2
    }
    if projection_ranks and projection_ranks != {rank}:
        raise ValueError(f"MiniMax-H3 AdaLN table rank {rank} does not match projection ranks {sorted(projection_ranks)}")
    return {"time_embed_dim": rank}


MINIMAX_H3_PRUNED_SPEC = TransformerSpec(
    cls=AutoModel,
    converter=convert_minimax_h3_pruned_state_dict,
    converter_handles_quant=True,
    acceptable_missing=(*DEFAULT_ACCEPTABLE_MISSING, "time_embedder.basis"),
    infer_config=infer_minimax_h3_pruned_config,
    fp32_keys=("time_embedder.table",),
)
