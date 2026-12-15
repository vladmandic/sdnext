from dataclasses import replace

from diffusers import LTX2VideoTransformer3DModel

from pipelines.native_transformer import TransformerSpec, make_default_spec


_DIFFUSERS_SPEC = make_default_spec(LTX2VideoTransformer3DModel)
_DIFFUSERS_CONVERTER = _DIFFUSERS_SPEC.converter
PROMPT_ADALN_RENAMES = (
    ("audio_prompt_adaln_single.", "audio_prompt_adaln."),
    ("prompt_adaln_single.", "prompt_adaln."),
)


def convert_ltx2_transformer_state_dict(state_dict: dict) -> dict:
    if _DIFFUSERS_CONVERTER is None:
        raise ValueError("Diffusers does not provide an LTX2 transformer checkpoint converter")

    converted = {}
    for key, value in state_dict.items():
        for source, target in PROMPT_ADALN_RENAMES:
            if key.startswith(source):
                key = f"{target}{key[len(source):]}"
                break
        converted[key] = value
    return _DIFFUSERS_CONVERTER(converted)


LTX2_SPEC = replace(_DIFFUSERS_SPEC, converter=convert_ltx2_transformer_state_dict)


def get_ltx2_spec(cls: type, subfolder: str) -> TransformerSpec:
    return replace(LTX2_SPEC, cls=cls, subfolder=subfolder)
