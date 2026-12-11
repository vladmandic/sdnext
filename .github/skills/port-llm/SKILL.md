---
name: port-llm
description: "Check Hugging Face LLM repos for Transformers 5.x and installed-venv compatibility before adding supported models to prompt enhancement or captioning; assess custom PyTorch caption taggers separately."
argument-hint: "Provide one or more Hugging Face model repo IDs"
---

# Integrate Transformers LLMs

Check each Hugging Face model repo independently. Confirm it uses a native Transformers implementation compatible with the project's active `venv` before changing any model registry. If a model is unsupported, report why and do not integrate it.

## When To Use

- Adding a Hugging Face text model to prompt enhancement
- Adding a vision-language model to the caption/VQA module
- Porting a custom PyTorch image classifier or tagger into captioning
- Checking whether a model works with the Transformers version installed in `venv`

## Scope And Licensing

This skill performs technical compatibility assessment, not legal analysis. Do not block a technically viable model solely because of its license metadata. This does not authorize copying third-party source code or bundling model assets; prefer a local implementation from documented architecture and public model artifacts.

## Custom PyTorch Caption Taggers

For an image-only classifier or tagger that is not a Transformers model, do not force it through `AutoModel` or add it to prompt enhancement. If the user requests a custom port, assess its PyTorch checkpoint, architecture, metadata, preprocessing, and installed dependencies, then use a dedicated module under `modules/caption/` and wire both caption selection loading and prediction dispatch. Treat this as a separate path from the Transformers compatibility gate. Do not execute repository Python code unless the user explicitly approves it.

## Compatibility Gate

For each repo ID, before editing:

1. Inspect the model card, `config.json`, tokenizer/processor configuration, and repository file list. Record the model type, architecture, modality, any `auto_map`, custom Python files, and required runtime.
2. Activate the repository's `venv` and record `transformers.__version__`.
3. Check the reference implementation's requirements and documentation for its Transformers version. If it requires or is tied to `transformers==4.x`, flag it as unsupported and stop integration; SD.Next supports `transformers==5.x` only. A `transformers_version` field in saved config is a clue, not by itself proof of a runtime dependency.
4. First check `AutoConfig.from_pretrained(repo_id, trust_remote_code=False)` and confirm the resulting config maps to a class supported by the installed Transformers version. Check the appropriate `AutoModel`/`AutoModelFor...` mapping and tokenizer or processor without loading model weights.
5. Do not treat `trust_remote_code=True`, a Hub `transformers` tag, or the presence of a `modeling_*.py` file as proof of compatibility. If custom remote code is required for the config, model, tokenizer, or processor, ask the user for explicit approval for that repo before executing the code. If approval is declined, mark the repo unsupported and stop integration.
6. After approval, inspect the remote Python files and their imported helpers, and check the reference implementation's requirements for Transformers 4.x-only dependencies or APIs. Then validate config, model, tokenizer, and processor resolution in the active `venv` with `trust_remote_code=True`, without loading full model weights. Integrate only if the remote implementation is compatible with the installed Transformers 5.x build; otherwise mark it unsupported. Scope remote-code trust to the explicitly approved repo(s), not as a global default.
7. For GGUF repos, verify the exact GGUF file, its architecture, the base model's config/class, the installed `transformers.integrations.ggml.GGUF_CONFIG_MAPPING` entry, and the application's GGUF load path. A GGUF model is eligible only when all of these are supported; use the repo's real file name and base model repo.
8. If the repo is gated or unavailable, stop and report the access blocker. Never print or expose authentication tokens.

Do not download full model weights just to establish class compatibility. Clearly distinguish config/class validation from a full model load or inference test.

## Modality And Registry Rules

- Add compatible text models to `scripts/prompt_enhance/options.py` in `Options.models`, following the existing entry format.
- Add a model to `Options.img2img` only when the model itself accepts image input. Verify modality from the model card and config; a text-only GGUF derivative is not vision-capable merely because its base model supports vision.
- If vision capability remains ambiguous after checking authoritative repo artifacts, ask the user before adding it to any vision registry.
- Add a vision-capable model to `modules/caption/models_def.py:vlm_models` only if `modules/caption/vqa.py` has a compatible load and inference path. Check both model-selection loading and the prediction dispatch, including model class, processor, image input format, and generation/output handling. Reuse an existing family handler where it is genuinely compatible; do not add a dropdown-only entry with no working VQA path.
- Do not add text-only models to `vlm_models` or image-input lists.
- If the model supports thinking/reasoning, show the existing reasoning symbol in its display name. For prompt enhancement, update `scripts/prompt_enhance/helpers.py:is_thinking_model` when needed. For caption models, use the existing `ui_symbols.reasoning` naming convention in `vlm_models`.
- In the changelog, label image-only taggers `(vision-only)`, text models `(text-only)`, and multimodal text/image models `(text & vision)`.

## Integration And Validation

1. Keep changes scoped to the supported model's required registry entries and any directly necessary loader fix. Preserve existing prompt-enhancement and caption behavior.
2. For every model actually integrated, add a bullet under the `**LLM**` subsection of the latest `## Update for YYYY-MM-DD` section in `CHANGELOG.md`, matching the existing format and noting modality as `(text-only)` or `(text & vision)`, for example: `  - add [Model Name](https://huggingface.co/<repo_id>) (text & vision)`. Classify from the model repo's verified capabilities, not only its base model. Create the `**LLM**` subsection if needed. Do not add changelog entries for models blocked by the compatibility gate.
3. Validate the installed Transformers version, native config/class resolution, and tokenizer/processor compatibility in the activated `venv`.
4. For prompt-enhancement script changes, run the relevant `check-scripts` audit and syntax/lint checks for touched Python files.
5. For a VQA model, verify its `vqa.py` load and prediction routes; run focused validation without downloading weights where possible. Report separately if a real load or inference was not performed.
6. Report each repo as supported or unsupported, with evidence, Transformers version/class, modality, thinking capability, registry changes, and any unverified runtime behavior.
