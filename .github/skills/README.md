# Repo Skills

This folder contains repo-local Copilot skills for recurring SD.Next tasks.

## Available Skills

- `port-model`
  File: `port-model/SKILL.md`
  Use when adding or porting a model family into SD.Next and Diffusers as a research and engineering task without vendor-license assessment; invokes `port-pipeline` when no upstream implementation exists, and includes `TransformerSpec`/`native_spec` requirements for `generic.load_transformer`, explicit base-model dispatch through `load_diffuser_force`, conditional flow-sampler and VAE-family registry updates, and wiki updates for new base models.

- `port-llm`
  File: `port-llm/SKILL.md`
  Use when checking Hugging Face LLM repos for Transformers 5.x and installed-venv compatibility, or assessing a custom PyTorch image tagger for captioning; asks before using custom remote code and updates the latest changelog LLM entry with model modality.

- `port-pipeline`
  File: `port-pipeline/SKILL.md`
  Use when assessing and porting a custom pipeline implementation into a Diffusers pipeline class; requires a scope/complexity summary and user confirmation before implementation, and invokes `port-model` afterward to complete applicable SD.Next model integration.

- `debug-model`
  File: `debug-model/SKILL.md`
  Use when a new or existing SD.Next/Diffusers model integration fails during detect, load, prompt encode, sample, or output handling.

- `check-api`
  File: `check-api/SKILL.md`
  Use when auditing API endpoints in `modules/api/api.py` and delegated API modules for route parameter correctness plus request/response signature consistency.

- `check-schedulers`
  File: `check-schedulers/SKILL.md`
  Use when auditing scheduler registrations from `modules/sd_samplers_diffusers.py` to verify class loadability, config validity against scheduler capabilities, and `SamplerData` correctness.

- `check-models`
  File: `check-models/SKILL.md`
  Use when running an end-to-end model integration audit covering loaders, detect/routing parity, reference catalogs, and custom pipeline API contracts.

- `check-processing`
  File: `check-processing/SKILL.md`
  Use when validating txt2img/img2img/control processing workflows from UI submit definitions to backend execution with parameter, type, and initialization checks.

- `check-ui`
  File: `check-ui/SKILL.md`
  Use when auditing Python-to-JavaScript UI bindings for Gradio `_js` callbacks, verifying `window` exposure and `ui/globals.d.ts` registration.

- `check-paths`  
  File: `check-paths/SKILL.md`  
  Use when auditing model-loading calls to verify `cache_dir` routing for `from_pretrained` and `from_single_file`.

- `check-scripts`
  File: `check-scripts/SKILL.md`
  Use when auditing `scripts/*.py` for correct Script overrides (`__init__`, `title`, `show`) and verifying `ui()` output compatibility with `run()` or `process()` parameters.

- `scripts`
  File: `scripts/SKILL.md`
  Use when creating or modifying SD.Next files under `scripts/*`; distinguishes generation scripts, postprocessing scripts, and standalone utilities, and refers to `check-scripts` for audits.

- `github-issues`
  File: `github-issues/SKILL.md`
  Use when reading SD.Next GitHub issues with `[Issues]` in title and producing a markdown summary with status and suggested next steps for each issue.

- `github-features`
  File: `github-features/SKILL.md`
  Use when reading SD.Next GitHub issues with `[Feature]` in title and producing a markdown summary with status and suggested next steps for each issue.

- `analyze-model`
  File: `analyze-model/SKILL.md`
  Use when analyzing an external model URL to classify implementation style and estimate SD.Next porting difficulty before coding.

- `discover-models`
  File: `discover-models/SKILL.md`
  Use when discovering the latest significant new base models on Hugging Face across text-to-image, image-to-image, text-to-video, and image-to-video categories, filtering out finetunes and LoRAs, then writing a fresh markdown report to `tmp/hf-models-report.md`.

- `diffusers-code`
  File: `diffusers-code/SKILL.md`
  Use when creating or editing code to be compliant with Hugging Face diffusers conventions, including PR-ready change preparation for diffusers.

- `scan-diffsynth`
  File: `scan-diffsynth/SKILL.md`
  Use when scanning recent DiffSynth-Studio commits and linked PR descriptions for model-integration updates, then creating or incrementally updating `tmp/diffsynth-report.md`.

- `reference-catalog`
  File: `reference-catalog/SKILL.md`
  Use when maintaining and validating model reference catalogs in `data/reference*.json`, including duplicate checks, thumbnail alignment, and checking every `reference-base` entry against `wiki/Model-Support.md` and `wiki/Models.md`.

- `update-models`
  File: `update-models/SKILL.md`
  Use when reconciling every `data/reference*.json` catalog with model-family coverage in `wiki/Model-Support.md` and model rows in `wiki/Models.md`, applying minimal wiki updates where needed.

- `update-home`
  File: `update-home/SKILL.md`
  Use when refreshing the GitHub Pages homepage's curated Latest, Popular, Classic, Editing, Video and Other model-family sections using reference catalogs, the video registry and current popularity research, then syncing related factual content to `README.md`.

- `fix-lint`
  File: `fix-lint/SKILL.md`
  Use when running the full lint workflow in strict order and fixing issues as needed (`pre-commit`, `eslint`, `ruff`, `pylint`), while ignoring findings explicitly marked with `TODO`.

- `todo`
  File: `todo/SKILL.md`
  Use when scanning the full codebase for `TODO` markers and producing a markdown document with proposed next steps for each item.

- `update-docs`
  File: `update-docs/SKILL.md`
  Use when reading markdown files from `wiki/` to correct markdown syntax, improve readability, and optionally normalize structure/links while preserving technical meaning.

- `update-hints`
  File: `update-hints/SKILL.md`
  Use when scanning `modules/ui*.py`, `scripts/*.py`, built-in extensions, and `ui/locale/locale_en.json` to create missing hints, detect duplicates, flag incorrect hints without auto-updating them, and generate a categorized audit report; uses the reusable read-only scanner `test/scan_hints_audit.py`.

- `translate-hints`
  File: `translate-hints/SKILL.md`
  Use when translating `ui/locale/locale_en.json` labels and hints into one target language or all configured languages directly with the agent as translator (replaces the old `test/localize.mjs` Gemini workflow), producing `ui/locale/locale_<lang>.json`; requires the user to specify a language code or 'all'.

## Notes

- Keep skills narrowly task-oriented and reusable.
- Prefer referencing existing repo patterns over generic framework advice.
- Update this index when adding new repo-local skills.
