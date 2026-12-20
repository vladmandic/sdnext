---
name: discover-models
description: "Discover the latest significant new base models on Hugging Face across text-to-image, image-to-image, text-to-video, and image-to-video categories, filtering out finetunes and LoRAs, then write a fresh markdown report to tmp/hf-models-report.md."
argument-hint: "Optionally override the per-category target count (default 5-10)"
---

# Discover Significant Hugging Face Models

Query Hugging Face for recently released models in each generation category, keep only significant or original base models (not finetunes or derived weights), and write a fresh markdown report.

## When To Use

- The user wants to find recent significant new models on Hugging Face.
- The user asks to create or refresh `tmp/hf-models-report.md`.
- The user asks "what is new in T2I/I2I/T2V/I2V" or similar.

## Categories

Query these four categories via the Hugging Face public API:

| Category | pipeline_tag |
|---|---|
| T2I | `text-to-image` |
| I2I | `image-to-image` |
| T2V | `text-to-video` |
| I2V | `image-to-video` |

Do not use `sort=modified` as the primary discovery signal: it surfaces re-uploads of old repos. Verified discovery signals, in order of preference:

1. Trending pages (HTML, no auth): `https://huggingface.co/models?sort=trending&pipeline_tag=<tag>&p=<page>` — lists model links (`href="/owner/name"`); filter out `spaces/`, `datasets/`, and non-repo paths. This is the best signal for what is currently significant.
2. API likes-ordered window: `sort=likes&direction=-1&since=<YYYY-MM-DD>` with recent-modified filtering; note `since` matches last-modified, so filter results locally by `createdAt` to drop old repos merely touched recently. Paginate tolerantly; some cursor/sort combinations return HTTP 400 and should be skipped.

## Querying Hugging Face

The models API rejects `sort=created`, `sort=modified`, and `sort=trending`; only `sort=downloads` and `sort=likes` are valid. Use the public REST API per repo id and per tag; no authentication is required for reads:

```bash
# per-tag likes window
curl -sG "https://huggingface.co/api/models" \
  --data-urlencode "pipeline_tag=<tag>" \
  --data-urlencode "sort=likes" --data-urlencode "direction=-1" \
  --data-urlencode "since=<YYYY-MM-DD>" --data-urlencode "limit=100"
# per-repo metadata
curl -s "https://huggingface.co/api/models/<owner>/<name>"
# raw model card
curl -sL "https://huggingface.co/<owner>/<name>/raw/main/README.md"
```

- Combine trending-page ids with the likes-window results and deduplicate to build the candidate set per category.
- Each result includes `id`, `createdAt`, `likes`, `downloads`, `tags`, and `safetensors.total`; metadata per repo is fetched from `huggingface.co/api/models/<id>` (parallel requests are fine).
- Prefer a small Python script in the venv using `urllib`/`requests` with `ThreadPoolExecutor` and per-request HTTP error tolerance. A working reference implementation exists at `tmp/hf_discover_fetch.py`. Store any helper scripts in `tmp/`.
- Do not require a Hugging Face token; skip any command that prompts for login.

## Significance Filter

Keep only significant or original models. Target roughly 5-10 per category; if the user supplies a count, use it; if fewer than the target qualify, report what qualifies without padding.

Exclude:

- LoRAs and other small derived weights: `tags` containing `lora`, `lycoris`, `loha`, `oft`, `t2i-adapter`, or repos whose safetensors total is under ~1B parameters when a base model is expected.
- Finetunes of established families: repos whose name, tags, or card indicate they are based on an existing base such as SD1.5, SD2.x, SDXL, Pony, Illustrious, NoobAI, Flux (dev/schnell derivatives), SD3/MediaPipe community mixes, Wan/HunyuanVideo/LTX finetunes, or Qwen-Image/Chroma finetunes.
- Merges, style packs, and quantization-only re-uploads of existing models (GGUF conversions, FP8 copies, community merges).
- Non-model repos: spaces, datasets, demo-only repos, and repos with no usable weights.

Include when any of the following holds:

- A genuinely new architecture, base model, or model family released for the first time.
- A major first-party new release or new major version from an established lab that introduces architectural or capability change (not a minor checkpoint bump or a re-served finetune).
- A model that fills a distinct new capability (for example, the first open native text-to-video model from a new lab), even if released quietly.

When metadata alone is ambiguous, judge from the repository title, tags, and card summary; fetch the model page or `README` only for borderline candidates. State the rationale for inclusion in one short phrase.

## Report

Write the report fresh on every run, overwriting any existing `tmp/hf-models-report.md`. Use one table per category with this header and column order:

| Model | URL | Released | Likes | Downloads | Significance |
|---|---|---|---|---|---|

- Sort each table newest-first.
- `Released` is the `createdAt` date in `YYYY-MM-DD` form.
- `Significance` is one short phrase: what makes the model new or original (for example, "new autoregressive video base from <lab>").
- Rank tables within the report by significance, most significant first, and note the scan date and pipeline tags used at the top.
- Do not invent capabilities; ground each entry in API metadata or the model card. Mark uncertain entries as tentative.

## Procedure

1. Confirm `tmp/` exists; create it if missing.
2. For each of the four categories, fetch recently created models from the API, paginating until at least 100 candidates are collected or no more recent results exist.
3. Apply the exclusion filters programmatically first (tags, size, obvious finetune family keywords), then apply agent judgment to the shortlist to keep only significant or original models, cross-checking likes/downloads for significance ranking.
4. Resolve borderline candidates with a quick look at the model card before deciding to include or drop them.
5. Write the report fresh to `tmp/hf-models-report.md`, overwriting previous content.
6. Report the scan date, per-category candidate counts, and how many models qualified per category.

## Pass Criteria

- All four categories were queried with `sort=created`, not `sort=modified`.
- LoRAs, merges, quantization re-uploads, and finetunes of established families are excluded.
- Each included model has a grounded one-phrase significance rationale; uncertain entries are marked tentative.
- The report is written fresh to `tmp/hf-models-report.md` with the required table format and newest-first ordering.
- Helper scripts used for filtering, if any, are stored in `tmp/`.
