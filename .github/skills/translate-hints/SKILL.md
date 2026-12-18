---
name: translate-hints
description: "Translate ui/locale/locale_en.json labels and hints into a target language (or all configured languages) directly with the agent as translator, writing ui/locale/locale_<lang>.json; no Google API key or Node script required."
argument-hint: "Target language code (e.g. 'tb', 'de', 'zh') or 'all' for every configured language"
---

# Translate Hints

Translate the English source locale `ui/locale/locale_en.json` into one target locale or all configured locales. The agent performs the translation directly (no Google API key, no Node script). The source is always `ui/locale/locale_en.json`; the output is `ui/locale/locale_<lang>.json` for each target language.

This skill replaces the old `test/localize.mjs` Gemini workflow.

## When To Use

- Translating UI labels and hints into a specific language after `update-hints` changed `locale_en.json`.
- Generating locale files for languages that do not yet have a `ui/locale/locale_<lang>.json`.
- Refreshing existing locales after significant English source changes.
- Adding a new target language from the configured language table.

Do NOT use this skill for editing `ui/locale/locale_en.json` itself (that is `update-hints`) or for manual override files (`ui/locale/override_*.json`), which are hand-maintained and never generated.

## Inputs

The user must specify a target:

- A single language code from the table below (e.g. `translate-hints tb` reads `ui/locale/locale_en.json` and writes `ui/locale/locale_tb.json`).
- `all` to translate into every configured language.

If the target is missing or ambiguous, ask which language code(s) to use. Use codes only for file naming; map names like "German" to `de` via the table.

## Supported Languages

| Code | Language |
| --- | --- |
| tb | English: Techno-Babble |
| nb | English: For-N00bs |
| hr | Croatian |
| es | Spanish |
| it | Italian |
| xx | Esperanto |
| qq | Latin |
| fr | French |
| de | German |
| pt | Portuguese |
| ru | Russian |
| zh | Chinese |
| ja | Japanese |
| ko | Korean |
| hi | Hindi |
| ar | Arabic |
| bn | Bengali |
| ur | Urdu |
| id | Indonesian |
| vi | Vietnamese |
| tr | Turkish |
| sr | Serbian |
| po | Polish |
| he | Hebrew |
| tlh | Klingon |

The `tb` and `nb` entries are stylized English (techno-babble and n00b-speak); keep their structure English but apply the flavor to all translatable words while preserving tags and short tokens.

## Translation Rules

Apply these rules when producing `localized` and `hint` values:

- Fields `id`, `label` and `reload` are preserved from original, byte-identical.
- Field `localized` is a translated version of field `label`.
- If field `localized` would be less than 3 characters, do not translate it and keep it as is.
- Field `hint` is translated in-place.
- Use the alphabet and writing system of the target language.
- Use terminology commonly used in the target language for software interfaces, especially in the context of Stable Diffusion and Generative AI.
- Do not leave non-translated words in the output, except for technical terms that have no widely accepted translation in the target language; in such cases, provide a transliteration or a brief explanation in parentheses.
- HTML tags in hints (`<b>`, `<b><i>...</i></b>`, `<i>`, `<code>`, `<br>`) are preserved intact around translated prose; never translate tag contents unless the tag content is itself descriptive text in `localized`.
- Every line present in the source must be present in the output, as valid JSON matching the schema below.

Output schema per entry:

```json
{"id": "...", "label": "...", "localized": "translated label", "hint": "translated hint", "reload": "..."}
```

Keep optional fields only when present in the source (e.g. `reload`, `ui` are copied through unchanged when they exist).

## Procedure

### 1. Resolve Targets

- Map the requested code(s) against the language table. If the user said `all`, target every code in the table.
- Read `ui/locale/locale_en.json` and note its sections (`_`, `a`-`z`, `reference`) and entry counts.

### 2. Translate Section by Section

For each target language, for each section:

1. Read the section array from `ui/locale/locale_en.json`.
2. Translate `localized` and `hint` in-place per the rules; copy `id`, `label`, `reload` (and any other pass-through fields like `ui`) unchanged.
3. Preserve source ordering and entry count exactly; do not skip, merge, or reorder entries.
4. For large sections, translate in chunks and assemble incrementally to keep quality high; do not truncate or summarize hints.
5. Write each finished language to `ui/locale/locale_<lang>.json`, formatted with 2-space indentation (matching existing generated locales).

For `all`, process languages sequentially and report progress per language. If a section fails or its quality is doubtful, complete the remaining ones and report the incomplete language rather than writing a partial file.

### 3. Validate Output

For each produced or refreshed locale:

```bash
cd /home/vlado/dev/sdnext
jq empty ui/locale/locale_<lang>.json
source venv/bin/activate
python test/validate-locale.py
pnpm exec eslint -- ui/locale/locale_<lang>.json
```

Then verify alignment against the source:

- Section keys and entry counts match `locale_en.json` exactly.
- `id`, `label`, `reload` (and other pass-through fields) are identical to `locale_en.json`; only `localized` and `hint` differ.
- HTML tags inside translated `hint` strings are intact and balanced.
- No untranslated English prose remains, except permitted technical terms with transliteration/explanation.

### 4. Report

Summarize in the response:

- Target language codes translated and output files written or refreshed.
- Per-language entry counts and validation status (`jq`, `validate-locale.py`, `eslint`).
- Any incomplete languages or validation anomalies requiring follow-up.

## Pitfalls

- Never write entries out of order or drop entries; downstream localization tooling expects the `_`/`a`-`z`/`reference` section structure with per-section arrays.
- `ui/locale/locale_en.json` and `ui/locale/override_*.json` are not outputs; only `ui/locale/locale_<lang>.json` files are generated by this skill.
- Short labels (icon glyphs, `⟲`, `🎲️`, etc.) keep their original `localized` value when under 3 characters.
- Do not translate tag names inside `<code>` blocks unless the block content is a natural-language phrase.
- Keep the language table in this skill aligned with `languages` in `test/localize.mjs` if that script is still used elsewhere; when removing the script, remove the sync note.
