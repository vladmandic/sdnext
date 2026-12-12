---
name: update-home
description: "Refresh the SD.Next GitHub Pages homepage's six curated model-family categories using repository catalogs, the video registry, and current popularity research, then sync related content to README.md."
argument-hint: "Optional: request audit-only mode or name categories to refresh; otherwise update all six categories."
---

# Update Homepage Model Categories

Maintain the model-family sections in `docs/index.html` and their presentation in `docs/style.css`. GitHub Pages publishes the repository's `docs/` directory as the site root; keep the homepage and its relative assets together there. Keep all category content in the HTML and do not add runtime API dependencies.

## When To Use

- Refreshing the homepage's Latest, Popular, Classic, Editing, Video, or Other model categories
- Updating model selection, release months, research snapshot, or model links

## Scope And Sources

- Use `data/reference-base.json` as the primary source for image-model identities, variants, and release months.
- Use `data/reference-community.json` and other `data/reference*.json` only to supplement image families that are not in the base catalog.
- Use `modules/video_models/models_def.py` as the authoritative source for video family availability and supported local variants.
- Use `wiki/Model-Support.md` for the broad family and variant inventory; retain the homepage's link to the full supported-model list and specifications.
- For popularity, perform fresh web research. Check recent Civitai generation/upload activity, Hugging Face trending/download signals, and active ComfyUI or comparable local-frontend support. Prefer observations from the most recent 60 days when sources provide dates. For Editing, also inspect current image-to-image trends and editing-specific evidence. For Video, research popular open-weight/self-hosted families.
- Record each source URL and its observation/retrieval date in the task report. If a source is inaccessible or lacks recent measurements, say so and use other sources rather than inventing a metric.

## Category Rules

1. **Latest**: Show exactly 10 distinct image-model families, selected by newest release month in `reference-base.json`. Collapse variants belonging to the same family, retain the newest recorded month, and show that month/year beside the family. Do not treat variants as separate family slots or merge distinct task families merely because they share a vendor (for example, FIBO and FIBO-Edit).
2. **Popular**: Show 10 open-weight image-model families selected from current community activity, Hugging Face downloads/trending, and local frontend support. Use a researched snapshot date. These signals have different time windows and must not be added or presented as a comparable universal score; avoid asserting a precise global rank. Families may overlap with other categories.
3. **Classic**: Cover the supported Stable Diffusion families and variants (1.x, 2.1, XL, 3.x, and Stable Cascade) and the supported FLUX variants (FLUX.1, FLUX.2, and FLUX.3, including size variants). Add a Community subsection for Illustrious and Pony. Verify against `wiki/Model-Support.md` and catalogs; do not imply that community fine-tunes or quantizations are separate base families.
4. **Editing**: Curate up to 10 supported image-editing families. Use `reference-base.json` as the primary inventory and current web research for popularity. Include the user's requested examples, FLUX Klein and Ideogram, when available. Group related task/version variants under one family and left-align the list.
5. **Video**: Show exactly five researched open-weight/self-hosted families that are available under family keys in `modules/video_models/models_def.py`. Group variants by family. Exclude hosted API-only families (including Google Veo/Omni) and link only to variants actually represented by the local registry.
6. **Other**: Show exactly 20 additional image-model families from the repository catalogs in a responsive two-column list; label the selection as non-exhaustive.

## Editing Rules

- Keep all content static and semantic: use headings, lists, and `<time datetime="YYYY-MM">` for release months.
- Preserve established wording unless a requested content change requires an update.
- After every homepage update, compare and synchronize the corresponding factual content in the root `README.md`: "What you can do", "Supported Workflows", all six "Supported AI Models" categories and examples, "Supported Platforms and Hardware", and "Getting started / Quick start". Update only content that is out of sync.
- Keep README model names, groupings, release months, examples, and links aligned with the homepage; retain the full supported-model and model-specification links. Render choices such as OS tabs as Markdown headings and lists rather than copying UI markup.
- Do not copy presentation-only details into README, such as layout, styling, theme controls, carousel behavior, SEO metadata, or responsive rules. Preserve README-only content such as its screenshot gallery.
- Preserve the system-default light/dark theme, existing navigation, and full-catalog links.
- Keep the Other category labeled non-exhaustive and retain the full-catalog links in the section intro. Categories may overlap.
- Keep popularity research links and detailed source notes in the task report, not as homepage citations or a separate footnote.
- Verify model links against the source records or authoritative model pages. Do not invent support or use a popular but unregistered video variant as an SD.Next-supported model.
- Make the card grid responsive using the existing homepage layout patterns; do not add frameworks or JavaScript for static category data.
- Update this skill index (`.github/skills/README.md`) only if this skill's location or purpose changes.
- By default, apply the homepage update. If the user requests audit-only mode, report proposed content without editing.

## Workflow

1. Inspect worktree status and preserve unrelated changes.
2. Read the homepage model section and its CSS, this skill, relevant catalog records, `wiki/Model-Support.md`, and video family definitions.
3. Build the six selections using the category rules. Group variants before counting families. For popularity categories, perform current web research and save source URLs, dates, and the actual signal/time window used.
4. Update only the relevant model markup in `docs/index.html` and category styles in `docs/style.css`.
5. Synchronize the related factual sections in `README.md`, keeping all six category selections and their links aligned while preserving README-only content and Markdown structure.
6. Validate category counts, family grouping, release months, external links, and preservation of the full supported-model/specifications links. Compare the README category names, examples, and other changed facts against the homepage.
7. Run `test/check-docs README.md` and targeted HTML/CSS lint if available; check JavaScript syntax if page scripts are touched. Render or inspect narrow, tablet, and desktop widths; verify there is no horizontal overflow or browser console error.

## Output Contract

Report:

- The six category selections and their item counts
- Popularity/research sources, source dates, and limits on comparability
- Files changed
- Validation commands and results, including responsive/browser checks when available
- Confirmation that README's corresponding factual sections were synchronized, while README-only content and unrelated worktree changes were preserved
