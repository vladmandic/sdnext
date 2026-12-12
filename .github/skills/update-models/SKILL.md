---
name: update-models
description: "Reconcile all SD.Next model reference catalogs with wiki/Models.md and wiki/Model-Support.md, making minimal documentation updates where coverage is missing or stale."
argument-hint: "Optional: request report-only mode or specify trusted metadata sources; otherwise scan every reference catalog and update both wiki pages as needed."
---

# Model Wiki Synchronization

Use this skill to keep the model-family support list and model overview aligned with every catalog in `data/reference*.json`.

## When To Use

- Updating model family or variant coverage in the wiki
- Checking whether catalog changes require updates to the model overview pages
- Reconciling both wiki model pages against all reference catalogs

## Guidance

- Follow `.github/instructions/wiki.instructions.md` for wiki edits.
- Use `.github/skills/reference-catalog/SKILL.md` for catalog identity, category, duplicate, and metadata conventions.
- The wiki is a Git submodule. Check its status separately and preserve unrelated wiki edits.

## Scope And Source Of Truth

- Always scan every file matching `data/reference*.json`; do not limit the inventory to `reference-base.json`.
- Update only `wiki/Models.md` and `wiki/Model-Support.md`.
- Treat reference catalogs as the source for model names, repository paths, variants, subfolders, categories, and catalog sizes/dates.
- Do not modify reference JSON files, thumbnails, loaders, or other documentation as part of this task. Report catalog defects separately; use `reference-catalog` when catalog edits are requested.
- By default, apply needed wiki edits. If the user requests report-only mode, do not edit.

## Documentation Semantics

- `wiki/Model-Support.md` is a family-and-variant support list. Ensure every distinct supported family and meaningful version or task variant represented by the catalogs is covered. Group related entries using the page's existing concise bullet style.
- `wiki/Models.md` is a technical overview table. Reconcile every `reference-base` record to a row; a grouped row is acceptable only when it clearly identifies every covered version. Use other catalogs to identify relevant families or distinct variants, but do not add one row per quantization, Nunchaku conversion, community fine-tune, or distilled checkpoint. Respect the page's existing notes and scope.
- Do not confuse a repository path with a unique model identity. Treat `variant` and `subfolder` as part of the record identity; repeated paths may represent distinct partitions or conversions.
- Do not duplicate family bullets or table rows that already cover the same family/version. Update incomplete or stale coverage in place where possible.

## Workflow

1. Check the repository worktree and `git -C wiki status`; preserve all unrelated changes.
2. Read both target pages and confirm their current headings, bullet conventions, table columns, and notes before editing.
3. Parse every `data/reference*.json` file. Stop and report malformed catalogs rather than making assumptions from partial data.
4. Build an in-memory mapping for every record, retaining catalog category, display name, path, `variant`, `subfolder`, and relevant description/date/size metadata. Group records into families and meaningful versions without collapsing distinct subfolder variants.
5. Reconcile the mapping against both wiki pages:
   - Check all distinct families and meaningful variants against `Model-Support.md`.
   - Map every `reference-base` record to explicit coverage in `Models.md`.
   - Use non-base catalogs as coverage evidence, but preserve the overview's existing editorial scope.
6. Verify factual technical fields before adding them. Use official model cards, repository configuration, license files, or other authoritative sources for architecture, parameter counts, text encoders, autoencoders, licenses, and release dates. Catalog metadata can inform size and date but does not prove unrelated technical facts.
7. Make minimal edits to the two target wiki pages only. Keep the existing table schema and conventions; leave unverifiable technical cells blank and report the missing evidence rather than guessing.
8. Re-parse all catalogs and verify the record-to-wiki mapping after edits. Check for duplicate or omitted family/version coverage and malformed Markdown tables or links.
9. Run `test/check-docs wiki/Models.md wiki/Model-Support.md` when available. Report if it cannot run; do not install tooling solely for this check.

## Common Failure Modes To Prevent

- Scanning only `reference-base.json` and missing families present in other catalogs
- Adding a separate wiki row for every quantized, community, or distilled checkpoint
- Merging entries that share a repository path but differ by `variant` or `subfolder`
- Guessing architecture, parameter counts, text encoders, autoencoders, license, or release date
- Reformatting unrelated wiki sections or editing catalog/thumbnail files
- Overwriting unrelated changes in the wiki submodule

## Output Contract

Provide:

- Catalog files and record counts scanned
- Family/variant coverage results for each wiki page
- Exact wiki edits made, grouped by page
- Unresolved or ambiguous records and the evidence still needed
- Markdown validation command and result
- Confirmation that catalog data and unrelated files were left unchanged
