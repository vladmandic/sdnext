---
name: scan-diffsynth
description: "Scan recent DiffSynth-Studio commit history and linked PR descriptions for model-integration updates, then create or incrementally update a concise SD.Next porting report."
argument-hint: "Optionally specify how many recent PRs to include when creating a new report"
---

# Scan DiffSynth-Studio Updates

Review recent commits on `modelscope/DiffSynth-Studio`'s `main` branch, identify their linked pull requests, and summarize relevant updates for SD.Next model integration and experimentation. For routine scans, use PR descriptions only and do not inspect diffs or source files. If the user explicitly requests a deeper scan of a specific PR, use the limited PR-specific review described below.

## When To Use

- The user wants a periodic scan of DiffSynth-Studio changes for model integration opportunities
- The user wants to identify recent models, features, or fixes that may be useful to experiment with in SD.Next
- The user asks to create or update `tmp/diffsynth-report.md`
- The user explicitly asks for a deeper, superficial porting-compatibility scan of a specific PR

## Context

SD.Next uses Hugging Face Diffusers for inference. DiffSynth-Studio is an alternative framework that can provide early support for new models and features, but its architecture and feature set differ from Diffusers. Assess porting value in terms of SD.Next and Diffusers compatibility, not as a recommendation to replace Diffusers.

## Report

Write the markdown report to `tmp/diffsynth-report.md`. Use this table header and column order:

| PR Number | Title | Date | Summary | Complexity | Verdict |
|---|---|---|---|---|---|

- Link the PR number to its GitHub pull request.
- Use the PR's merged date when available; otherwise use its creation date.
- Keep each summary to one sentence grounded in the PR title and description.
- Estimate porting complexity as `Low`, `Medium`, or `High`, with a brief description-based rationale.
- Use only these verdict labels: `Recommended`, `Consider`, and `Ignore`.
- Set verdicts according to SD.Next relevance:
  - DiffSynth-Studio-specific fixes or optimizations are `Ignore` because they do not apply to SD.Next's Diffusers-based inference stack.
  - New model support is `Recommended` because it is highly relevant to SD.Next's model integration and experimentation.
  - For other changes, use `Consider` or `Ignore` based on the PR description and explain the rationale concisely.
- Do not infer implementation details or claim Diffusers compatibility that the description does not establish. When the description is insufficient, say so and make the estimate tentative.
- Do not include PRs unrelated to model support, inference features, or fixes likely to affect model integration or experimentation.

## Optional PR-Specific Deeper Scan

Only perform this when the user explicitly identifies a PR and asks for a deeper scan. This is a targeted, superficial compatibility assessment, not an end-to-end code review.

- Inspect the PR description and only the relevant changed files or diff sections needed to understand the feature and its likely porting implications.
- Assess at a high level whether the change adds model support or depends on DiffSynth-specific architecture, APIs, or runtime behavior that may not map directly to SD.Next's Diffusers-based stack.
- Briefly identify likely SD.Next integration areas, estimated porting complexity, compatibility concerns, and important unknowns.
- Do not trace the full execution path, audit unrelated files, run tests, or implement the port.
- Summarize findings in the response and update the report.
- This standalone request does not require asking for a report PR count.

## Procedure

1. Check whether `tmp/diffsynth-report.md` already exists.
2. If it does not exist, ask the user how many recent PRs to include. Do not start the scan or create the report until the user supplies a count.
3. If it exists, preserve its current contents and scan only for relevant PRs newer than the newest report date. Do not ask for a count in this incremental mode.
4. Scan the `main` commit history newest-first using GitHub CLI/API. For each commit, find associated pull requests, deduplicate PRs, and inspect each candidate PR's title, body, URL, creation date, and merged date. Continue until the requested number of relevant PRs is collected in a new report, or until commits are older than the newest report date in incremental mode.
5. For routine scans, use the repository's PR description as the sole content source for the summary, complexity, and verdict. Do not open or analyze the PR diff or code. Apply the optional PR-specific deeper scan only when explicitly requested.
6. For a new report, create the table with the required header and the requested number of newest relevant PRs. For an existing report, append only relevant PRs newer than its newest date; do not duplicate PR numbers or rewrite existing rows.
7. If the scan finds no relevant newer PRs, leave an existing report unchanged and state that no new entries were found.
8. Report the date range scanned and the number of PRs added. Note that routine-scan complexity and verdict are estimates based on PR descriptions, not code review.

## GitHub CLI Guidance

Use the `gh` CLI for GitHub access. Inspect commit history on `main`, resolve commits to associated PRs, and fetch PR metadata and descriptions with `gh pr view`. Handle pagination as needed. Do not request or expose credentials; rely on the user's existing `gh` authentication.

## Pass Criteria

- A new report is gated on the user's requested PR count.
- Existing report content is preserved and only newer, non-duplicate rows are appended.
- Each included PR is linked and has all requested columns populated.
- Routine summaries and estimates are explicitly grounded in PR descriptions without code deep dives.
- A requested PR-specific deeper scan stays limited to superficial porting compatibility and complexity; it is not presented as an end-to-end review.
