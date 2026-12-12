#!/usr/bin/env python
"""Read-only locale/source audit; literal matches are review candidates, not proof."""

import argparse
import ast
import json
import re
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CROSS_REFERENCE = re.compile(r"<b><i>(.*?)</i></b>", re.DOTALL)
LABEL_CALLS = {"Accordion", "Button", "Tab"}
SOURCE_SUFFIXES = {".css", ".html", ".js", ".jsx", ".py", ".ts", ".tsx"}
SKIP_DIRECTORIES = {".git", "__pycache__", "node_modules"}


def static_string(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr) and all(isinstance(value, ast.Constant) and isinstance(value.value, str) for value in node.values):
        return "".join(value.value for value in node.values)
    if isinstance(node, ast.Call) and node.args and isinstance(node.func, ast.Name) and node.func.id in {"_", "gettext", "localize"}:
        return static_string(node.args[0])
    return None


def call_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def source_files(roots):
    files = set()
    for root in roots:
        if root.is_file() and root.suffix in SOURCE_SUFFIXES:
            files.add(root)
        elif root.is_dir():
            files.update(path for path in root.rglob("*") if path.is_file() and path.suffix in SOURCE_SUFFIXES and not SKIP_DIRECTORIES.intersection(path.parts))
    return sorted(files)


def scan_source(files):
    contents = []
    labels = defaultdict(list)
    errors = []
    for path in files:
        source = path.read_text(encoding="utf-8", errors="replace")
        contents.append(source)
        if path.suffix != ".py":
            continue
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError as exc:
            errors.append(f"{path.relative_to(ROOT)}:{exc.lineno}: {exc.msg}")
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = call_name(node.func)
            label = next((static_string(keyword.value) for keyword in node.keywords if keyword.arg == "label" and static_string(keyword.value) is not None), None)
            if label is None and name == "OptionInfo" and len(node.args) > 1:
                label = static_string(node.args[1])
            if label is None and name in LABEL_CALLS and node.args:
                label = static_string(node.args[0])
            if label is None:
                continue
            elem_id = next((static_string(keyword.value) for keyword in node.keywords if keyword.arg in {"elem_id", "id"} and static_string(keyword.value) is not None), "")
            labels[label].append((path, node.lineno, elem_id))
    return "\n".join(contents).casefold(), labels, errors


def read_locale(path):
    with path.open("r", encoding="utf-8") as file:
        document = json.load(file)
    entries = [(section, entry) for section, records in document.items() for entry in records]
    return document, entries


def make_report(locale_entries, source_text, source_labels, parse_errors, source_count):
    labels = {entry.get("label", "") for _, entry in locale_entries}
    normalized_labels = {label.casefold() for label in labels}
    ids = {entry.get("id", "") for _, entry in locale_entries if entry.get("id", "")}
    empty_hints = [(section, entry) for section, entry in locale_entries if not entry.get("hint", "")]
    duplicate_groups = defaultdict(list)
    for section, entry in locale_entries:
        duplicate_groups[entry.get("label", "").casefold()].append((section, entry))
    duplicate_groups = {label: entries for label, entries in duplicate_groups.items() if len(entries) > 1}
    long_labels = [(section, entry) for section, entry in locale_entries if len(entry.get("label", "")) > 63]
    long_hints = [(section, entry) for section, entry in locale_entries if len(entry.get("hint", "")) > 500]
    broken_references = []
    for section, entry in locale_entries:
        for target in CROSS_REFERENCE.findall(entry.get("hint", "")):
            if target not in labels:
                broken_references.append((section, entry, target))
    unmatched = [(section, entry) for section, entry in locale_entries if entry.get("label", "") and entry["label"].casefold() not in source_text]

    missing_code_labels = []
    for label, occurrences in source_labels.items():
        if not label or label.casefold() in normalized_labels:
            continue
        unmatched_occurrences = [item for item in occurrences if not item[2] or item[2] not in ids]
        if unmatched_occurrences:
            missing_code_labels.append((label, unmatched_occurrences[0]))

    output = [
        f"locale entries: {len(locale_entries)}; source files scanned: {source_count}",
        f"empty hints: {len(empty_hints)}",
    ]
    for section, entry in empty_hints:
        output.append(f"EMPTY\t{section}\t{entry.get('id', '')}\t{entry.get('label', '')}\t{entry.get('ui', '')}")
    output.append(f"duplicate labels: {len(duplicate_groups)}")
    for label, entries in duplicate_groups.items():
        locations = ", ".join(f"{section}:{entry.get('id', '')}" for section, entry in entries)
        output.append(f"DUPLICATE\t{label!r}\t{locations}")
    output.append(f"long labels: {len(long_labels)}")
    for section, entry in long_labels:
        output.append(f"LONG_LABEL\t{section}\t{len(entry.get('label', ''))}\t{entry.get('label', '')}")
    output.append(f"long hints: {len(long_hints)}")
    for section, entry in long_hints:
        output.append(f"LONG_HINT\t{section}\t{len(entry.get('hint', ''))}\t{entry.get('label', '')}")
    output.append(f"broken cross-references: {len(broken_references)}")
    for section, entry, target in broken_references:
        output.append(f"BROKEN_REFERENCE\t{section}\t{entry.get('label', '')}\t{target}")
    output.append(f"unmatched locale entries by literal source search: {len(unmatched)}")
    for section, entry in unmatched:
        output.append(f"UNMATCHED\t{section}\t{entry.get('id', '')}\t{entry.get('label', '')}\t{entry.get('ui', '')}")
    output.append(f"literal UI labels absent from locale: {len(missing_code_labels)}")
    for label, (path, line, elem_id) in missing_code_labels:
        output.append(f"MISSING_CODE_LABEL\t{label}\t{path.relative_to(ROOT)}:{line}\tid={elem_id}")
    output.append(f"Python parse errors: {len(parse_errors)}")
    output.extend(f"PYTHON_PARSE_ERROR\t{error}" for error in parse_errors)
    return "\n".join(output) + "\n"


def resolve_path(path):
    return path if path.is_absolute() else ROOT / path


def main():
    parser = argparse.ArgumentParser(description="Audit English UI hints against literal labels in project source.")
    parser.add_argument("--locale", type=Path, default=Path("ui/locale/locale_en.json"), help="Locale JSON path, relative to the repository root.")
    parser.add_argument("--source-root", type=Path, action="append", help="Source directory or Python file; may be supplied more than once.")
    parser.add_argument("--output", type=Path, help="Write the scan report to this path instead of stdout.")
    args = parser.parse_args()

    locale_path = resolve_path(args.locale)
    roots = [resolve_path(path) for path in args.source_root] if args.source_root else [ROOT / "modules", ROOT / "scripts", ROOT / "extensions-builtin", ROOT / "ui"]
    missing_paths = [path for path in [locale_path, *roots] if not path.exists()]
    if missing_paths:
        parser.error("Path not found: " + ", ".join(str(path) for path in missing_paths))

    files = source_files(roots)
    _, entries = read_locale(locale_path)
    source_text, source_labels, parse_errors = scan_source(files)
    report = make_report(entries, source_text, source_labels, parse_errors, len(files))
    if args.output:
        output_path = resolve_path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")
    else:
        print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
