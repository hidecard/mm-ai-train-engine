#!/usr/bin/env python3
"""Check that every referenced GitHub label is in the canonical list.

Parses, with the standard library only (no YAML dependency):

  * ``.github/labels.yml`` -- the canonical label list
    (``name`` / ``color`` / ``description`` entries);
  * ``.github/ISSUE_TEMPLATE/*.yml`` -- each ``labels:`` line
    (flow list, single value, or block list);
  * ``docs/community/good-first-issues.md`` -- each
    ``**Labels:**`` line (backtick-quoted label names).

Fails (exit 1) when:

  * a template or draft references a label that is not canonical
    (exact, case-sensitive match -- GitHub silently drops unknown
    template labels, so this is the failure that matters most);
  * a canonical label name is duplicated (case-insensitively);
  * a canonical color is not exactly 6 hex digits (no ``#``);
  * a canonical description (or name) is empty / missing;
  * a required input file is missing or unparseable.

Prints an ``OK`` summary and exits 0 otherwise.

Usage:
    python3 scripts/check-labels.py [--root DIR]

``--root`` defaults to the repository root (the parent of this
script's directory); it exists so the checker can be exercised
against a scratch copy without touching the real tree.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

COLOR_RE = re.compile(r"^[0-9a-fA-F]{6}$")
# A canonical entry starts with "- name: ..." (any key order is
# tolerated); following indented "key: value" lines belong to it.
ENTRY_START_RE = re.compile(r"^-\s+(name|color|description)\s*:\s*(.*)$")
ENTRY_KEY_RE = re.compile(r"^\s+(name|color|description)\s*:\s*(.*)$")
LABELS_LINE_RE = re.compile(r"^(\s*)labels\s*:\s*(.*)$")
BLOCK_ITEM_RE = re.compile(r"^(\s*)-\s+(.*)$")
BACKTICK_RE = re.compile(r"`([^`]+)`")
QUOTED_RE = re.compile(r'"([^"]*)"|\'([^\']*)\'')


def parse_scalar(raw: str) -> str:
    """Return the string value of a simple YAML scalar.

    Handles double-quoted, single-quoted, and plain scalars, and
    strips a trailing ``# comment`` from plain scalars. This is
    deliberately small: the canonical file only uses quoted
    one-line values, and anything fancier is a authoring error
    this checker should surface, not silently accept.
    """
    text = raw.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        try:
            return str(json.loads(text))
        except json.JSONDecodeError:
            return text[1:-1]
    if len(text) >= 2 and text[0] == "'" and text[-1] == "'":
        return text[1:-1].replace("''", "'")
    # Plain scalar: a " #" sequence starts a comment.
    hash_at = text.find(" #")
    if hash_at != -1:
        text = text[:hash_at].rstrip()
    return text


def parse_canonical(path: Path, errors: list[str]) -> list[dict]:
    """Parse .github/labels.yml into a list of entry dicts."""
    if not path.is_file():
        errors.append(f"{path}: canonical label file is missing")
        return []
    entries: list[dict] = []
    current: dict | None = None
    for lineno, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        start = ENTRY_START_RE.match(line)
        if start:
            current = {"_line": lineno}
            entries.append(current)
            current[start.group(1)] = parse_scalar(start.group(2))
            continue
        key = ENTRY_KEY_RE.match(line)
        if key and current is not None:
            field = key.group(1)
            if field in current:
                errors.append(
                    f"{path}:{lineno}: duplicate '{field}:' in the "
                    f"label entry starting at line {current['_line']}"
                )
            current[field] = parse_scalar(key.group(2))
            continue
        # A top-level "labels:" key wrapping the list is tolerated;
        # anything else is not part of the canonical format.
        if re.match(r"^labels\s*:\s*$", line):
            continue
        errors.append(
            f"{path}:{lineno}: cannot parse line in canonical label "
            f"file: {line.strip()!r}"
        )
    if not entries:
        errors.append(f"{path}: no label entries found")
    return entries


def validate_canonical(
    path: Path, entries: list[dict], errors: list[str]
) -> dict[str, dict]:
    """Validate canonical entries; return {exact name: entry}."""
    canonical: dict[str, dict] = {}
    seen_casefold: dict[str, str] = {}
    for entry in entries:
        line = entry["_line"]
        name = (entry.get("name") or "").strip()
        color = (entry.get("color") or "").strip()
        description = (entry.get("description") or "").strip()
        if not name:
            errors.append(f"{path}:{line}: label entry has an empty name")
            continue
        folded = name.casefold()
        if folded in seen_casefold:
            errors.append(
                f"{path}:{line}: duplicate canonical label name "
                f"{name!r} (already defined as "
                f"{seen_casefold[folded]!r})"
            )
        else:
            seen_casefold[folded] = name
            canonical[name] = entry
        if not COLOR_RE.match(color):
            errors.append(
                f"{path}:{line}: label {name!r} has a bad color "
                f"{color!r} (want exactly 6 hex digits, no '#')"
            )
        if not description:
            errors.append(
                f"{path}:{line}: label {name!r} has an empty description"
            )
    return canonical


def split_flow_items(inner: str) -> list[str]:
    """Split the inside of a ``[a, b]`` flow list into label names."""
    inner = inner.strip()
    if not inner:
        return []
    quoted = [a or b for a, b in QUOTED_RE.findall(inner)]
    if quoted:
        return [item.strip() for item in quoted]
    return [parse_scalar(part) for part in inner.split(",") if part.strip()]


def parse_template_labels(path: Path) -> list[tuple[str, int]]:
    """Return [(label, lineno), ...] from a template's labels: lines."""
    found: list[tuple[str, int]] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    index = 0
    while index < len(lines):
        match = LABELS_LINE_RE.match(lines[index])
        if not match:
            index += 1
            continue
        indent, value = match.group(1), match.group(2).strip()
        lineno = index + 1
        if value.startswith("["):
            # Flow list; tolerate it wrapping over several lines.
            flow = value
            while "]" not in flow and index + 1 < len(lines):
                index += 1
                flow += " " + lines[index].strip()
            inner = flow[flow.find("[") + 1 : flow.rfind("]")]
            found.extend((name, lineno) for name in split_flow_items(inner))
        elif value:
            # Single label on the same line (may contain spaces,
            # e.g. labels: good first issue).
            found.append((parse_scalar(value), lineno))
        else:
            # Block list: following, more-indented "- item" lines.
            lookahead = index + 1
            while lookahead < len(lines):
                item = BLOCK_ITEM_RE.match(lines[lookahead])
                if not item or len(item.group(1)) <= len(indent):
                    break
                found.append(
                    (parse_scalar(item.group(2)), lookahead + 1)
                )
                lookahead += 1
            index = lookahead - 1
        index += 1
    return [(name, line) for name, line in found if name]


def parse_draft_labels(path: Path, errors: list[str]) -> list[tuple[str, int]]:
    """Return [(label, lineno), ...] from **Labels:** draft lines."""
    if not path.is_file():
        errors.append(f"{path}: good-first-issues draft file is missing")
        return []
    found: list[tuple[str, int]] = []
    for lineno, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        marker = "**Labels:**"
        if marker not in line:
            continue
        rest = line.split(marker, 1)[1]
        names = [name.strip() for name in BACKTICK_RE.findall(rest)]
        if not names:
            names = [
                parse_scalar(part)
                for part in rest.split(",")
                if part.strip()
            ]
        found.extend((name, lineno) for name in names if name)
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository root (default: parent of scripts/)",
    )
    args = parser.parse_args(argv)
    root = args.root

    errors: list[str] = []
    canonical_path = root / ".github" / "labels.yml"
    entries = parse_canonical(canonical_path, errors)
    canonical = validate_canonical(canonical_path, entries, errors)

    references: list[tuple[str, Path, int]] = []

    template_dir = root / ".github" / "ISSUE_TEMPLATE"
    templates = sorted(template_dir.glob("*.yml")) + sorted(
        template_dir.glob("*.yaml")
    )
    if not templates:
        errors.append(f"{template_dir}: no issue templates found")
    template_refs = 0
    for template in templates:
        for name, lineno in parse_template_labels(template):
            references.append((name, template, lineno))
            template_refs += 1

    drafts_path = root / "docs" / "community" / "good-first-issues.md"
    draft_labels = parse_draft_labels(drafts_path, errors)
    for name, lineno in draft_labels:
        references.append((name, drafts_path, lineno))

    by_casefold = {name.casefold(): name for name in canonical}
    for name, source, lineno in references:
        if name in canonical:
            continue
        hint = ""
        close = by_casefold.get(name.casefold())
        if close is not None:
            hint = f" (canonical spelling is {close!r} -- case matters)"
        errors.append(
            f"{source}:{lineno}: referenced label {name!r} is not in "
            f"the canonical list (.github/labels.yml){hint}; GitHub "
            f"would silently drop it"
        )

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        print(
            f"check-labels: {len(errors)} problem(s) found",
            file=sys.stderr,
        )
        return 1

    referenced = sorted({name for name, _, _ in references})
    unused = sorted(set(canonical) - set(referenced))
    print(
        f"OK: {len(canonical)} canonical labels "
        f"({', '.join(sorted(canonical))}); "
        f"{template_refs} template label reference(s) in "
        f"{len(templates)} template file(s); "
        f"{len(draft_labels)} good-first-issue label reference(s); "
        f"{len(referenced)} distinct referenced label(s), all canonical"
        + (f"; unused canonical: {', '.join(unused)}" if unused else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
