"""Parse the small YAML subset used by agent markdown files.

Supported shapes inside ``---`` fences:

* ``key: value`` scalars (quoted, booleans, integers, floats, null)
* inline lists (``a, b`` or ``[a, b]``)
* block lists (``- item``)
* literal (``|``) and folded (``>``) block scalars
* one level of nested mappings (``key:`` + indented ``sub: value``)

Anything more complex is a deliberate error rather than a silent guess.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


class FrontmatterError(ValueError):
    """Raised when the frontmatter fence or body shape is invalid."""


@dataclass(frozen=True)
class FrontmatterDocument:
    metadata: Mapping[str, Any] = field(default_factory=dict)
    body: str = ""


def parse_frontmatter(text: str) -> FrontmatterDocument:
    if text.startswith("\ufeff"):
        text = text[1:]
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return FrontmatterDocument({}, text)

    closing: int | None = None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            closing = index
            break
    if closing is None:
        raise FrontmatterError("frontmatter is not closed with ---")

    metadata = _parse_metadata(lines[1:closing])
    body = "\n".join(lines[closing + 1 :]).lstrip("\n")
    return FrontmatterDocument(metadata, body)


def _parse_metadata(lines: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    index = 0
    while index < len(lines):
        raw = lines[index]
        if not raw.strip() or raw.lstrip().startswith("#"):
            index += 1
            continue
        if raw[0].isspace():
            raise FrontmatterError(f"unexpected indentation: {raw!r}")

        key, separator, remainder = raw.partition(":")
        if not separator:
            raise FrontmatterError(f"expected 'key: value', got {raw!r}")
        key = key.strip()
        if not key:
            raise FrontmatterError(f"empty key in {raw!r}")

        value = remainder.strip()
        index += 1
        if value in ("|", "|-", "|+", ">", ">-", ">+"):
            block, index = _collect_indented(lines, index)
            if value.startswith("|"):
                result[key] = "\n".join(block)
            else:
                result[key] = " ".join(part.strip() for part in block if part.strip())
            continue

        if value:
            result[key] = _parse_scalar(value)
            continue

        block, index = _collect_indented(lines, index)
        items = [line for line in block if line.strip()]
        if not items:
            result[key] = ""
            continue
        if all(line.lstrip().startswith("- ") or line.strip() == "-" for line in items):
            result[key] = [
                _parse_scalar(line.lstrip()[1:].strip()) for line in items
            ]
            continue

        mapping: dict[str, Any] = {}
        for line in items:
            sub_key, sub_separator, sub_value = line.strip().partition(":")
            if not sub_separator:
                raise FrontmatterError(f"expected nested 'key: value', got {line!r}")
            mapping[sub_key.strip()] = _parse_scalar(sub_value.strip())
        result[key] = mapping
    return result


def _collect_indented(lines: list[str], start: int) -> tuple[list[str], int]:
    block: list[str] = []
    index = start
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            block.append("")
            index += 1
            continue
        if not line[0].isspace():
            break
        block.append(line)
        index += 1
    while block and not block[-1].strip():
        block.pop()
    indents = [len(line) - len(line.lstrip()) for line in block if line.strip()]
    cut = min(indents) if indents else 0
    return [(line[cut:] if line.strip() else "") for line in block], index


def _parse_scalar(raw: str) -> Any:
    raw = raw.strip()
    if not raw:
        return ""
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw[1:-1]
    if len(raw) >= 2 and raw[0] == "'" and raw[-1] == "'":
        return raw[1:-1].replace("''", "'")

    lowered = raw.lower()
    if lowered in ("true", "yes", "on"):
        return True
    if lowered in ("false", "no", "off"):
        return False
    if lowered in ("null", "none", "~"):
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw
