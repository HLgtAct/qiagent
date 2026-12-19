"""Read-only workspace tools shared by the built-in specialists and the demo."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any

from ..core.tools import FunctionTool, ToolResult

_SKIP_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    "node_modules",
}
_MAX_LIST = 200
_MAX_LINES = 200
_MAX_HITS = 50


def build_workspace_tools(root: str | Path) -> tuple[FunctionTool, ...]:
    base = Path(root).resolve()

    async def list_dir(arguments: dict[str, Any], context) -> str | ToolResult:
        try:
            return _list_dir(
                base,
                str(arguments.get("path", ".")),
                bool(arguments.get("include_hidden", False)),
            )
        except (OSError, ValueError) as exc:
            return ToolResult(f"list_dir 失败：{exc}", is_error=True)

    async def read_lines(arguments: dict[str, Any], context) -> str | ToolResult:
        try:
            return _read_lines(
                base,
                str(arguments.get("path", "")),
                int(arguments.get("start", 1) or 1),
                int(arguments.get("count", 50) or 50),
            )
        except (OSError, ValueError) as exc:
            return ToolResult(f"read_lines 失败：{exc}", is_error=True)

    async def search_text(arguments: dict[str, Any], context) -> str | ToolResult:
        try:
            return _search_text(
                base,
                str(arguments.get("keyword", "")),
                str(arguments.get("path", ".")),
                str(arguments.get("suffix", "")),
                int(arguments.get("max_hits", 20) or 20),
            )
        except (OSError, ValueError) as exc:
            return ToolResult(f"search_text 失败：{exc}", is_error=True)

    async def list_symbols(arguments: dict[str, Any], context) -> str | ToolResult:
        try:
            return _list_symbols(base, str(arguments.get("path", "")))
        except (OSError, SyntaxError, ValueError) as exc:
            return ToolResult(f"list_symbols 失败：{exc}", is_error=True)

    async def query_spans(arguments: dict[str, Any], context) -> str | ToolResult:
        try:
            return _query_spans(
                base,
                str(arguments.get("path", "")),
                str(arguments.get("span_type", "")),
                int(arguments.get("limit", 20) or 20),
            )
        except (OSError, ValueError) as exc:
            return ToolResult(f"query_spans 失败：{exc}", is_error=True)

    return (
        FunctionTool(
            name="list_dir",
            description="列出工作区内目录内容，目录在前，文件带字节数。只读。",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "."},
                    "include_hidden": {"type": "boolean", "default": False},
                },
                "additionalProperties": False,
            },
            handler=list_dir,
        ),
        FunctionTool(
            name="read_lines",
            description="按行读取工作区文件，行号从 1 开始，count 上限 200。只读。",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start": {"type": "integer", "minimum": 1, "default": 1},
                    "count": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": _MAX_LINES,
                        "default": 50,
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=read_lines,
        ),
        FunctionTool(
            name="search_text",
            description="在工作区内做字面子串检索，返回路径、行号与片段。只读。",
            parameters={
                "type": "object",
                "properties": {
                    "keyword": {"type": "string"},
                    "path": {"type": "string", "default": "."},
                    "suffix": {"type": "string", "default": ""},
                    "max_hits": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": _MAX_HITS,
                        "default": 20,
                    },
                },
                "required": ["keyword"],
                "additionalProperties": False,
            },
            handler=search_text,
        ),
        FunctionTool(
            name="list_symbols",
            description="列出 .py 文件的顶层类、函数与类内方法。只读。",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=list_symbols,
        ),
        FunctionTool(
            name="query_spans",
            description="读取 JSONL 轨迹文件，投影 span 的关键字段。只读。",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "span_type": {"type": "string", "default": ""},
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": _MAX_LIST,
                        "default": 20,
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=query_spans,
        ),
    )


def _resolve(base: Path, raw: str) -> Path:
    target = (base / raw).resolve()
    if target != base and not target.is_relative_to(base):
        raise ValueError(f"path escapes workspace: {raw!r}")
    return target


def _display(base: Path, target: Path) -> str:
    relative = target.relative_to(base)
    return relative.as_posix() or "."


def _list_dir(base: Path, raw: str, include_hidden: bool) -> str:
    target = _resolve(base, raw)
    if not target.is_dir():
        raise ValueError(f"not a directory: {raw!r}")
    rows: list[str] = []
    entries = sorted(
        target.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower())
    )
    for entry in entries:
        if not include_hidden and entry.name.startswith("."):
            continue
        if entry.is_dir():
            rows.append(f"[dir] {entry.name}/")
        else:
            try:
                size = entry.stat().st_size
            except OSError:
                size = -1
            rows.append(f"{size:>8} {entry.name}")
        if len(rows) >= _MAX_LIST:
            rows.append("… (truncated)")
            break
    return "\n".join(rows) or "(empty)"


def _read_lines(base: Path, raw: str, start: int, count: int) -> str:
    target = _resolve(base, raw)
    if not target.is_file():
        raise ValueError(f"not a file: {raw!r}")
    start = max(1, start)
    count = max(1, min(count, _MAX_LINES))
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    selected = lines[start - 1 : start - 1 + count]
    if not selected:
        return f"(no lines from {start})"
    return "\n".join(
        f"{number:>5} {line}"
        for number, line in enumerate(selected, start=start)
    )


def _search_text(
    base: Path,
    keyword: str,
    raw: str,
    suffix: str,
    max_hits: int,
) -> str:
    keyword = keyword.strip()
    if not keyword:
        raise ValueError("keyword is required")
    max_hits = max(1, min(max_hits, _MAX_HITS))
    target = _resolve(base, raw)
    files = (target,) if target.is_file() else _walk_files(target)
    wanted = suffix if not suffix or suffix.startswith(".") else f".{suffix}"
    hits: list[str] = []
    for file in files:
        if wanted and file.suffix != wanted:
            continue
        try:
            resolved = _resolve(base, str(file))
            text = resolved.read_text(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            continue
        if len(text) > 2_000_000:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if keyword in line:
                hits.append(f"{_display(base, file)}:{number}: {line.strip()[:200]}")
                if len(hits) >= max_hits:
                    break
        if len(hits) >= max_hits:
            break
    return "\n".join(hits) or f"no hits for {keyword!r}"


def _walk_files(root: Path):
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [
            name for name in dirs
            if name not in _SKIP_DIRS
            and not (Path(directory) / name).is_symlink()
        ]
        for name in files:
            path = Path(directory) / name
            if path.is_file():
                yield path


def _list_symbols(base: Path, raw: str) -> str:
    target = _resolve(base, raw)
    if target.suffix != ".py":
        raise ValueError("list_symbols only accepts .py files")
    tree = ast.parse(target.read_text(encoding="utf-8", errors="replace"))
    rows: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            rows.append(f"class {node.name} (L{node.lineno})")
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    rows.append(f"  def {child.name} (L{child.lineno})")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            rows.append(f"def {node.name} (L{node.lineno})")
    return "\n".join(rows) or "no top-level symbols"


def _query_spans(base: Path, raw: str, span_type: str, limit: int) -> str:
    target = _resolve(base, raw)
    if not target.is_file():
        raise ValueError(f"not a file: {raw!r}")
    limit = max(1, min(limit, _MAX_LIST))
    rows: list[str] = []
    for line in target.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        if span_type and record.get("span_type") != span_type:
            continue
        rows.append(
            f"{record.get('span_id')} {record.get('span_type')} "
            f"{record.get('name')} status={record.get('status')} "
            f"duration_ms={record.get('duration_ms')}"
        )
        if len(rows) >= limit:
            break
    return "\n".join(rows) or "no spans"
