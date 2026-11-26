"""The one explicit blackboard tool: keyword search inside an oversized payload.

The framework hydrates normal refs automatically. Only refs that exceed the
context budget are replaced by an outline plus a handle; this tool is what the
child calls to drill into those.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from muti_agent.blackboard.codec import dumps_text
from muti_agent.blackboard.errors import InvalidRefError, MissingRefError
from muti_agent.blackboard.models import Ref
from muti_agent.blackboard.ports import Blackboard

SEARCH_BLACKBOARD_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ref": {
            "type": "string",
            "description": "黑板句柄，例如 bb://evidence/ev_01 或 bb://drafts/sec_1@v2。",
        },
        "keyword": {
            "type": "string",
            "description": "要检索的关键词或短语；空字符串表示按顺序返回开头若干段。",
        },
        "top_k": {
            "type": "integer",
            "description": "最多返回多少个片段。",
            "minimum": 1,
            "maximum": 20,
            "default": 5,
        },
    },
    "required": ["ref", "keyword"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class ToolSpecView:
    """Duck-compatible with ``muti_agent.models.ToolSpec``."""

    name: str
    description: str
    parameters: Mapping[str, Any]

    def to_function_declaration(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": dict(self.parameters),
            },
        }


@dataclass(frozen=True)
class ToolResultView:
    """Duck-compatible with ``muti_agent.tools.ToolResult``."""

    content: str
    is_error: bool = False


@dataclass(frozen=True)
class SearchHit:
    line: int
    score: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {"line": self.line, "score": self.score, "text": self.text}


class SearchBlackboardTool:
    """``search_blackboard(ref, keyword, top_k)`` over one stored payload."""

    mutation = False
    authority_action: str | None = None
    spec = ToolSpecView(
        name="search_blackboard",
        description=(
            "在黑板中的大文本产物里按关键词检索片段。只传框架给出的 bb:// 句柄，"
            "不要自己拼接或猜测句柄。"
        ),
        parameters=SEARCH_BLACKBOARD_PARAMETERS,
    )

    def __init__(self, blackboard: Blackboard, *, window_chars: int = 600) -> None:
        self._blackboard = blackboard
        self._window_chars = window_chars

    async def search(
        self, ref: str, keyword: str, top_k: int = 5
    ) -> list[SearchHit]:
        parsed = Ref.parse(ref)
        value = await self._blackboard.read(parsed)
        text = value if isinstance(value, str) else dumps_text(value)
        needle = keyword.casefold().strip()
        hits: list[tuple[int, int, str]] = []
        for line, chunk in _chunk_with_lines(text):
            score = chunk.casefold().count(needle) if needle else 0
            if needle and score == 0:
                continue
            hits.append((score, line, chunk))
        hits.sort(key=lambda item: (-item[0], item[1]))
        return [
            SearchHit(line=line, score=score, text=_window(chunk, needle, self._window_chars))
            for score, line, chunk in hits[: max(top_k, 0)]
        ]

    async def run(
        self, arguments: Mapping[str, Any], context: Any = None
    ) -> ToolResultView:
        ref = str(arguments.get("ref", "")).strip()
        keyword = str(arguments.get("keyword", ""))
        try:
            top_k = int(arguments.get("top_k", 5) or 5)
        except (TypeError, ValueError):
            return ToolResultView("top_k 必须是整数", is_error=True)
        if not ref:
            return ToolResultView("缺少 ref 参数", is_error=True)
        try:
            hits = await self.search(ref, keyword, top_k)
        except (InvalidRefError, MissingRefError) as exc:
            return ToolResultView(f"黑板引用不可用：{exc}", is_error=True)
        if not hits:
            return ToolResultView(
                f"未在 {ref} 中找到关键词 {keyword!r}；可换关键词或减小 top_k。"
            )
        body = "\n\n".join(
            f"[L{hit.line}] (命中 {hit.score} 次)\n{hit.text}" for hit in hits
        )
        return ToolResultView(body)


def _chunk_with_lines(text: str, max_chars: int = 1_200) -> list[tuple[int, str]]:
    chunks: list[tuple[int, str]] = []
    buffer: list[str] = []
    buffer_chars = 0
    start_line = 1
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.rstrip()
        if not line.strip():
            if buffer:
                chunks.append((start_line, "\n".join(buffer)))
                buffer = []
                buffer_chars = 0
            continue
        if not buffer:
            start_line = line_number
        buffer.append(line)
        buffer_chars += len(line) + 1
        if buffer_chars >= max_chars:
            chunks.append((start_line, "\n".join(buffer)))
            buffer = []
            buffer_chars = 0
    if buffer:
        chunks.append((start_line, "\n".join(buffer)))
    if not chunks:
        chunks.append((1, text))
    return chunks


def _window(chunk: str, needle: str, max_chars: int) -> str:
    if len(chunk) <= max_chars:
        return chunk
    index = chunk.casefold().find(needle) if needle else -1
    if index < 0:
        return chunk[:max_chars].rstrip() + "…"
    start = max(0, index - max_chars // 3)
    end = min(len(chunk), start + max_chars)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(chunk) else ""
    return f"{prefix}{chunk[start:end].strip()}{suffix}"
