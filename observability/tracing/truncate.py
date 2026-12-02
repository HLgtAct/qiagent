"""大字段截断与外置引用，防止单条 Span 撑爆存储。

超过 max_chars 的字符串只保留前 preview_chars 字符作为预览，
完整内容写入 ExternalStore，Span 里留下 ref:// 地址供回查。
"""

from __future__ import annotations

import uuid
from typing import Any, Protocol

from .models import SpanRecord


class ExternalStore(Protocol):
    def put(self, content: str) -> str:
        """存入完整内容，返回可回查的引用地址。"""
        ...


class InMemoryExternalStore:
    """演示用外置存储；生产可换成 Redis 黑板或对象存储的适配器。"""

    def __init__(self, session_id: str = "default") -> None:
        self.session_id = session_id
        self.objects: dict[str, str] = {}

    def put(self, content: str) -> str:
        key = uuid.uuid4().hex[:12]
        self.objects[key] = content
        return f"ref://bb/{self.session_id}/{key}"


def _shrink(
    value: Any,
    store: ExternalStore | None,
    max_chars: int,
    preview_chars: int,
) -> Any:
    if isinstance(value, str):
        if len(value) <= max_chars:
            return value
        ref = store.put(value) if store is not None else None
        preview = value[:preview_chars]
        suffix = f"...[truncated, total {len(value)} chars]"
        if ref is not None:
            suffix += f" -> {ref}"
        return preview + suffix
    if isinstance(value, dict):
        return {
            key: _shrink(item, store, max_chars, preview_chars)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_shrink(item, store, max_chars, preview_chars) for item in value]
    return value


def truncate_span(
    span: SpanRecord,
    *,
    store: ExternalStore | None = None,
    max_chars: int = 1000,
    preview_chars: int = 300,
) -> SpanRecord:
    span.attributes = _shrink(span.attributes, store, max_chars, preview_chars)
    for event in span.events:
        event.attributes = _shrink(event.attributes, store, max_chars, preview_chars)
    if span.error_message is not None:
        span.error_message = _shrink(span.error_message, store, max_chars, preview_chars)
    return span