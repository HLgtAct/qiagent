"""session_recall：结构化过滤 → 归一化子串匹配 → top-k，零索引零 embedding。"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

MAX_HIT_CHARS = 2000


@dataclass(frozen=True)
class RecallHit:
    entry_id: str
    entry_type: str
    text: str
    score: int
    neighbor_ids: tuple[str, ...]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).replace("\\", "/")).strip().lower()


def _entry_text(entry: Any) -> str:
    data = getattr(entry, "data", entry)
    if isinstance(data, dict):
        content = data.get("content")
        if isinstance(content, str):
            return content
        return json.dumps(data, ensure_ascii=False, sort_keys=True)
    return str(data)


def recall(
    entries: list[Any],
    query: str,
    entry_type: str | None = None,
    path: str | None = None,
    top_k: int = 5,
) -> list[RecallHit]:
    tokens = [token for token in _normalize(query).split() if token]
    if not tokens or top_k <= 0:
        return []
    wanted_path = _normalize(path) if path else None
    hits: list[RecallHit] = []
    for index, entry in enumerate(entries):
        if entry_type is not None and entry.type != entry_type:
            continue
        text = _entry_text(entry)
        haystack = _normalize(text)
        if wanted_path is not None and wanted_path not in haystack:
            continue
        score = sum(haystack.count(token) for token in tokens)
        if score <= 0:
            continue
        neighbors = tuple(
            other.id for other in entries[max(0, index - 1) : index] + entries[index + 1 : index + 2]
        )
        hits.append(RecallHit(entry.id, entry.type, text[:MAX_HIT_CHARS], score, neighbors))
    hits.sort(key=lambda hit: -hit.score)
    return hits[:top_k]
