"""session_recall：结构化过滤 → 归一化子串匹配 → top-k，零索引零 embedding。"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

MAX_HIT_CHARS = 2000
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")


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


def query_tokens(query: str) -> list[str]:
    # 中文没有空格，整串当一个 token 几乎不可能命中；连续汉字切成二元组。
    tokens: list[str] = []
    for chunk in _normalize(query).split():
        tokens.extend(part for part in _CJK_RUN.split(chunk) if part)
        for run in _CJK_RUN.findall(chunk):
            if len(run) == 1:
                tokens.append(run)
            else:
                tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


def recall(
    entries: list[Any],
    query: str,
    entry_type: str | None = None,
    path: str | None = None,
    top_k: int = 5,
) -> list[RecallHit]:
    tokens = query_tokens(query)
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


def format_hits(hits: list[RecallHit]) -> str:
    if not hits:
        return "[无命中] 档案中没有匹配内容，不要编造。"
    blocks = []
    for hit in hits:
        neighbors = ", ".join(hit.neighbor_ids) or "无"
        blocks.append(
            f"entry={hit.entry_id} type={hit.entry_type} score={hit.score} 相邻={neighbors}\n{hit.text}"
        )
    return "\n\n".join(blocks)
