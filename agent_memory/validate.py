"""幻觉校验器：LLM 断言必须原文可证、引用存在、且不与 tool 硬事实矛盾。"""
from __future__ import annotations

import json
import re
from typing import Any

from .ledger import Verdict

TOOL_ONLY_PREFIXES = ("test:", "cmd:", "file:", "deps:")
_ERROR_WORDS = (
    "error",
    "exception",
    "traceback",
    "failed",
    "failure",
    "assert",
    "panic",
    "报错",
    "失败",
    "异常",
)
_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "of",
        "to",
        "in",
        "on",
        "for",
        "and",
        "or",
        "的",
        "了",
        "是",
        "在",
        "和",
        "已经",
        "通过",
        "测试",
        "文件",
        "代码",
        "这个",
        "那个",
    }
)
_PATH_RE = re.compile(r"[\w.\-]*(?:[/\\][\w.\-]+)+")
_DIGIT_RE = re.compile(r"\d")
_TOKEN_RE = re.compile(r"^[a-z][a-z0-9_.\-]{2,}$")


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).replace("\\", "/")).strip()


def _entry_text(entry: Any) -> str:
    data = getattr(entry, "data", entry)
    if isinstance(data, dict):
        content = data.get("content")
        if isinstance(content, str):
            return content
        return json.dumps(data, ensure_ascii=False, sort_keys=True)
    return str(data)


def _is_informative(span: str) -> bool:
    candidate = span.strip()
    if not candidate:
        return False
    lowered = candidate.lower()
    if lowered in _STOPWORDS:
        return False
    if _PATH_RE.search(candidate) or _DIGIT_RE.search(candidate):
        return True
    if any(word in lowered for word in _ERROR_WORDS):
        return True
    return bool(_TOKEN_RE.match(lowered))


def _span_pattern(span: str) -> re.Pattern[str]:
    parts = [part for part in re.split(r"(\d+)", span) if part]
    return re.compile(
        "".join(rf"\b{re.escape(part)}\b" if part.isdigit() else re.escape(part) for part in parts)
    )


def _span_supported(span: str, text: str) -> bool:
    needle = _normalize(span)
    if not needle:
        return False
    if _PATH_RE.search(needle):
        needle = needle.lower()
        text = text.lower()
    return _span_pattern(needle).search(text) is not None


def validate_claim(claim: dict, entries: dict[str, Any], active: dict[str, Any]) -> Verdict:
    ids = claim.get("source_entry_ids") or []
    spans = claim.get("spans") or []
    if not ids:
        return Verdict("reject", "缺 source_entry_ids")
    if not spans:
        return Verdict("reject", "缺 spans")
    key = str(claim.get("key") or "")
    if key.startswith(TOOL_ONLY_PREFIXES):
        return Verdict("reject", "tool 类 key 只接受代码抽取，LLM 无权断言")
    texts: list[str] = []
    for entry_id in ids:
        entry = entries.get(entry_id)
        if entry is None:
            return Verdict("reject", f"引用 entry 不存在或不在当前分支: {entry_id}")
        texts.append(_entry_text(entry))
    haystack = _normalize("\n".join(texts))
    for span in spans:
        if not isinstance(span, str) or not _is_informative(span):
            return Verdict("reject", f"span 无信息量: {span!r}")
        if not _span_supported(span, haystack):
            return Verdict("reject", f"span 在原文无据: {span!r}")
    current = active.get(key)
    if (
        current is not None
        and current.source_kind == "tool"
        and _normalize(current.value) != _normalize(str(claim.get("value") or ""))
    ):
        return Verdict("reject", f"与 tool 硬事实矛盾: active={current.value}")
    return Verdict("accept", "引用可证")
