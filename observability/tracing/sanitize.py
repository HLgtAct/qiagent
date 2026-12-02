"""落盘前的敏感信息脱敏：API Key / Bearer Token / 手机号 / 身份证号。

只处理字符串值，递归覆盖 attributes、events 与 error_message。
脱敏在截断之前执行，保证外置存储里的完整内容也是掩码后的。
"""

from __future__ import annotations

import re
from typing import Any

from .models import SpanRecord

_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"sk-[A-Za-z0-9_\-]{8,}"), "sk-***"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-+/=]{8,}"), r"\1***"),
    (
        re.compile(r"(?i)(api[_-]?key[\"']?\s*[:=]\s*[\"']?)[A-Za-z0-9_\-]{8,}"),
        r"\1***",
    ),
    (re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "***id_card***"),
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "***phone***"),
]


def mask_text(text: str) -> str:
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def mask_value(value: Any) -> Any:
    if isinstance(value, str):
        return mask_text(value)
    if isinstance(value, dict):
        return {key: mask_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [mask_value(item) for item in value]
    return value


def sanitize_span(span: SpanRecord) -> SpanRecord:
    span.attributes = mask_value(span.attributes)
    for event in span.events:
        event.attributes = mask_value(event.attributes)
    if span.error_message is not None:
        span.error_message = mask_text(span.error_message)
    return span