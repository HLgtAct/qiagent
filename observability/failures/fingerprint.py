"""故障指纹与入参引用：去重、聚合与死循环判定共用同一套口径。

消息里的数字、十六进制 id、地址都会造成同错不同指纹，先归一化再哈希。
入参只保留摘要哈希，不落原始内容。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from typing import Any

from .models import StackFrame

_SPACE_RE = re.compile(r"\s+")
_ADDR_RE = re.compile(r"0x[0-9a-fA-F]+")
_HEX_ID_RE = re.compile(r"\b[0-9a-fA-F]{8,}\b")
_NUMBER_RE = re.compile(r"\d+")


def normalize_message(message: str, *, max_chars: int = 200) -> str:
    text = _SPACE_RE.sub(" ", message).strip()
    text = _ADDR_RE.sub("0x*", text)
    text = _HEX_ID_RE.sub("<id>", text)
    text = _NUMBER_RE.sub("#", text)
    return text[:max_chars]


def compute_fingerprint(
    *,
    error_code: str,
    message: str = "",
    tool_name: str | None = None,
    stack_frames: Sequence[StackFrame] = (),
) -> str:
    top = stack_frames[-1] if stack_frames else None
    location = (
        f"{top.file}:{top.line}:{top.function}" if top is not None else ""
    )
    key = "|".join(
        (error_code, tool_name or "", location, normalize_message(message))
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def arguments_reference(arguments: Any) -> str:
    try:
        raw = json.dumps(
            arguments,
            sort_keys=True,
            ensure_ascii=False,
            default=str,
            separators=(",", ":"),
        )
    except (TypeError, ValueError):
        raw = repr(arguments)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"sha256:{digest}"
