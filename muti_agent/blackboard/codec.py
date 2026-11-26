"""JSON serialization and zlib compression for blackboard payloads."""

from __future__ import annotations

import json
import zlib
from typing import Any

from muti_agent.blackboard.errors import BlackboardError
from muti_agent.blackboard.models import MAX_SUMMARY_CHARS

COMPRESSION_LEVEL = 6
PREVIEW_CHARS = 240


def as_text(value: bytes | bytearray | str) -> str:
    if isinstance(value, str):
        return value
    return bytes(value).decode("utf-8")


def dumps_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def json_bytes(value: Any) -> bytes:
    return dumps_text(value).encode("utf-8")


def json_loads(raw: bytes | bytearray | str) -> Any:
    try:
        return json.loads(as_text(raw))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BlackboardError(f"corrupt JSON payload: {exc}") from exc


def encode_bytes(raw: bytes) -> bytes:
    return zlib.compress(raw, COMPRESSION_LEVEL)


def encode_payload(value: Any) -> bytes:
    """Compress before writing: LLM text compresses well and Redis is memory-bound."""

    return encode_bytes(json_bytes(value))


def decode_payload(blob: bytes | bytearray | str) -> Any:
    raw = blob.encode("utf-8") if isinstance(blob, str) else bytes(blob)
    try:
        text = zlib.decompress(raw).decode("utf-8")
    except zlib.error as exc:
        raise BlackboardError(f"payload is not a zlib blob: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise BlackboardError(f"payload is not UTF-8: {exc}") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise BlackboardError(f"payload is not JSON: {exc}") from exc


def preview(value: Any, max_chars: int = PREVIEW_CHARS) -> str:
    text = value if isinstance(value, str) else dumps_text(value)
    text = text.strip().replace("\r\n", "\n")
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "…"


def normalize_summary(summary: str, value: Any) -> str:
    text = summary.strip() or preview(value, MAX_SUMMARY_CHARS)
    if len(text) > MAX_SUMMARY_CHARS:
        return text[:MAX_SUMMARY_CHARS].rstrip() + "…"
    return text
