"""Handle parsing, batch hydration, and fabricated-reference detection."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from muti_agent.blackboard.codec import dumps_text
from muti_agent.blackboard.errors import InvalidRefError
from muti_agent.blackboard.models import Ref, ResolvedEntry
from muti_agent.blackboard.ports import Blackboard

REF_SCAN_PATTERN = re.compile(
    r"bb://[a-z0-9_]+/[A-Za-z0-9_.-]+(?:@v[1-9][0-9]*)?"
)

MAX_TOTAL_TOKENS = 24_000
MAX_TOKENS_PER_REF = 8_000
OUTLINE_LINES = 12
OUTLINE_LINE_CHARS = 80


@dataclass(frozen=True)
class HydrationPolicy:
    """Context budget for automatic injection.

    A ref larger than ``max_tokens_per_ref`` (or one that would push the payload
    past ``max_total_tokens``) is not injected. The child receives an outline and
    the handle, and can call ``search_blackboard`` for detail instead.
    """

    max_tokens_per_ref: int = MAX_TOKENS_PER_REF
    max_total_tokens: int = MAX_TOTAL_TOKENS
    outline_lines: int = OUTLINE_LINES
    outline_line_chars: int = OUTLINE_LINE_CHARS


@dataclass(frozen=True)
class SkippedRef:
    ref: Ref
    reason: str
    tokens: int
    outline: str


@dataclass(frozen=True)
class HydrationResult:
    payload: Any
    injected: tuple[ResolvedEntry, ...] = ()
    skipped: tuple[SkippedRef, ...] = ()
    inline_refs: tuple[Ref, ...] = ()
    total_tokens: int = 0


@dataclass(frozen=True)
class ReferenceAudit:
    refs: tuple[Ref, ...]
    dangling: tuple[Ref, ...]

    @property
    def ok(self) -> bool:
        return not self.dangling

    def to_dict(self) -> dict[str, Any]:
        return {
            "refs": [ref.handle for ref in self.refs],
            "dangling": [ref.handle for ref in self.dangling],
            "ok": self.ok,
        }


def extract_refs(text: str) -> list[Ref]:
    refs: list[Ref] = []
    seen: set[str] = set()
    for match in REF_SCAN_PATTERN.finditer(text):
        try:
            ref = Ref.parse(match.group(0))
        except InvalidRefError:
            continue
        if ref.handle not in seen:
            seen.add(ref.handle)
            refs.append(ref)
    return refs


def estimate_tokens(value: Any) -> int:
    """Cheap estimator: CJK ~1 token/char, ASCII ~4 chars/token.

    Good enough for a budget gate; replace with a real tokenizer if the provider
    exposes one.
    """

    text = value if isinstance(value, str) else dumps_text(value)
    if not text:
        return 1
    cjk = sum(1 for char in text if "\u4e00" <= char <= "\u9fff")
    return max(1, cjk + (len(text) - cjk) // 4)


def build_outline(
    value: Any,
    *,
    max_lines: int = OUTLINE_LINES,
    line_chars: int = OUTLINE_LINE_CHARS,
) -> str:
    # Pretty-print structured values; a compact JSON blob is one long line and
    # would produce a useless "outline".
    text = (
        value
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, indent=2)
    )
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    head = "\n".join(line[:line_chars] for line in lines[:max_lines])
    omitted = max(0, len(lines) - max_lines)
    if omitted:
        head += f"\n…（另省略 {omitted} 行，可用 search_blackboard 检索）"
    return head


def _collect(
    node: Any, exact: list[Ref], inline: list[Ref]
) -> None:
    if isinstance(node, str):
        stripped = node.strip()
        if stripped == node and node:
            try:
                exact.append(Ref.parse(node))
                return
            except InvalidRefError:
                pass
        inline.extend(extract_refs(node))
    elif isinstance(node, Mapping):
        for value in node.values():
            _collect(value, exact, inline)
    elif isinstance(node, (list, tuple)):
        for item in node:
            _collect(item, exact, inline)


def _dedupe(refs: list[Ref]) -> list[Ref]:
    unique: list[Ref] = []
    seen: set[str] = set()
    for ref in refs:
        if ref.handle not in seen:
            seen.add(ref.handle)
            unique.append(ref)
    return unique


def _replace(node: Any, replacements: Mapping[str, Any]) -> Any:
    if isinstance(node, str):
        return replacements.get(node, node)
    if isinstance(node, Mapping):
        return {
            key: _replace(value, replacements) for key, value in node.items()
        }
    if isinstance(node, list):
        return [_replace(item, replacements) for item in node]
    if isinstance(node, tuple):
        return tuple(_replace(item, replacements) for item in node)
    return node


def _skip_note(ref: Ref, outline: str) -> str:
    return (
        f"[{ref.handle} 未注入：内容超出本次上下文预算；"
        "可调用 search_blackboard 按关键词检索]\n"
        f"{outline}"
    )


async def resolve_refs_in_payload(
    payload: Any,
    blackboard: Blackboard,
    *,
    policy: HydrationPolicy | None = None,
) -> HydrationResult:
    """Replace exact ``bb://`` handles with payloads via two batched pipelines.

    Inline mentions inside prose are reported, never substituted: rewriting text
    silently would let a draft claim it read something it only referenced.
    """

    policy = policy or HydrationPolicy()
    exact: list[Ref] = []
    inline: list[Ref] = []
    _collect(payload, exact, inline)
    exact = _dedupe(exact)

    inline_refs = _dedupe(
        [ref for ref in inline if ref.handle not in {item.handle for item in exact}]
    )
    if not exact:
        return HydrationResult(payload=payload, inline_refs=tuple(inline_refs))

    entries = await blackboard.read_many(exact)
    by_handle = {entry.requested.handle: entry for entry in entries}

    replacements: dict[str, Any] = {}
    injected: list[ResolvedEntry] = []
    skipped: list[SkippedRef] = []
    used_tokens = 0
    for ref in exact:
        entry = by_handle.get(ref.handle)
        if entry is None:  # read_many already raised; defensive
            continue
        tokens = estimate_tokens(entry.value)
        if tokens > policy.max_tokens_per_ref:
            outline = build_outline(
                entry.value,
                max_lines=policy.outline_lines,
                line_chars=policy.outline_line_chars,
            )
            skipped.append(
                SkippedRef(
                    ref=entry.pinned_ref,
                    reason="per_ref_budget",
                    tokens=tokens,
                    outline=outline,
                )
            )
            replacements[ref.handle] = _skip_note(entry.pinned_ref, outline)
            continue
        if used_tokens + tokens > policy.max_total_tokens:
            outline = build_outline(
                entry.value,
                max_lines=policy.outline_lines,
                line_chars=policy.outline_line_chars,
            )
            skipped.append(
                SkippedRef(
                    ref=entry.pinned_ref,
                    reason="total_budget",
                    tokens=tokens,
                    outline=outline,
                )
            )
            replacements[ref.handle] = _skip_note(entry.pinned_ref, outline)
            continue
        replacements[ref.handle] = entry.value
        injected.append(entry)
        used_tokens += tokens

    return HydrationResult(
        payload=_replace(payload, replacements),
        injected=tuple(injected),
        skipped=tuple(skipped),
        inline_refs=tuple(inline_refs),
        total_tokens=used_tokens,
    )


async def audit_refs(text: str, blackboard: Blackboard) -> ReferenceAudit:
    """Check every handle in a draft against the store (fabrication guard)."""

    refs = extract_refs(text)
    checks = await asyncio.gather(*(blackboard.exists(ref) for ref in refs))
    dangling = tuple(ref for ref, ok in zip(refs, checks) if not ok)
    return ReferenceAudit(refs=tuple(refs), dangling=dangling)
