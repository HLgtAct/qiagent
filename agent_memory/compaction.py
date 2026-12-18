"""压缩编排：水位判定 → 切点 → 叙事摘要（账本只读）→ 账本序列化 → 落 compaction entry。"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .ledger import FactRecord, LedgerView, apply_record, fact_id, fact_to_dict, serialize_active
from .provider import Provider, Response, estimate_tokens
from .session import ContextItem, SessionStore
from .validate import validate_claim

NARRATIVE_PROMPT = (
    "你是会话压缩器，只输出叙事摘要。\n"
    "固定小节：## Goal / ## Progress / ## Next Steps / ## Key Decisions。\n"
    "如果给了 <previous_summary>，在它的基础上合并更新：仍然有效的目标与决策必须保留，已完成的移入 Progress。\n"
    "不要复述文件清单、测试状态、命令退出码——这些由事实账本提供。\n"
    "不得与下方 <ledger> 中的事实矛盾；不确定的一律写 (unknown)。\n"
    "不要续写对话，不要输出工具调用。\n"
)

CLAIMS_PROMPT = (
    "从摘要中抽取可槽位化的软事实断言，只输出 JSON 数组，不要输出其他内容。\n"
    '每项形如 {"key": "...", "value": "...", "source_entry_ids": ["..."], "spans": ["原文片段"]}\n'
    "key 用 decision:<主题> 或 task:<主题>；不要抽取文件清单、测试状态、命令退出码。\n"
    "spans 必须是来源 entry 原文中的片段（路径、数字、报错词、命令名），无原文依据就不要输出该条。\n"
)


class CompactionError(RuntimeError):
    pass


@dataclass(frozen=True)
class CompactionSettings:
    context_window: int = 200_000
    reserve_tokens: int = 16_384
    keep_recent_tokens: int = 20_000
    micro_ratio: float = 0.70
    full_ratio: float = 0.90
    tool_result_truncate_chars: int = 2000
    summary_max_tokens: int = 13_000
    micro_keep_groups: int = 4
    micro_min_chars: int = 800
    enable_llm_claims: bool = True


@dataclass(frozen=True)
class CompactionResult:
    kind: str
    summary: str
    first_kept_entry_id: str | None
    tokens_before: int
    tokens_after: int
    claims_accepted: int = 0
    claims_rejected: int = 0
    micro_replaced: int = 0


@dataclass(frozen=True)
class CutPlan:
    main_end: int
    split_start: int | None
    kept_start: int


def message_text(message: dict) -> str:
    parts: list[str] = []
    content = message.get("content")
    if isinstance(content, str):
        parts.append(content)
    elif content is not None:
        parts.append(json.dumps(content, ensure_ascii=False))
    for call in message.get("tool_calls") or []:
        parts.append(json.dumps(call, ensure_ascii=False))
    return "\n".join(parts)


def context_tokens(messages: list[dict]) -> int:
    return sum(estimate_tokens(message_text(message)) for message in messages)


def _is_tool_result(message: dict) -> bool:
    return message.get("role") == "tool" or bool(message.get("tool_call_id"))


def _last_group_start(items: list[ContextItem]) -> int:
    for index in range(len(items) - 1, -1, -1):
        message = items[index].message
        if message.get("role") == "assistant" and message.get("tool_calls"):
            return index
    for index in range(len(items) - 1, -1, -1):
        if items[index].message.get("role") == "user":
            return index
    return 0


def find_cut_point(items: list[ContextItem], keep_recent_tokens: int) -> int:
    total = 0
    cut = len(items)
    for index in range(len(items) - 1, -1, -1):
        total += estimate_tokens(message_text(items[index].message))
        if total >= keep_recent_tokens:
            cut = index
            break
    while cut < len(items) and _is_tool_result(items[cut].message):
        cut += 1
    if cut >= len(items):
        cut = _last_group_start(items)
    return cut


def plan_cut(items: list[ContextItem], keep_recent_tokens: int) -> CutPlan:
    cut = find_cut_point(items, keep_recent_tokens)
    if cut == 0 or cut >= len(items):
        return CutPlan(main_end=cut, split_start=None, kept_start=cut)
    if items[cut].message.get("role") != "assistant":
        return CutPlan(main_end=cut, split_start=None, kept_start=cut)
    turn_start = None
    for index in range(cut - 1, -1, -1):
        if items[index].message.get("role") == "user":
            turn_start = index
            break
    if turn_start is None or turn_start == 0:
        return CutPlan(main_end=cut, split_start=None, kept_start=cut)
    return CutPlan(main_end=turn_start, split_start=turn_start, kept_start=cut)


def serialize_items(items: list[ContextItem], truncate_chars: int = 2000) -> str:
    lines: list[str] = []
    for item in items:
        message = item.message
        role = message.get("role", "")
        if role == "user":
            label = "[User]"
        elif role == "assistant":
            label = "[Assistant]"
        elif _is_tool_result(message):
            label = "[ToolResult]"
        else:
            label = f"[{role}]"
        text = message_text(message)
        if _is_tool_result(message) and len(text) > truncate_chars:
            text = text[:truncate_chars] + " …[truncated]"
        lines.append(f"{label} {text}")
    return "\n".join(lines)


def needs_full_compaction(tokens: int, settings: CompactionSettings) -> bool:
    return (
        tokens >= settings.full_ratio * settings.context_window
        or tokens > settings.context_window - settings.reserve_tokens
    )


def microcompact_items(
    items: list[ContextItem], settings: CompactionSettings
) -> tuple[list[ContextItem], int]:
    group_starts = [
        index
        for index, item in enumerate(items)
        if item.kind == "message"
        and item.message.get("role") == "assistant"
        and item.message.get("tool_calls")
    ]
    if len(group_starts) > settings.micro_keep_groups:
        keep_from = group_starts[-settings.micro_keep_groups]
    else:
        keep_from = len(items)
    out: list[ContextItem] = []
    replaced = 0
    for index, item in enumerate(items):
        message = item.message
        if index < keep_from and item.kind == "message" and _is_tool_result(message):
            text = message_text(message)
            if len(text) >= settings.micro_min_chars:
                placeholder = (
                    f"[toolResult 已清理: {len(text)} chars, entry={item.entry_id} "
                    "— 需要原文用 session_recall 查询]"
                )
                replaced_message = dict(message)
                replaced_message["content"] = placeholder
                out.append(ContextItem(item.entry_id, replaced_message, item.kind))
                replaced += 1
                continue
        out.append(item)
    return out, replaced


def _complete_with_retry(provider: Provider, messages: list[dict], max_tokens: int) -> Response:
    last_error = "未知错误"
    for _ in range(2):
        try:
            response = provider.complete(messages, max_tokens=max_tokens)
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            continue
        if response.error:
            last_error = response.error
            continue
        return response
    raise CompactionError(f"provider 调用失败: {last_error}")


def _narrative_messages(
    serialized: str, view: LedgerView, previous: str = ""
) -> list[dict]:
    body = "以下是待压缩的会话片段：\n" + serialized
    if previous:
        body = f"<previous_summary>\n{previous}\n</previous_summary>\n\n" + body
    return [
        {"role": "system", "content": NARRATIVE_PROMPT + "\n" + serialize_active(view)},
        {"role": "user", "content": body},
    ]


def _previous_narrative(store: SessionStore) -> str:
    # 只取叙事部分；账本每次按当前 view 重新序列化，旧 <ledger> 带进去会和新账本冲突。
    last = None
    for entry in store.branch():
        if entry.type == "compaction":
            last = entry
    if last is None:
        return ""
    narrative = last.data.get("narrative")
    if narrative is None:
        narrative = str(last.data.get("summary", "")).split("<ledger>", 1)[0]
    return str(narrative).strip()


def _parse_claims(text: str) -> list[dict]:
    match = re.search(r"\[.*\]", text, re.S)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    return [claim for claim in data if isinstance(claim, dict)]


def _harvest_claims(
    store: SessionStore, view: LedgerView, provider: Provider, narrative: str
) -> tuple[int, int]:
    try:
        response = _complete_with_retry(
            provider,
            [
                {"role": "system", "content": CLAIMS_PROMPT},
                {"role": "user", "content": narrative},
            ],
            1024,
        )
    except CompactionError:
        return 0, 0
    index = store.branch_index()
    now = store.now()
    accepted = 0
    rejected = 0
    for claim in _parse_claims(response.text):
        verdict = validate_claim(claim, index, view.active)
        if verdict.kind != "accept":
            rejected += 1
            continue
        key = str(claim.get("key") or "")
        value = str(claim.get("value") or "")
        ids = tuple(str(entry_id) for entry_id in claim["source_entry_ids"])
        record = FactRecord(
            id=fact_id(ids[0], key, value),
            key=key,
            value=value,
            source_kind="llm",
            source_entry_ids=ids,
            ts=now,
        )
        applied = apply_record(view, record)
        if applied.kind in ("accept", "contested"):
            store.append("fact", fact_to_dict(record))
        if applied.kind == "accept":
            accepted += 1
        else:
            rejected += 1
    return accepted, rejected


def compact(
    store: SessionStore,
    view: LedgerView,
    provider: Provider,
    settings: CompactionSettings,
    *,
    extra_tokens: int = 0,
    force: bool = False,
) -> CompactionResult | None:
    items = store.context_items()
    tokens = context_tokens([item.message for item in items]) + max(
        0, extra_tokens
    )
    if not force and not needs_full_compaction(tokens, settings):
        return None
    raw = [item for item in items if item.kind == "message"]
    plan = plan_cut(raw, settings.keep_recent_tokens)
    if plan.kept_start >= len(raw) or (plan.main_end == 0 and plan.split_start is None):
        return None
    kept = raw[plan.kept_start :]
    narrative_parts: list[str] = []
    if plan.split_start is not None:
        split_items = raw[plan.split_start : plan.kept_start]
        split_response = _complete_with_retry(
            provider,
            _narrative_messages(
                serialize_items(split_items, settings.tool_result_truncate_chars), view
            ),
            settings.summary_max_tokens,
        )
        narrative_parts.append("## 当前回合早期部分\n" + split_response.text.strip())
    main_response = _complete_with_retry(
        provider,
        _narrative_messages(
            serialize_items(raw[: plan.main_end], settings.tool_result_truncate_chars),
            view,
            _previous_narrative(store),
        ),
        settings.summary_max_tokens,
    )
    narrative_parts.append(main_response.text.strip())
    narrative = "\n\n".join(part for part in narrative_parts if part)
    accepted, rejected = (0, 0)
    if settings.enable_llm_claims:
        accepted, rejected = _harvest_claims(store, view, provider, narrative)
    summary = narrative + "\n\n" + serialize_active(view)
    tokens_after = (
        estimate_tokens(summary)
        + context_tokens([item.message for item in kept])
        + max(0, extra_tokens)
    )
    store.append(
        "compaction",
        {
            "summary": summary,
            "narrative": narrative,
            "first_kept_entry_id": kept[0].entry_id,
            "tokens_before": tokens,
            "tokens_after": tokens_after,
        },
    )
    return CompactionResult(
        kind="full",
        summary=summary,
        first_kept_entry_id=kept[0].entry_id,
        tokens_before=tokens,
        tokens_after=tokens_after,
        claims_accepted=accepted,
        claims_rejected=rejected,
    )
