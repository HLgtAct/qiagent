"""事实账本：append-only 记录数组 + 派生索引 + 来源等级与时间裁决。"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone

SOURCE_RANK = {"tool": 3, "user": 2, "llm": 1}
MULTI_VALUE_KEYS = frozenset(
    {"file:read", "file:modified", "deps:modified", "cmd:failed"}
)


@dataclass(frozen=True)
class FactRecord:
    id: str
    key: str
    value: str
    source_kind: str
    source_entry_ids: tuple[str, ...]
    ts: float
    supersedes: str | None = None
    restore: str | None = None


@dataclass(frozen=True)
class Verdict:
    kind: str
    reason: str = ""


@dataclass
class LedgerView:
    by_id: dict[str, FactRecord] = field(default_factory=dict)
    active: dict[str, FactRecord] = field(default_factory=dict)
    active_multi: dict[str, list[FactRecord]] = field(default_factory=dict)
    contested: dict[str, list[FactRecord]] = field(default_factory=dict)


def key_type(key: str) -> str:
    return "stable-constraint" if key.startswith("constraint:") else "mutable-state"


def is_multi_value(key: str) -> bool:
    return key in MULTI_VALUE_KEYS


def fact_id(entry_id: str, key: str, value: str) -> str:
    digest = hashlib.sha1(f"{key}\x00{value}".encode("utf-8")).hexdigest()[:8]
    return f"{entry_id}:{key}:{digest}"


def adjudicate(incoming: FactRecord, current: FactRecord | None, key_type: str) -> Verdict:
    if incoming.source_kind not in SOURCE_RANK:
        return Verdict("reject", f"未知来源 {incoming.source_kind}")
    if not incoming.source_entry_ids:
        return Verdict("reject", "缺来源 entry id")
    if is_multi_value(incoming.key):
        if incoming.source_kind != "tool":
            return Verdict("reject", "多值 key 只接受代码抽取")
        if current is not None:
            return Verdict("reject", "(key,value) 已在 active，幂等去重")
        return Verdict("accept", "多值 key 追加")
    if key_type == "stable-constraint":
        if incoming.source_kind == "llm":
            return Verdict("reject", "稳定约束只接受用户来源")
        if current is None:
            if incoming.source_kind == "user":
                return Verdict("accept", "该 key 无现任")
            return Verdict("reject", "稳定约束只接受用户来源")
        if incoming.source_kind == "tool":
            if incoming.value != current.value:
                return Verdict("contested", "tool 观测与用户约束矛盾，是违规不是约束失效")
            return Verdict("reject", "稳定约束不收 tool 来源")
        if incoming.supersedes == current.id:
            return Verdict("accept", "用户明确改写约束")
        if incoming.value == current.value:
            return Verdict("accept", "同值重申")
        return Verdict("contested", "稳定约束冲突需用户明确确认")
    if current is None:
        return Verdict("accept", "该 key 无现任")
    rank_in = SOURCE_RANK[incoming.source_kind]
    rank_cur = SOURCE_RANK[current.source_kind]
    if incoming.value == current.value:
        if rank_in >= rank_cur:
            return Verdict("accept", "同值重申")
        return Verdict("reject", "重复断言不降级现任来源")
    if rank_in > rank_cur:
        return Verdict("accept", "来源等级更高")
    if rank_in < rank_cur:
        return Verdict("contested", "来源等级低于现任，不发生覆盖")
    if incoming.ts < current.ts:
        return Verdict("contested", "时间戳早于现任")
    if incoming.ts == current.ts:
        return Verdict("contested", "同级同刻矛盾")
    return Verdict("accept", "同级新观测顶旧观测")


def apply_record(view: LedgerView, record: FactRecord) -> Verdict:
    if record.id in view.by_id:
        return Verdict("reject", "重复记录 id")
    view.by_id[record.id] = record
    if is_multi_value(record.key):
        current = next(
            (r for r in view.active_multi.get(record.key, []) if r.value == record.value), None
        )
    else:
        current = view.active.get(record.key)
    verdict = adjudicate(record, current, key_type(record.key))
    if verdict.kind == "accept":
        if record.restore is not None:
            target = view.by_id.get(record.restore)
            if target is None or target.key != record.key or is_multi_value(record.key):
                return Verdict("reject", "restore 目标不存在或 key 不符")
            view.active[record.key] = target
            return verdict
        if is_multi_value(record.key):
            view.active_multi.setdefault(record.key, []).append(record)
        else:
            view.active[record.key] = record
    elif verdict.kind == "contested":
        view.contested.setdefault(record.key, []).append(record)
    return verdict


def replay(records: list[FactRecord]) -> LedgerView:
    view = LedgerView()
    for record in records:
        apply_record(view, record)
    return view


def active_constraints(view: LedgerView) -> tuple[str, ...]:
    return tuple(
        view.active[key].value
        for key in sorted(view.active)
        if key_type(key) == "stable-constraint"
    )


def version_chain(view: LedgerView, record_id: str) -> list[FactRecord]:
    chain: list[FactRecord] = []
    seen: set[str] = set()
    current = view.by_id.get(record_id)
    while current is not None and current.id not in seen:
        chain.append(current)
        seen.add(current.id)
        current = view.by_id.get(current.supersedes) if current.supersedes else None
    return chain


def _format_ts(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")


def _format_value(value: str) -> str:
    return f'"{value}"' if " " in value else value


def _format_line(record: FactRecord) -> str:
    sources = ",".join(record.source_entry_ids)
    return (
        f"{record.key} = {_format_value(record.value)} "
        f"({record.source_kind}, {sources}, ts={_format_ts(record.ts)})"
    )


def serialize_active(view: LedgerView) -> str:
    lines = ["<ledger>"]
    for key in sorted(view.active):
        lines.append(_format_line(view.active[key]))
    for key in sorted(view.active_multi):
        for record in view.active_multi[key]:
            lines.append(_format_line(record))
    for key in sorted(view.contested):
        for record in view.contested[key]:
            sources = ",".join(record.source_entry_ids)
            lines.append(
                f'{key} = [contested] {_format_value(record.value)} '
                f"({record.source_kind}, {sources}) 存在争议，需验证"
            )
    lines.append("</ledger>")
    return "\n".join(lines)


def fact_to_dict(record: FactRecord) -> dict:
    return {
        "id": record.id,
        "key": record.key,
        "value": record.value,
        "source_kind": record.source_kind,
        "source_entry_ids": list(record.source_entry_ids),
        "ts": record.ts,
        "supersedes": record.supersedes,
        "restore": record.restore,
    }


def fact_from_dict(data: dict) -> FactRecord:
    return FactRecord(
        id=data["id"],
        key=data["key"],
        value=data["value"],
        source_kind=data["source_kind"],
        source_entry_ids=tuple(data.get("source_entry_ids") or ()),
        ts=float(data["ts"]),
        supersedes=data.get("supersedes"),
        restore=data.get("restore"),
    )
