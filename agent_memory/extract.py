"""硬事实抽取：工具结果与用户原话直接入账，绕过 LLM。"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from .ledger import FactRecord, fact_id

DEFAULT_TEST_PATTERNS = (
    "pytest",
    "npm test",
    "npm run test",
    "unittest",
    "go test",
    "mvn test",
    "jest",
    "vitest",
)

_CONSTRAINT_TRIGGERS = (
    "禁止",
    "不许",
    "不要",
    "不能",
    "不得",
    "必须",
    "务必",
    "只能",
    "只允许",
    "别改",
    "don't",
    "do not",
    "must not",
    "never",
)
_CONSTRAINT_TOPICS = (
    ("deps", ("依赖", "dependency", "dependencies", "package", "第三方库", "引库")),
    ("tests", ("测试", "test", "单测")),
    ("compat", ("兼容", "版本", "version", "java", "python", "node")),
    ("style", ("缩进", "格式", "命名", "风格", "lint", "注释")),
    ("scope", ("只改", "只动", "不要改", "不动", "范围")),
)
_SENTENCE_SPLIT = re.compile(r"[。！？!?；;，,\n]+")


@dataclass(frozen=True)
class ToolResult:
    content: str
    exit_code: int | None = None
    is_error: bool = False


def _norm_path(path: object) -> str:
    return str(path).replace("\\", "/")


def _record(entry_id: str, key: str, value: str, source_kind: str, ts: float) -> FactRecord:
    return FactRecord(
        id=fact_id(entry_id, key, value),
        key=key,
        value=value,
        source_kind=source_kind,
        source_entry_ids=(entry_id,),
        ts=ts,
    )


def _is_test_command(command: str, patterns: tuple[str, ...]) -> bool:
    lowered = command.lower()
    return any(pattern.lower() in lowered for pattern in patterns)


def extract_from_tool_result(
    tool_name: str,
    args: dict,
    result: ToolResult,
    entry_id: str,
    *,
    ts: float = 0.0,
    test_patterns: tuple[str, ...] = DEFAULT_TEST_PATTERNS,
) -> list[FactRecord]:
    out: list[FactRecord] = []
    if tool_name == "read" and args.get("path"):
        value = _norm_path(args["path"])
        out.append(_record(entry_id, "file:read", value, "tool", ts))
    elif tool_name in ("write", "edit") and args.get("path"):
        value = _norm_path(args["path"])
        out.append(_record(entry_id, "file:modified", value, "tool", ts))
    elif tool_name == "bash":
        command = str(args.get("command") or "").strip()
        if command and result.exit_code is not None:
            digest = hashlib.sha1(command.encode("utf-8")).hexdigest()[:8]
            code = str(result.exit_code)
            out.append(_record(entry_id, f"cmd:{digest}.exit", code, "tool", ts))
            if result.exit_code != 0:
                out.append(_record(entry_id, "cmd:failed", command, "tool", ts))
            if _is_test_command(command, test_patterns):
                status = "pass" if result.exit_code == 0 else "fail"
                out.append(_record(entry_id, "test:unit.status", status, "tool", ts))
    return out


def _has_trigger(sentence: str) -> bool:
    lowered = sentence.lower()
    return any(trigger in lowered for trigger in _CONSTRAINT_TRIGGERS)


def _topic(sentence: str) -> str:
    lowered = sentence.lower()
    for slot, keywords in _CONSTRAINT_TOPICS:
        if any(keyword in lowered for keyword in keywords):
            return slot
    return hashlib.sha1(sentence.encode("utf-8")).hexdigest()[:8]


def extract_user_facts(
    text: str, entry_id: str, *, ts: float = 0.0, is_first: bool = False
) -> list[FactRecord]:
    out: list[FactRecord] = []
    clean = (text or "").strip()
    if not clean:
        return out
    if is_first:
        out.append(_record(entry_id, "task:goal", clean, "user", ts))
    for sentence in _SENTENCE_SPLIT.split(clean):
        candidate = sentence.strip()
        if not candidate or not _has_trigger(candidate):
            continue
        out.append(_record(entry_id, f"constraint:{_topic(candidate)}", candidate, "user", ts))
    return out
