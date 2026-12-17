"""硬事实抽取：工具结果与用户原话直接入账，绕过 LLM。"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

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

DEPENDENCY_MANIFESTS = frozenset(
    {
        "package.json",
        "package-lock.json",
        "pnpm-lock.yaml",
        "yarn.lock",
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "pipfile",
        "poetry.lock",
        "requirements.txt",
        "pom.xml",
        "build.gradle",
        "build.gradle.kts",
        "go.mod",
        "go.sum",
        "cargo.toml",
        "cargo.lock",
        "gemfile",
        "composer.json",
    }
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
_UPDATE_TRIGGERS = (
    "现在允许",
    "现在可以",
    "可以使用",
    "可以新增",
    "可以引入",
    "允许",
    "改为",
    "改成",
    "换成",
    "解除",
    "取消",
    "不再",
    "无需",
    "不用",
    "放开",
    "no longer",
)
_SENTENCE_SPLIT = re.compile(r"[。！？!?；;，,\n]+")


@dataclass(frozen=True)
class ToolResult:
    content: str
    exit_code: int | None = None
    is_error: bool = False


class ConstraintExtractor(Protocol):
    """用户原话 → 约束事实。默认实现是关键词规则 extract_user_facts。"""

    # TODO(memory): 增加 LLM 抽取实现——模型输出 key/value/spans，
    # 复用 validate_claim 的引用校验后以 source_kind="user" 入账，
    # 解决关键词漏判、逗号切句与未命中主题无法 supersede 的问题。
    def __call__(
        self,
        text: str,
        entry_id: str,
        *,
        ts: float = 0.0,
        is_first: bool = False,
        active: Mapping[str, FactRecord] | None = None,
    ) -> list[FactRecord]: ...


def _norm_path(path: object) -> str:
    return str(path).replace("\\", "/")


def _record(
    entry_id: str,
    key: str,
    value: str,
    source_kind: str,
    ts: float,
    *,
    supersedes: str | None = None,
) -> FactRecord:
    return FactRecord(
        id=fact_id(entry_id, key, value),
        key=key,
        value=value,
        source_kind=source_kind,
        source_entry_ids=(entry_id,),
        ts=ts,
        supersedes=supersedes,
    )


def _is_test_command(command: str, patterns: tuple[str, ...]) -> bool:
    lowered = command.lower()
    return any(pattern.lower() in lowered for pattern in patterns)


def _is_dependency_manifest(path: str) -> bool:
    return path.rsplit("/", 1)[-1].lower() in DEPENDENCY_MANIFESTS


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
    if tool_name == "read" and args.get("path") and not result.is_error:
        value = _norm_path(args["path"])
        out.append(_record(entry_id, "file:read", value, "tool", ts))
    elif tool_name in ("write", "edit") and args.get("path") and not result.is_error:
        value = _norm_path(args["path"])
        out.append(_record(entry_id, "file:modified", value, "tool", ts))
        if _is_dependency_manifest(value):
            out.append(_record(entry_id, "deps:modified", value, "tool", ts))
    elif tool_name == "bash":
        command = str(args.get("command") or "").strip()
        if command and result.exit_code is not None:
            digest = hashlib.sha1(command.encode("utf-8")).hexdigest()[:8]
            code = str(result.exit_code)
            out.append(_record(entry_id, f"cmd:{digest}.exit", code, "tool", ts))
            if result.exit_code != 0:
                out.append(_record(entry_id, "cmd:failed", command, "tool", ts))
            if _is_test_command(command, test_patterns):
                # 按命令分 key：全量失败后跑子集通过，不能把全量状态覆盖成 pass。
                status = "pass" if result.exit_code == 0 else "fail"
                out.append(_record(entry_id, f"test:{digest}.status", status, "tool", ts))
    return out


def _has_trigger(sentence: str) -> bool:
    lowered = sentence.lower()
    return any(trigger in lowered for trigger in _CONSTRAINT_TRIGGERS)


def _has_update_cue(sentence: str) -> bool:
    lowered = sentence.lower()
    return any(trigger in lowered for trigger in _UPDATE_TRIGGERS)


def _topic(sentence: str) -> tuple[str, bool]:
    lowered = sentence.lower()
    for slot, keywords in _CONSTRAINT_TOPICS:
        if any(keyword in lowered for keyword in keywords):
            return slot, True
    return hashlib.sha1(sentence.encode("utf-8")).hexdigest()[:8], False


def extract_user_facts(
    text: str,
    entry_id: str,
    *,
    ts: float = 0.0,
    is_first: bool = False,
    active: Mapping[str, FactRecord] | None = None,
) -> list[FactRecord]:
    out: list[FactRecord] = []
    clean = (text or "").strip()
    if not clean:
        return out
    if is_first:
        out.append(_record(entry_id, "task:goal", clean, "user", ts))
    for sentence in _SENTENCE_SPLIT.split(clean):
        candidate = sentence.strip()
        if not candidate:
            continue
        is_prohibition = _has_trigger(candidate)
        is_update = _has_update_cue(candidate)
        if not is_prohibition and not is_update:
            continue
        topic, matched = _topic(candidate)
        if is_update and not is_prohibition and not matched:
            continue
        key = f"constraint:{topic}"
        supersedes = None
        if is_update and active is not None:
            current = active.get(key)
            if current is not None:
                supersedes = current.id
        out.append(
            _record(entry_id, key, candidate, "user", ts, supersedes=supersedes)
        )
    return out
