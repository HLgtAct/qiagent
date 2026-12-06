"""最小 agent loop：唯一接线文件，串起硬事实抽取、账本裁决、分级压缩与 recall。"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
from dataclasses import dataclass

from .compaction import (
    CompactionError,
    CompactionSettings,
    compact,
    context_tokens,
    microcompact_items,
    needs_full_compaction,
)
from .extract import ToolResult, extract_from_tool_result, extract_user_facts
from .ledger import FactRecord, LedgerView, apply_record, fact_to_dict, replay
from .provider import Provider
from .recall import recall
from .session import SessionStore

ALLOWED_COMMANDS = ("python", "python3", "pytest", "node", "npm", "ls", "cat", "echo", "grep")
MAX_TOOL_CHARS = 20000
OVERFLOW_MARKERS = (
    "context_length",
    "maximum context",
    "too many tokens",
    "context window",
    "reduce the length",
)

TOOLS: tuple[dict, ...] = (
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "读取文件内容",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "覆盖写入文件",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "把文件中的 old 片段替换为 new",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old": {"type": "string"},
                    "new": {"type": "string"},
                },
                "required": ["path", "old", "new"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "执行白名单命令",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "session_recall",
            "description": "检索本会话被压缩掉的原文，返回带 entry id 的命中",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "entry_type": {"type": "string"},
                    "path": {"type": "string"},
                    "top_k": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
)


@dataclass
class LoopResult:
    turns: int
    final_text: str
    ledger: LedgerView
    compactions: int = 0
    micro_replacements: int = 0
    errors: tuple[str, ...] = ()


def _resolve(workspace: str, path: object) -> str:
    root = os.path.abspath(workspace)
    full = os.path.abspath(os.path.join(root, str(path)))
    if full != root and not full.startswith(root + os.sep):
        raise ValueError("路径越出工作区")
    return full


def run_tool(name: str, args: dict, workspace: str) -> ToolResult:
    try:
        if name == "read":
            with open(_resolve(workspace, args["path"]), "r", encoding="utf-8") as fh:
                return ToolResult(fh.read()[:MAX_TOOL_CHARS])
        if name == "write":
            with open(_resolve(workspace, args["path"]), "w", encoding="utf-8") as fh:
                fh.write(str(args.get("content", "")))
            return ToolResult(f"written {args['path']}")
        if name == "edit":
            target = _resolve(workspace, args["path"])
            with open(target, "r", encoding="utf-8") as fh:
                text = fh.read()
            old = str(args.get("old", ""))
            new = str(args.get("new", ""))
            if old not in text:
                return ToolResult(f"old 片段不存在: {old!r}", is_error=True)
            with open(target, "w", encoding="utf-8") as fh:
                fh.write(text.replace(old, new, 1))
            return ToolResult(f"edited {args['path']}")
        if name == "bash":
            argv = shlex.split(str(args.get("command", "")))
            if not argv:
                return ToolResult("空命令", is_error=True)
            if argv[0] not in ALLOWED_COMMANDS:
                return ToolResult(f"命令不在白名单: {argv[0]}", exit_code=126, is_error=True)
            proc = subprocess.run(
                argv, cwd=workspace, capture_output=True, text=True, timeout=120
            )
            content = (proc.stdout or "") + (proc.stderr or "")
            return ToolResult(
                content[:MAX_TOOL_CHARS], exit_code=proc.returncode, is_error=proc.returncode != 0
            )
    except Exception as exc:
        return ToolResult(f"{type(exc).__name__}: {exc}", is_error=True)
    return ToolResult(f"未知工具: {name}", is_error=True)


def _recall_text(store: SessionStore, args: dict) -> str:
    hits = recall(
        store.branch(),
        str(args.get("query", "")),
        args.get("entry_type"),
        args.get("path"),
        int(args.get("top_k") or 5),
    )
    if not hits:
        return "[无命中] 档案中没有匹配内容，不要编造。"
    blocks = []
    for hit in hits:
        neighbors = ", ".join(hit.neighbor_ids) or "无"
        blocks.append(
            f"entry={hit.entry_id} type={hit.entry_type} score={hit.score} 相邻={neighbors}\n{hit.text}"
        )
    return "\n\n".join(blocks)


def _record_facts(view: LedgerView, store: SessionStore, records: list[FactRecord]) -> None:
    for record in records:
        verdict = apply_record(view, record)
        if verdict.kind in ("accept", "contested"):
            store.append("fact", fact_to_dict(record))


def assemble(store: SessionStore, settings: CompactionSettings) -> tuple[list[dict], int]:
    items = store.context_items()
    tokens = context_tokens([item.message for item in items])
    replaced = 0
    if tokens >= settings.micro_ratio * settings.context_window:
        items, replaced = microcompact_items(items, settings)
    return [item.message for item in items], replaced


def _is_overflow(error: str) -> bool:
    lowered = error.lower()
    return any(marker in lowered for marker in OVERFLOW_MARKERS)


def _drop_last_assistant(store: SessionStore) -> bool:
    for entry in reversed(store.branch()):
        if entry.type != "message":
            continue
        if entry.data.get("role") == "assistant":
            if entry.parent_id:
                store.fork(entry.parent_id)
                return True
            return False
        return False
    return False


def run_loop(
    task: str,
    provider: Provider,
    store: SessionStore,
    settings: CompactionSettings | None = None,
    *,
    workspace: str | None = None,
    max_turns: int = 20,
    max_tokens: int = 4096,
    tools: tuple[dict, ...] = TOOLS,
) -> LoopResult:
    settings = settings or CompactionSettings()
    workspace = workspace or os.getcwd()
    view = replay(store.fact_records())
    errors: list[str] = []
    compactions = 0
    micro_total = 0
    user_entry = store.append("message", {"role": "user", "content": task})
    _record_facts(
        view,
        store,
        extract_user_facts(
            task,
            user_entry,
            ts=store.now(),
            is_first=True,
            active=view.active,
        ),
    )
    final_text = ""
    turns = 0
    for turn in range(max_turns):
        turns = turn + 1
        messages, replaced = assemble(store, settings)
        micro_total += replaced
        response = provider.complete(messages, max_tokens=max_tokens, tools=tools)
        if response.error and _is_overflow(response.error):
            _drop_last_assistant(store)
            try:
                if compact(store, view, provider, settings) is not None:
                    compactions += 1
            except CompactionError as exc:
                errors.append(f"溢出压缩失败: {exc}")
                return LoopResult(turns, final_text, view, compactions, micro_total, tuple(errors))
            messages, replaced = assemble(store, settings)
            micro_total += replaced
            response = provider.complete(messages, max_tokens=max_tokens, tools=tools)
        if response.error:
            errors.append(response.error)
            return LoopResult(turns, final_text, view, compactions, micro_total, tuple(errors))
        message: dict = {"role": "assistant", "content": response.text}
        if response.tool_calls:
            message["tool_calls"] = list(response.tool_calls)
        store.append("message", message)
        final_text = response.text or final_text
        if not response.tool_calls:
            break
        for call in response.tool_calls:
            function = call.get("function") or {}
            name = function.get("name", "")
            try:
                args = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            if name == "session_recall":
                result = ToolResult(_recall_text(store, args))
            else:
                result = run_tool(name, args, workspace)
            tool_entry = store.append(
                "message",
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", ""),
                    "name": name,
                    "content": result.content,
                    "exit_code": result.exit_code,
                },
            )
            _record_facts(
                view,
                store,
                extract_from_tool_result(name, args, result, tool_entry, ts=store.now()),
            )
        messages, replaced = assemble(store, settings)
        micro_total += replaced
        if needs_full_compaction(context_tokens(messages), settings):
            try:
                if compact(store, view, provider, settings) is not None:
                    compactions += 1
            except CompactionError as exc:
                errors.append(f"压缩失败: {exc}")
    return LoopResult(turns, final_text, view, compactions, micro_total, tuple(errors))
