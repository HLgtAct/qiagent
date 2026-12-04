"""demo：造一段 faux 会话，跑账本 → 压缩 → 探针，不碰真实 API。"""
from __future__ import annotations

import json
import os
import tempfile

from .compaction import CompactionSettings, compact
from .extract import ToolResult, extract_from_tool_result, extract_user_facts
from .ledger import LedgerView, apply_record, fact_to_dict, replay, serialize_active
from .probe import build_questions, entry_text, replay_compaction, run_probe
from .provider import FauxProvider
from .session import SessionStore

DEMO_TASK = "给 user 模块加缓存，禁止新增依赖"
DEMO_NARRATIVE = (
    "## Goal\n给 user 模块加缓存\n"
    "## Progress\n已实现内存缓存并修掉一处测试失败\n"
    "## Next Steps\n1. 补缓存过期逻辑 2. 更新文档\n"
    "## Key Decisions\n用 Map 自建缓存而非引库——用户禁止新增依赖\n"
)


def _record(view: LedgerView, store: SessionStore, records: list) -> None:
    for record in records:
        verdict = apply_record(view, record)
        if verdict.kind in ("accept", "contested"):
            store.append("fact", fact_to_dict(record))


def _tool_round(
    store: SessionStore, view: LedgerView, name: str, args: dict, result: ToolResult
) -> None:
    call_id = f"call_{name}_{len(store.branch())}"
    store.append(
        "message",
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
            ],
        },
    )
    entry_id = store.append(
        "message",
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": result.content,
            "exit_code": result.exit_code,
        },
    )
    _record(view, store, extract_from_tool_result(name, args, result, entry_id, ts=store.now()))


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        store = SessionStore(os.path.join(tmp, "session.jsonl"))
        view = replay([])
        user_entry = store.append("message", {"role": "user", "content": DEMO_TASK})
        _record(view, store, extract_user_facts(DEMO_TASK, user_entry, ts=store.now(), is_first=True))
        _tool_round(
            store,
            view,
            "read",
            {"path": "src/user.ts"},
            ToolResult("export class User {\n" + "  id: string;\n" * 40 + "}\n"),
        )
        _tool_round(store, view, "edit", {"path": "src/user.ts"}, ToolResult("edited src/user.ts"))
        _tool_round(
            store,
            view,
            "bash",
            {"command": "pytest -q"},
            ToolResult(
                "AssertionError: expected 3 to equal 13\n" + "E   assert 3 == 13\n" * 30 + "1 failed",
                exit_code=1,
            ),
        )
        _tool_round(
            store, view, "bash", {"command": "pytest -q"}, ToolResult("3 passed", exit_code=0)
        )
        print("== active 账本（压缩前）==")
        print(serialize_active(view))

        settings = CompactionSettings(
            context_window=120,
            reserve_tokens=20,
            keep_recent_tokens=40,
            enable_llm_claims=False,
        )
        result = compact(store, view, FauxProvider([DEMO_NARRATIVE]), settings)
        if result is None:
            print("未触发压缩")
            return 1
        print("\n== 压缩产物 ==")
        print(result.summary)
        print(f"\ntokens: {result.tokens_before} -> {result.tokens_after}")

        summary, region, _ = replay_compaction(store)
        questions = build_questions(region)
        archive = "\n".join(entry_text(entry) for entry in store.branch())
        report = run_probe(questions, summary, FauxProvider(lambda messages: summary), archive)
        print("\n== 探针（faux 抽取式答题）==")
        print(
            json.dumps(
                {
                    "questions": report.total,
                    "recall": round(report.recall, 4),
                    "hallucination_rate": round(report.hallucination_rate, 4),
                    "weak_recall": round(report.weak_recall, 4),
                    "details": report.details,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
