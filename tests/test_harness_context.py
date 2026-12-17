"""Tests for agent_memory compaction bridged into the harness."""

import tempfile
import unittest
from pathlib import Path

from agent_memory.compaction import CompactionSettings
from agent_memory.ledger import replay
from agent_memory.provider import FauxProvider
from agent_memory.session import SessionStore
from muti_agent.core.llm import LLMResponse, ScriptedLLM
from muti_agent.core.models import ChatMessage, ToolCall, Usage
from muti_agent.harness import (
    AgentHarness,
    CompactionPolicy,
    FunctionToolExecutor,
    HarnessHooks,
    TurnSnapshot,
)
from muti_agent.harness.tools import HarnessToolContext


def _settings(**overrides) -> CompactionSettings:
    values = dict(
        context_window=100,
        reserve_tokens=4,
        keep_recent_tokens=10,
        full_ratio=0.5,
        micro_ratio=0.4,
        enable_llm_claims=False,
        tool_result_truncate_chars=100,
    )
    values.update(overrides)
    return CompactionSettings(**values)


def _snapshot(messages: tuple[ChatMessage, ...]) -> TurnSnapshot:
    assistant = next(
        message for message in reversed(messages)
        if message.role == "assistant"
    )
    tool_results = tuple(
        message for message in messages if message.role == "tool"
    )
    return TurnSnapshot(
        turn=1,
        assistant=assistant,
        tool_results=tool_results,
        messages=messages,
        context_messages=messages,
        usage=Usage(),
    )


class CompactionPolicyTest(unittest.IsolatedAsyncioTestCase):
    async def test_full_compaction_preserves_system_and_facts(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(str(Path(tmp) / "session.jsonl"))
            provider = FauxProvider(lambda messages: "narrative summary")
            policy = CompactionPolicy(
                store=store,
                provider=provider,
                settings=_settings(),
            )
            call = ToolCall(
                id="c1", name="read", arguments={"path": "a.py"}
            )
            call2 = ToolCall(
                id="c2", name="read", arguments={"path": "b.py"}
            )
            user = ChatMessage(
                role="user", content="必须使用 Python 实现。"
            )
            assistant = ChatMessage(
                role="assistant", content="", tool_calls=(call,)
            )
            tool = ChatMessage(
                role="tool",
                content="y" * 400,
                tool_call_id="c1",
                name="read",
            )
            user2 = ChatMessage(role="user", content="next")
            assistant2 = ChatMessage(
                role="assistant", content="", tool_calls=(call2,)
            )
            tool2 = ChatMessage(
                role="tool",
                content="ok",
                tool_call_id="c2",
                name="read",
            )
            messages = (
                ChatMessage(role="system", content="system rules"),
                user,
                assistant,
                tool,
                user2,
                assistant2,
                tool2,
            )

            patch = await policy.prepare_next_turn(_snapshot(messages))

            self.assertIsNotNone(patch)
            self.assertEqual(patch.messages[0].role, "system")
            self.assertEqual(patch.messages[0].content, "system rules")
            text = "\n".join(
                message.content for message in patch.messages
            )
            self.assertIn("narrative summary", text)
            self.assertNotIn("y" * 400, text)
            self.assertIn("ok", text)
            self.assertTrue(policy.events)
            event = policy.events[0]
            self.assertEqual(event.kind, "full")
            self.assertGreater(event.tokens_before, event.tokens_after)

            branch = store.branch()
            self.assertTrue(
                any(entry.type == "compaction" for entry in branch)
            )
            message_roles = [
                entry.data.get("role")
                for entry in branch
                if entry.type == "message"
            ]
            self.assertNotIn("system", message_roles)
            facts = store.fact_records()
            self.assertTrue(
                any(record.key.startswith("constraint:") for record in facts)
            )
            self.assertTrue(
                any(record.key == "file:read" for record in facts)
            )

    async def test_microcompaction_replaces_old_tool_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(str(Path(tmp) / "session.jsonl"))
            policy = CompactionPolicy(
                store=store,
                provider=FauxProvider(lambda messages: "unused"),
                settings=_settings(
                    context_window=1000,
                    full_ratio=0.9,
                    micro_ratio=0.05,
                    micro_keep_groups=1,
                    micro_min_chars=10,
                ),
                extract_facts=False,
            )
            c1 = ToolCall(
                id="c1", name="read", arguments={"path": "a.py"}
            )
            c2 = ToolCall(
                id="c2", name="read", arguments={"path": "b.py"}
            )
            messages = (
                ChatMessage(role="system", content="rules"),
                ChatMessage(role="user", content="first"),
                ChatMessage(
                    role="assistant", content="", tool_calls=(c1,)
                ),
                ChatMessage(
                    role="tool",
                    content="a" * 200,
                    tool_call_id="c1",
                    name="read",
                ),
                ChatMessage(role="user", content="second"),
                ChatMessage(
                    role="assistant", content="", tool_calls=(c2,)
                ),
                ChatMessage(
                    role="tool",
                    content="b" * 200,
                    tool_call_id="c2",
                    name="read",
                ),
            )

            patch = await policy.prepare_next_turn(_snapshot(messages))

            self.assertIsNotNone(patch)
            self.assertEqual(policy.events[0].kind, "micro")
            self.assertGreater(policy.events[0].micro_replaced, 0)
            text = "\n".join(message.content for message in patch.messages)
            self.assertIn("[toolResult 已清理", text)
            self.assertIn("b" * 200, text)
            self.assertNotIn("a" * 200, text)
            self.assertEqual(patch.messages[0].content, "rules")

    async def test_tool_metadata_is_extracted_into_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(str(Path(tmp) / "session.jsonl"))
            policy = CompactionPolicy(
                store=store,
                provider=FauxProvider(lambda messages: "unused"),
                settings=CompactionSettings(),
            )
            call = ToolCall(
                id="c1", name="bash", arguments={"command": "pytest -q"}
            )
            messages = (
                ChatMessage(role="system", content="rules"),
                ChatMessage(role="user", content="修测试"),
                ChatMessage(role="assistant", content="", tool_calls=(call,)),
                ChatMessage(
                    role="tool",
                    content="1 failed",
                    tool_call_id="c1",
                    name="bash",
                    is_error=True,
                    exit_code=1,
                ),
            )

            await policy.prepare_next_turn(_snapshot(messages))

            facts = {record.key: record.value for record in store.fact_records()}
            self.assertEqual(facts.get("cmd:failed"), "pytest -q")
            self.assertEqual(
                [value for key, value in facts.items() if key.startswith("test:")],
                ["fail"],
            )

    async def test_failed_file_tool_does_not_record_modification(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(str(Path(tmp) / "session.jsonl"))
            policy = CompactionPolicy(
                store=store,
                provider=FauxProvider(lambda messages: "unused"),
                settings=CompactionSettings(),
            )
            call = ToolCall(
                id="c1",
                name="edit",
                arguments={"path": "src/a.py", "old": "x", "new": "y"},
            )
            messages = (
                ChatMessage(role="system", content="rules"),
                ChatMessage(role="user", content="改代码"),
                ChatMessage(role="assistant", content="", tool_calls=(call,)),
                ChatMessage(
                    role="tool",
                    content="old 片段不存在",
                    tool_call_id="c1",
                    name="edit",
                    is_error=True,
                ),
            )

            await policy.prepare_next_turn(_snapshot(messages))

            self.assertFalse(
                any(
                    record.key == "file:modified"
                    for record in store.fact_records()
                )
            )

    async def test_dependency_manifest_write_records_deps_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(str(Path(tmp) / "session.jsonl"))
            policy = CompactionPolicy(
                store=store,
                provider=FauxProvider(lambda messages: "unused"),
                settings=CompactionSettings(),
            )
            call = ToolCall(
                id="c1",
                name="write",
                arguments={"path": "package.json", "content": "{}"},
            )
            messages = (
                ChatMessage(role="system", content="rules"),
                ChatMessage(role="user", content="加依赖"),
                ChatMessage(role="assistant", content="", tool_calls=(call,)),
                ChatMessage(
                    role="tool",
                    content="written package.json",
                    tool_call_id="c1",
                    name="write",
                ),
            )

            await policy.prepare_next_turn(_snapshot(messages))

            deps = [
                record.value
                for record in store.fact_records()
                if record.key == "deps:modified"
            ]
            self.assertEqual(deps, ["package.json"])

    async def test_user_constraint_update_supersedes_in_harness(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(str(Path(tmp) / "session.jsonl"))
            policy = CompactionPolicy(
                store=store,
                provider=FauxProvider(lambda messages: "unused"),
                settings=CompactionSettings(),
            )
            first = (
                ChatMessage(role="system", content="rules"),
                ChatMessage(role="user", content="禁止新增依赖"),
                ChatMessage(role="assistant", content="ok"),
            )
            await policy.prepare_next_turn(_snapshot(first))
            first_id = next(
                record.id
                for record in store.fact_records()
                if record.key == "constraint:deps"
            )

            second = first + (
                ChatMessage(role="user", content="现在允许新增依赖"),
                ChatMessage(role="assistant", content="ok"),
            )
            await policy.prepare_next_turn(_snapshot(second))

            view = replay(store.fact_records())
            self.assertEqual(
                view.active["constraint:deps"].value, "现在允许新增依赖"
            )
            self.assertEqual(
                view.active["constraint:deps"].supersedes, first_id
            )

    async def test_compaction_hook_runs_before_next_llm_call(self):
        class RecordingLLM:
            def __init__(self):
                self.calls = []

            async def complete(
                self, messages, *, tools=(), model=None, temperature=0.0
            ):
                self.calls.append(list(messages))
                if len(self.calls) == 1:
                    return LLMResponse(
                        content="",
                        tool_calls=(
                            ToolCall(
                                id="c1",
                                name="echo",
                                arguments={"q": "x"},
                            ),
                        ),
                    )
                return LLMResponse(content="done")

        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(str(Path(tmp) / "session.jsonl"))
            policy = CompactionPolicy(
                store=store,
                provider=FauxProvider(lambda messages: "compacted summary"),
                settings=_settings(),
                overhead_tokens=0,
            )
            executor = FunctionToolExecutor()

            async def echo(arguments, context):
                return "z" * 240

            executor.register(
                name="echo",
                description="echo",
                parameters={
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                },
                handler=echo,
            )
            llm = RecordingLLM()
            harness = AgentHarness(
                llm=llm,
                tools=executor,
                system_prompt="rules",
                hooks=policy.as_hooks(),
            )
            result = await harness.run("long task " + "q" * 200)

            self.assertEqual(result.status, "completed")
            second_context = "\n".join(
                message.content for message in llm.calls[1]
            )
            self.assertIn("compacted summary", second_context)
            self.assertIn("rules", second_context)
            self.assertTrue(policy.events)
            self.assertEqual(policy.events[0].kind, "full")


class CompactionSyncTest(unittest.IsolatedAsyncioTestCase):
    async def test_sync_aligns_a_trimmed_suffix_without_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(str(Path(tmp) / "session.jsonl"))
            policy = CompactionPolicy(
                store=store,
                provider=FauxProvider(lambda messages: "unused"),
                settings=_settings(context_window=10_000, full_ratio=0.99),
                extract_facts=False,
            )
            user1 = ChatMessage(role="user", content="first")
            assistant1 = ChatMessage(role="assistant", content="one")
            user2 = ChatMessage(role="user", content="second")
            assistant2 = ChatMessage(role="assistant", content="two")
            system = ChatMessage(role="system", content="rules")

            await policy.prepare_next_turn(
                _snapshot((system, user1, assistant1, user2, assistant2))
            )
            self.assertEqual(
                len(
                    [
                        entry
                        for entry in store.branch()
                        if entry.type == "message"
                    ]
                ),
                4,
            )

            user3 = ChatMessage(role="user", content="third")
            assistant3 = ChatMessage(role="assistant", content="three")
            await policy.prepare_next_turn(
                _snapshot(
                    (system, user2, assistant2, user3, assistant3)
                )
            )
            stored = [
                entry.data.get("content")
                for entry in store.branch()
                if entry.type == "message"
            ]
            self.assertEqual(
                stored,
                ["first", "one", "second", "two", "third", "three"],
            )


class CompactionRestoreTest(unittest.IsolatedAsyncioTestCase):
    async def test_restore_state_seeds_a_new_store_and_cursor(self):
        with tempfile.TemporaryDirectory() as tmp:
            messages = (
                ChatMessage(role="system", content="rules"),
                ChatMessage(role="user", content="必须使用 Python 实现。"),
                ChatMessage(
                    role="assistant",
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="c1", name="read", arguments={"path": "a.py"}
                        ),
                    ),
                ),
                ChatMessage(
                    role="tool",
                    content="y" * 400,
                    tool_call_id="c1",
                    name="read",
                ),
            )
            first_store = SessionStore(str(Path(tmp) / "first.jsonl"))
            first = CompactionPolicy(
                store=first_store,
                provider=FauxProvider(lambda messages: "summary"),
                settings=_settings(),
            )
            await first.prepare_next_turn(_snapshot(messages))
            state = first.export_state()
            self.assertGreater(state["synced"], 0)

            second_store = SessionStore(str(Path(tmp) / "second.jsonl"))
            second = CompactionPolicy(
                store=second_store,
                provider=FauxProvider(lambda messages: "summary"),
                settings=_settings(),
            )
            second.restore_state(state, messages)

            self.assertEqual(second.export_state(), state)
            stored = [
                entry
                for entry in second_store.branch()
                if entry.type == "message"
            ]
            self.assertEqual(len(stored), state["synced"])
            self.assertFalse(
                any(
                    entry.data.get("role") == "system"
                    for entry in stored
                )
            )

    async def test_recall_tool_reads_original_from_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(str(Path(tmp) / "session.jsonl"))
            store.append("message", {"role": "tool", "content": "AssertionError: 期望 3 实际 13"})
            policy = CompactionPolicy(
                store=store,
                provider=FauxProvider(lambda messages: "unused"),
                settings=_settings(),
            )
            executor = FunctionToolExecutor()
            policy.register_recall_tool(executor)

            self.assertIn("session_recall", [spec.name for spec in executor.specs()])
            result = await executor.execute(
                ToolCall(id="r1", name="session_recall", arguments={"query": "期望实际"}),
                HarnessToolContext(run_id="r", trace_id="t", turn=1, tool_call_id="r1"),
            )
            self.assertIn("期望 3 实际 13", result.content)
            miss = await executor.execute(
                ToolCall(id="r2", name="session_recall", arguments={"query": "nothing"}),
                HarnessToolContext(run_id="r", trace_id="t", turn=1, tool_call_id="r2"),
            )
            self.assertIn("[无命中]", miss.content)


if __name__ == "__main__":
    unittest.main()
