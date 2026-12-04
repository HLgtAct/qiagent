import json
import os
import tempfile
import unittest

from agent_memory.compaction import CompactionSettings
from agent_memory.loop import assemble, run_loop
from agent_memory.provider import FauxProvider, Response
from agent_memory.session import SessionStore


def tool_call(call_id, name, args):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _round(store, name, args, content, exit_code=None):
    call_id = f"c{len(store.branch())}"
    store.append(
        "message",
        {"role": "assistant", "content": "", "tool_calls": [tool_call(call_id, name, args)]},
    )
    return store.append(
        "message",
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": content,
            "exit_code": exit_code,
        },
    )


class LoopTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.workspace = tmp.name
        self.path = os.path.join(tmp.name, "session.jsonl")
        with open(os.path.join(self.workspace, "a.txt"), "w", encoding="utf-8") as fh:
            fh.write("hello")
        self.store = SessionStore(self.path)

    def test_tool_facts_are_recorded_and_loop_finishes(self):
        provider = FauxProvider(
            [
                Response("", {}, tool_calls=(tool_call("c1", "read", {"path": "a.txt"}),)),
                Response("完成", {}),
            ]
        )
        result = run_loop(
            "读取 a.txt", provider, self.store, workspace=self.workspace, max_turns=4
        )
        self.assertEqual(result.errors, ())
        self.assertEqual(result.final_text, "完成")
        self.assertEqual(result.turns, 2)
        self.assertIn("a.txt", [r.value for r in result.ledger.active_multi["file:read"]])
        self.assertEqual(result.ledger.active["task:goal"].value, "读取 a.txt")
        fact_entries = [e for e in self.store.branch() if e.type == "fact"]
        self.assertEqual(len(fact_entries), 2)

    def test_bash_tool_records_exit_code_and_test_status(self):
        provider = FauxProvider(
            [
                Response(
                    "", {}, tool_calls=(tool_call("c1", "bash", {"command": "python -c pass"}),)
                ),
                Response("完成", {}),
            ]
        )
        result = run_loop(
            "跑一下", provider, self.store, workspace=self.workspace, max_turns=4
        )
        self.assertEqual(result.errors, ())
        self.assertNotIn("cmd:failed", result.ledger.active_multi)
        exit_keys = [key for key in result.ledger.active if key.startswith("cmd:") and key.endswith(".exit")]
        self.assertEqual(len(exit_keys), 1)
        self.assertEqual(result.ledger.active[exit_keys[0]].value, "0")

    def test_unknown_tool_is_reported_without_crashing(self):
        provider = FauxProvider(
            [
                Response("", {}, tool_calls=(tool_call("c1", "nope", {}),)),
                Response("完成", {}),
            ]
        )
        result = run_loop("试试", provider, self.store, workspace=self.workspace, max_turns=4)
        self.assertEqual(result.errors, ())
        tool_entries = [
            e for e in self.store.branch() if e.type == "message" and e.data.get("role") == "tool"
        ]
        self.assertIn("未知工具", tool_entries[0].data["content"])

    def test_path_outside_workspace_is_blocked(self):
        provider = FauxProvider(
            [
                Response("", {}, tool_calls=(tool_call("c1", "read", {"path": "../escape.txt"}),)),
                Response("完成", {}),
            ]
        )
        result = run_loop("读文件", provider, self.store, workspace=self.workspace, max_turns=4)
        self.assertEqual(result.errors, ())
        tool_entries = [
            e for e in self.store.branch() if e.type == "message" and e.data.get("role") == "tool"
        ]
        self.assertIn("路径越出工作区", tool_entries[0].data["content"])

    def test_overflow_triggers_compaction_then_retries_once(self):
        for index in range(3):
            _round(self.store, "read", {"path": f"f{index}.ts"}, "x" * 400)
        provider = FauxProvider(
            [
                Response("", {}, error="maximum context length exceeded"),
                "## Goal\n读文件\n## Progress\n已读三个文件\n## Next Steps\n无\n## Key Decisions\n无",
                Response("完成", {}),
            ]
        )
        settings = CompactionSettings(
            context_window=100,
            reserve_tokens=10,
            keep_recent_tokens=20,
            enable_llm_claims=False,
        )
        result = run_loop(
            "继续", provider, self.store, settings, workspace=self.workspace, max_turns=2
        )
        self.assertEqual(result.errors, ())
        self.assertEqual(result.compactions, 1)
        self.assertEqual(result.final_text, "完成")
        self.assertEqual(self.store.build_context()[0]["role"], "user")


class AssembleTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = SessionStore(os.path.join(tmp.name, "session.jsonl"))

    def test_microcompact_applies_at_low_watermark(self):
        for index in range(4):
            _round(self.store, "read", {"path": f"f{index}.ts"}, "x" * 2000)
        settings = CompactionSettings(
            context_window=100, micro_ratio=0.5, micro_keep_groups=1, micro_min_chars=100
        )
        messages, replaced = assemble(self.store, settings)
        self.assertGreater(replaced, 0)
        self.assertIn("已清理", messages[1]["content"])
        self.assertEqual(messages[-1]["content"], "x" * 2000)

    def test_no_microcompact_below_watermark(self):
        _round(self.store, "read", {"path": "f.ts"}, "x" * 2000)
        settings = CompactionSettings(context_window=100_000, micro_ratio=0.7)
        messages, replaced = assemble(self.store, settings)
        self.assertEqual(replaced, 0)
        self.assertEqual(messages[-1]["content"], "x" * 2000)


if __name__ == "__main__":
    unittest.main()
