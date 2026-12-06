import inspect
import unittest
from dataclasses import dataclass

from agent_memory import validate
from agent_memory.ledger import FactRecord
from agent_memory.validate import validate_claim


@dataclass
class StubEntry:
    id: str
    data: dict
    type: str = "message"


def entry(id, content, role="user"):
    return StubEntry(id, {"role": role, "content": content})


def tool_fact(key, value):
    return FactRecord(
        id="f1",
        key=key,
        value=value,
        source_kind="tool",
        source_entry_ids=("e1",),
        ts=1.0,
    )


class ValidateClaimTest(unittest.TestCase):
    def test_rejects_missing_source_ids(self):
        verdict = validate_claim({"key": "decision:x", "value": "y", "spans": ["JWT"]}, {}, {})
        self.assertEqual(verdict.kind, "reject")

    def test_rejects_missing_spans(self):
        entries = {"e1": entry("e1", "我们决定用 JWT 做鉴权")}
        verdict = validate_claim(
            {"key": "decision:x", "value": "y", "source_entry_ids": ["e1"]}, entries, {}
        )
        self.assertEqual(verdict.kind, "reject")

    def test_rejects_unknown_entry_id(self):
        entries = {"e1": entry("e1", "我们决定用 JWT 做鉴权")}
        verdict = validate_claim(
            {"key": "decision:x", "value": "JWT", "source_entry_ids": ["e404"], "spans": ["JWT"]},
            entries,
            {},
        )
        self.assertEqual(verdict.kind, "reject")

    def test_rejects_span_absent_from_source(self):
        entries = {"e1": entry("e1", "我们决定用 JWT 做鉴权")}
        verdict = validate_claim(
            {"key": "decision:x", "value": "RS256", "source_entry_ids": ["e1"], "spans": ["RS256"]},
            entries,
            {},
        )
        self.assertEqual(verdict.kind, "reject")

    def test_rejects_uninformative_span(self):
        entries = {"e1": entry("e1", "我们决定用 JWT 做鉴权")}
        verdict = validate_claim(
            {"key": "decision:x", "value": "y", "source_entry_ids": ["e1"], "spans": ["的"]},
            entries,
            {},
        )
        self.assertEqual(verdict.kind, "reject")

    def test_number_word_boundary_prevents_false_hit(self):
        entries = {"e1": entry("e1", "测试输出：13 个失败")}
        verdict = validate_claim(
            {
                "key": "decision:x",
                "value": "y",
                "source_entry_ids": ["e1"],
                "spans": ["3 个失败"],
            },
            entries,
            {},
        )
        self.assertEqual(verdict.kind, "reject")

    def test_accepts_backslash_path_against_forward_slash_source(self):
        entries = {"e1": entry("e1", "已修改 src/user.ts")}
        verdict = validate_claim(
            {
                "key": "decision:x",
                "value": "y",
                "source_entry_ids": ["e1"],
                "spans": ["src\\user.ts"],
            },
            entries,
            {},
        )
        self.assertEqual(verdict.kind, "accept")

    def test_rejects_tool_only_key(self):
        entries = {"e1": entry("e1", "测试通过")}
        verdict = validate_claim(
            {
                "key": "test:unit.status",
                "value": "pass",
                "source_entry_ids": ["e1"],
                "spans": ["测试通过"],
            },
            entries,
            {"test:unit.status": tool_fact("test:unit.status", "fail")},
        )
        self.assertEqual(verdict.kind, "reject")

    def test_rejects_llm_claim_on_dependency_manifest_key(self):
        entries = {"e1": entry("e1", "修改了 package.json")}
        verdict = validate_claim(
            {
                "key": "deps:modified",
                "value": "package.json",
                "source_entry_ids": ["e1"],
                "spans": ["package.json"],
            },
            entries,
            {},
        )
        self.assertEqual(verdict.kind, "reject")

    def test_rejects_claim_contradicting_tool_fact(self):
        entries = {"e1": entry("e1", "构建产物已生成到 dist/app.js")}
        verdict = validate_claim(
            {
                "key": "task:build",
                "value": "broken",
                "source_entry_ids": ["e1"],
                "spans": ["dist/app.js"],
            },
            entries,
            {"task:build": tool_fact("task:build", "ok")},
        )
        self.assertEqual(verdict.kind, "reject")

    def test_accepts_supported_claim(self):
        entries = {"e1": entry("e1", "我们决定用 JWT 做鉴权")}
        verdict = validate_claim(
            {
                "key": "decision:auth",
                "value": "JWT",
                "source_entry_ids": ["e1"],
                "spans": ["JWT"],
            },
            entries,
            {},
        )
        self.assertEqual(verdict.kind, "accept")


class PurityTest(unittest.TestCase):
    def test_module_has_no_io_or_network(self):
        source = inspect.getsource(validate)
        for banned in ("urllib", "socket", "subprocess", "open(", "requests"):
            self.assertNotIn(banned, source)


if __name__ == "__main__":
    unittest.main()
