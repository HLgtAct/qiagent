import inspect
import unittest

from agent_memory import extract
from agent_memory.extract import ToolResult, extract_from_tool_result, extract_user_facts
from agent_memory.ledger import apply_record, replay


class ToolExtractionTest(unittest.TestCase):
    def test_read_write_edit(self):
        read = extract_from_tool_result(
            "read", {"path": "src/user.ts"}, ToolResult("content"), "e1", ts=1.0
        )
        self.assertEqual([(r.key, r.value) for r in read], [("file:read", "src/user.ts")])
        write = extract_from_tool_result(
            "write", {"path": "src/user.ts"}, ToolResult("ok"), "e2", ts=2.0
        )
        self.assertEqual([(r.key, r.value) for r in write], [("file:modified", "src/user.ts")])
        edit = extract_from_tool_result(
            "edit", {"path": "src/user.ts"}, ToolResult("ok"), "e3", ts=3.0
        )
        self.assertEqual([(r.key, r.value) for r in edit], [("file:modified", "src/user.ts")])

    def test_windows_path_is_normalized(self):
        records = extract_from_tool_result(
            "read", {"path": "src\\user.ts"}, ToolResult("x"), "e1", ts=1.0
        )
        self.assertEqual(records[0].value, "src/user.ts")

    def test_bash_exit_code_and_test_status(self):
        records = extract_from_tool_result(
            "bash", {"command": "pytest -q"}, ToolResult("1 failed", exit_code=1), "e9", ts=1.0
        )
        keys = {r.key: r.value for r in records}
        status = [r for r in records if r.key.startswith("test:")]
        self.assertEqual([r.value for r in status], ["fail"])
        self.assertTrue(status[0].key.endswith(".status"))
        self.assertEqual(keys["cmd:failed"], "pytest -q")
        self.assertEqual(len([r for r in records if r.key.endswith(".exit")]), 1)

    def test_passing_test_command(self):
        records = extract_from_tool_result(
            "bash", {"command": "npm test"}, ToolResult("ok", exit_code=0), "e9", ts=1.0
        )
        keys = {r.key: r.value for r in records}
        self.assertEqual([r.value for r in records if r.key.startswith("test:")], ["pass"])
        self.assertNotIn("cmd:failed", keys)

    def test_subset_pass_does_not_override_full_suite_failure(self):
        view = replay([])
        full = extract_from_tool_result(
            "bash", {"command": "pytest"}, ToolResult("3 failed", exit_code=1), "e1", ts=1.0
        )
        subset = extract_from_tool_result(
            "bash", {"command": "pytest tests/test_a.py"}, ToolResult("ok", exit_code=0), "e2", ts=2.0
        )
        for record in full + subset:
            apply_record(view, record)
        statuses = sorted(
            record.value for key, record in view.active.items() if key.startswith("test:")
        )
        self.assertEqual(statuses, ["fail", "pass"])

    def test_non_test_command_has_no_test_status(self):
        records = extract_from_tool_result(
            "bash", {"command": "ls -la"}, ToolResult("x", exit_code=0), "e9", ts=1.0
        )
        self.assertFalse(any(r.key.startswith("test:") for r in records))

    def test_bash_without_exit_code_yields_nothing(self):
        records = extract_from_tool_result(
            "bash", {"command": "pytest"}, ToolResult("no code"), "e9", ts=1.0
        )
        self.assertEqual(records, [])

    def test_unknown_tool_yields_nothing(self):
        records = extract_from_tool_result(
            "session_recall", {"query": "x"}, ToolResult("hit"), "e9", ts=1.0
        )
        self.assertEqual(records, [])

    def test_failed_file_ops_do_not_enter_ledger(self):
        for name in ("read", "write", "edit"):
            records = extract_from_tool_result(
                name,
                {"path": "src/user.ts"},
                ToolResult("permission denied", is_error=True),
                "e1",
                ts=1.0,
            )
            self.assertEqual(records, [], name)

    def test_dependency_manifest_change_is_recorded(self):
        records = extract_from_tool_result(
            "write",
            {"path": "app\\pyproject.toml"},
            ToolResult("ok"),
            "e5",
            ts=1.0,
        )
        pairs = {(record.key, record.value) for record in records}
        self.assertIn(("file:modified", "app/pyproject.toml"), pairs)
        self.assertIn(("deps:modified", "app/pyproject.toml"), pairs)

    def test_non_manifest_write_has_no_deps_fact(self):
        records = extract_from_tool_result(
            "edit", {"path": "src/app.ts"}, ToolResult("ok"), "e6", ts=1.0
        )
        self.assertNotIn("deps:modified", {record.key for record in records})

    def test_records_carry_entry_id_and_tool_source(self):
        records = extract_from_tool_result(
            "read", {"path": "a.ts"}, ToolResult("x"), "e42", ts=1.0
        )
        self.assertEqual(records[0].source_kind, "tool")
        self.assertEqual(records[0].source_entry_ids, ("e42",))


class UserExtractionTest(unittest.TestCase):
    def test_first_message_records_goal_and_constraint(self):
        records = extract_user_facts(
            "给 user 模块加缓存，禁止新增依赖", "e1", ts=1.0, is_first=True
        )
        keys = {r.key: r.value for r in records}
        self.assertEqual(keys["task:goal"], "给 user 模块加缓存，禁止新增依赖")
        self.assertEqual(keys["constraint:deps"], "禁止新增依赖")
        self.assertTrue(all(r.source_kind == "user" for r in records))

    def test_later_message_has_no_goal(self):
        records = extract_user_facts("必须兼容 Java 8", "e2", ts=1.0)
        self.assertEqual([r.key for r in records], ["constraint:compat"])

    def test_plain_text_yields_nothing(self):
        self.assertEqual(extract_user_facts("帮我看看这个函数", "e3", ts=1.0), [])

    def test_empty_text_yields_nothing(self):
        self.assertEqual(extract_user_facts("   ", "e4", ts=1.0, is_first=True), [])

    def test_unmatched_constraint_topic_gets_unique_slot(self):
        first = extract_user_facts("不要动部署脚本", "e5", ts=1.0)
        second = extract_user_facts("不要动发布流程", "e6", ts=2.0)
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)
        self.assertNotEqual(first[0].key, second[0].key)

    def test_update_cue_supersedes_active_constraint(self):
        first = extract_user_facts("禁止新增依赖", "e1", ts=1.0)
        view = replay([])
        self.assertEqual(apply_record(view, first[0]).kind, "accept")

        updated = extract_user_facts(
            "现在允许新增依赖", "e2", ts=2.0, active=view.active
        )
        self.assertEqual(len(updated), 1)
        self.assertEqual(updated[0].key, "constraint:deps")
        self.assertEqual(updated[0].supersedes, first[0].id)
        self.assertEqual(apply_record(view, updated[0]).kind, "accept")
        self.assertEqual(
            view.active["constraint:deps"].value, "现在允许新增依赖"
        )

    def test_update_cue_without_active_creates_constraint(self):
        records = extract_user_facts("改为兼容 Java 11", "e3", ts=3.0)
        self.assertEqual([record.key for record in records], ["constraint:compat"])
        self.assertIsNone(records[0].supersedes)

    def test_update_cue_without_topic_is_ignored(self):
        self.assertEqual(extract_user_facts("现在允许我看看", "e4", ts=4.0), [])


class PurityTest(unittest.TestCase):
    def test_module_has_no_io_or_network(self):
        source = inspect.getsource(extract)
        for banned in ("urllib", "socket", "subprocess", "open(", "requests"):
            self.assertNotIn(banned, source)


if __name__ == "__main__":
    unittest.main()
