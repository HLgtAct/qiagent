import inspect
import json
import unittest

from agent_memory import extract
from agent_memory.extract import LLMConstraintExtractor, ToolResult, extract_from_tool_result, extract_user_facts
from agent_memory.ledger import apply_record, replay
from agent_memory.provider import FauxProvider, Response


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


class LLMConstraintExtractionTest(unittest.TestCase):
    def claim(self, value, **overrides):
        return {
            "key": "constraint:deps", "value": value,
            "source_entry_ids": ["e2"], "spans": [value], **overrides,
        }

    def extractor(self, claims):
        return LLMConstraintExtractor(FauxProvider([json.dumps(claims, ensure_ascii=False)]))

    def test_keeps_complete_quote_without_keyword_or_comma_split(self):
        text = "依赖列表保持原样，新增功能用标准库实现"
        extractor = self.extractor([self.claim(text)])
        records = extractor(text, "e2", ts=2.0, is_first=True)
        self.assertEqual([r.key for r in records], ["task:goal", "constraint:deps"])
        self.assertEqual(records[1].value, text)
        self.assertEqual(records[1].source_kind, "user")
        self.assertEqual(records[1].source_entry_ids, ("e2",))
        self.assertEqual(records[1].ts, 2.0)

    def test_rejects_paraphrase_even_with_genuine_span(self):
        text = "不要新增依赖"
        extractor = self.extractor([self.claim("允许新增依赖", spans=[text])])
        self.assertEqual(extractor(text, "e2"), [])
        self.assertEqual(extractor.rejected_claims, 1)

    def test_rejects_clipped_negation_and_condition(self):
        for text, value in (
            ("不允许新增依赖", "允许新增依赖"),
            ("不要 新增依赖", "新增依赖"),
            ("如果测试失败，不要改配置", "不要改配置"),
        ):
            with self.subTest(text=text):
                extractor = self.extractor([self.claim(value)])
                self.assertEqual(extractor(text, "e2"), [])
                self.assertEqual(extractor.rejected_claims, 1)

    def test_rejects_plain_request_claiming_to_remove_constraint(self):
        first = extract_user_facts("禁止新增依赖", "e1")[0]
        text = "安装 requests"
        extractor = self.extractor([self.claim(text, supersedes=first.id, update_span=text)])
        self.assertEqual(extractor(text, "e2", active=replay([first]).active), [])

    def test_rejects_update_cue_clipped_from_negated_sentence(self):
        first = extract_user_facts("禁止新增依赖", "e1")[0]
        text = "不要取消依赖禁令"
        extractor = self.extractor([self.claim(text, supersedes=first.id, update_span="取消依赖禁令")])
        self.assertEqual(extractor(text, "e2", active=replay([first]).active), [])

    def test_rejects_invalid_keys_sources_and_spans(self):
        text = "依赖列表保持原样"
        for overrides in (
            {"key": "file:modified"}, {"key": "constraint:"},
            {"source_entry_ids": ["other"]}, {"source_entry_ids": "e2"},
            {"spans": []}, {"spans": [text, "编造引用"]}, {"spans": "原文"},
        ):
            with self.subTest(overrides=overrides):
                extractor = self.extractor([self.claim(text, **overrides)])
                self.assertEqual(extractor(text, "e2"), [])

    def test_explicit_update_reuses_key_and_current_version(self):
        first = extract_user_facts("禁止新增依赖", "e1", ts=1.0)[0]
        view = replay([first])
        text = "现在允许新增依赖"
        extractor = self.extractor([self.claim(text, supersedes=first.id, update_span="现在允许")])
        records = extractor(text, "e2", ts=2.0, active=view.active)
        self.assertEqual(records[0].supersedes, first.id)
        self.assertEqual(apply_record(view, records[0]).kind, "accept")
        self.assertEqual(view.active[first.key].value, text)
        payload = json.loads(extractor.provider.calls[0]["messages"][1]["content"])
        self.assertEqual(payload["active_constraints"][0]["id"], first.id)

    def test_conflict_without_explicit_update_remains_contested(self):
        first = extract_user_facts("禁止新增依赖", "e1", ts=1.0)[0]
        view = replay([first])
        text = "安装新的依赖"
        records = self.extractor([self.claim(text)])(text, "e2", active=view.active)
        self.assertEqual(apply_record(view, records[0]).kind, "contested")
        self.assertEqual(view.active[first.key], first)

    def test_rejects_wrong_or_unquoted_update_target(self):
        first = extract_user_facts("禁止新增依赖", "e1")[0]
        view = replay([first])
        text = "现在允许新增依赖"
        for overrides in (
            {"supersedes": "wrong", "update_span": "现在允许"},
            {"supersedes": first.id},
            {"supersedes": first.id, "update_span": "不在原文"},
        ):
            with self.subTest(overrides=overrides):
                self.assertEqual(self.extractor([self.claim(text, **overrides)])(
                    text, "e2", active=view.active,
                ), [])

    def test_no_constraint_or_empty_text(self):
        extractor = self.extractor([])
        self.assertEqual(extractor("看看函数", "e2"), [])
        self.assertIsNone(extractor.last_error)
        self.assertEqual(extractor(" ", "e2"), [])
        self.assertEqual(len(extractor.provider.calls), 1)

    def test_invalid_response_keeps_goal_without_inventing_constraints(self):
        for response in ("not JSON", "{}", Response("", {}, error="offline"), RuntimeError("offline")):
            with self.subTest(response=response):
                extractor = LLMConstraintExtractor(FauxProvider([response]))
                records = extractor("必须不改依赖", "e2", is_first=True)
                self.assertEqual([r.key for r in records], ["task:goal"])
                self.assertIsNotNone(extractor.last_error)

    def test_accepts_json_fence_and_sentence_ending(self):
        text = "不要新增依赖。"
        value = "不要新增依赖"
        raw = "```json\n" + json.dumps([self.claim(value)], ensure_ascii=False) + "\n```"
        extractor = LLMConstraintExtractor(FauxProvider([raw]))
        self.assertEqual(extractor(text, "e2")[0].value, value)
        self.assertIsNone(extractor.last_error)

    def test_skips_bad_items_and_deduplicates_valid_claims(self):
        text = "依赖列表保持原样"
        extractor = self.extractor([None, self.claim(text), self.claim(text)])
        records = extractor(text, "e2")
        self.assertEqual(len(records), 1)
        self.assertEqual(extractor.rejected_claims, 1)


class PurityTest(unittest.TestCase):
    def test_module_has_no_io_or_network(self):
        source = inspect.getsource(extract)
        for banned in ("urllib", "socket", "subprocess", "open(", "requests"):
            self.assertNotIn(banned, source)


if __name__ == "__main__":
    unittest.main()
