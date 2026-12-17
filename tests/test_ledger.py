import unittest
from dataclasses import FrozenInstanceError

from agent_memory.ledger import (
    FactRecord,
    LedgerView,
    active_constraints,
    adjudicate,
    apply_record,
    key_type,
    replay,
    serialize_active,
    version_chain,
)


def rec(id, key, value, kind, ts, supersedes=None, restore=None, entries=("e1",)):
    return FactRecord(
        id=id,
        key=key,
        value=value,
        source_kind=kind,
        source_entry_ids=tuple(entries),
        ts=ts,
        supersedes=supersedes,
        restore=restore,
    )


class ActiveConstraintsTest(unittest.TestCase):
    def test_only_constraint_keys_are_returned(self):
        view = replay(
            [
                rec("c1", "constraint:deps", "禁止新增依赖", "user", 1.0),
                rec("f1", "file:read", "src/a.py", "tool", 2.0),
                rec("d1", "decision:cache", "自建 Map", "llm", 3.0),
            ]
        )
        self.assertEqual(active_constraints(view), ("禁止新增依赖",))


class ReplayTest(unittest.TestCase):
    def test_matches_doc_example(self):
        records = [
            rec("f1", "test:unit.status", "pass", "tool", 1.0),
            rec("f2", "constraint:deps", "禁止新增依赖", "user", 1.0),
            rec("f3", "test:unit.status", "fail", "tool", 4.0, supersedes="f1"),
            rec("f4", "test:unit.status", "pass", "llm", 5.0),
        ]
        view = replay(records)
        self.assertEqual(view.active["test:unit.status"].id, "f3")
        self.assertEqual(view.active["constraint:deps"].id, "f2")
        self.assertEqual([r.id for r in view.contested["test:unit.status"]], ["f4"])
        self.assertEqual([r.id for r in view.active.values()], ["f3", "f2"])

    def test_replay_is_idempotent(self):
        records = [
            rec("f1", "test:unit.status", "pass", "tool", 1.0),
            rec("f2", "test:unit.status", "fail", "tool", 2.0, supersedes="f1"),
        ]
        first = replay(records)
        second = replay(records)
        self.assertEqual(first.active, second.active)
        doubled = replay(records + records)
        self.assertEqual(doubled.active["test:unit.status"].id, "f2")
        self.assertEqual(len(doubled.by_id), 2)

    def test_record_is_immutable(self):
        record = rec("f1", "test:unit.status", "pass", "tool", 1.0)
        with self.assertRaises(FrozenInstanceError):
            record.value = "fail"

    def test_version_chain_walks_supersedes(self):
        view = replay(
            [
                rec("f1", "test:unit.status", "pass", "tool", 1.0),
                rec("f2", "test:unit.status", "fail", "tool", 2.0, supersedes="f1"),
            ]
        )
        self.assertEqual([r.id for r in version_chain(view, "f2")], ["f2", "f1"])

    def test_restore_points_back_without_mutating_history(self):
        view = replay(
            [
                rec("f1", "test:unit.status", "pass", "tool", 1.0),
                rec("f2", "test:unit.status", "fail", "tool", 2.0, supersedes="f1"),
                rec("f3", "test:unit.status", "fail", "tool", 3.0, restore="f1"),
            ]
        )
        self.assertEqual(view.active["test:unit.status"].id, "f1")
        self.assertEqual(len(view.by_id), 3)

    def test_restore_to_unknown_target_is_rejected(self):
        view = LedgerView()
        verdict = apply_record(
            view, rec("f9", "test:unit.status", "fail", "tool", 1.0, restore="missing")
        )
        self.assertEqual(verdict.kind, "reject")
        self.assertNotIn("test:unit.status", view.active)

    def test_serialize_active_contains_ledger_block(self):
        view = replay(
            [
                rec("f1", "test:unit.status", "fail", "tool", 1.0),
                rec("f2", "test:unit.status", "pass", "llm", 2.0),
                rec("f3", "file:modified", "src/user.ts", "tool", 1.0),
            ]
        )
        block = serialize_active(view)
        self.assertTrue(block.startswith("<ledger>"))
        self.assertTrue(block.endswith("</ledger>"))
        self.assertIn("test:unit.status = fail (tool, e1", block)
        self.assertIn("file:modified = src/user.ts", block)
        self.assertIn("[contested]", block)


class AdjudicateTableTest(unittest.TestCase):
    def test_row1_tool_over_tool_is_state_change(self):
        current = rec("a", "test:unit.status", "pass", "tool", 1.0)
        incoming = rec("r", "test:unit.status", "fail", "tool", 2.0)
        self.assertEqual(adjudicate(incoming, current, key_type(incoming.key)).kind, "accept")

    def test_row2_llm_cannot_top_tool_observation(self):
        current = rec("a", "test:unit.status", "fail", "tool", 1.0)
        incoming = rec("r", "test:unit.status", "应该已经修好了", "llm", 2.0)
        self.assertEqual(adjudicate(incoming, current, key_type(incoming.key)).kind, "contested")

    def test_row3_user_explicit_rewrite_of_constraint(self):
        current = rec("a", "constraint:deps", "方案 B", "user", 1.0)
        incoming = rec("r", "constraint:deps", "改用方案 C", "user", 2.0, supersedes="a")
        self.assertEqual(adjudicate(incoming, current, key_type(incoming.key)).kind, "accept")

    def test_row4_llm_cannot_change_user_constraint(self):
        current = rec("a", "constraint:deps", "禁止新依赖", "user", 1.0)
        incoming = rec("r", "constraint:deps", "用户大概同意放宽", "llm", 2.0)
        self.assertEqual(adjudicate(incoming, current, key_type(incoming.key)).kind, "reject")

    def test_row5_tool_contradicting_constraint_is_contested(self):
        current = rec("a", "constraint:deps", "禁止新依赖", "user", 1.0)
        incoming = rec("r", "constraint:deps", "检测到新增了依赖", "tool", 2.0)
        self.assertEqual(adjudicate(incoming, current, key_type(incoming.key)).kind, "contested")

    def test_constraint_conflict_without_explicit_supersede_is_contested(self):
        current = rec("a", "constraint:deps", "禁止新依赖", "user", 1.0)
        incoming = rec("r", "constraint:deps", "允许新增依赖", "user", 2.0)
        self.assertEqual(adjudicate(incoming, current, key_type(incoming.key)).kind, "contested")

    def test_same_rank_same_timestamp_conflict_is_contested(self):
        current = rec("a", "test:unit.status", "pass", "tool", 1.0)
        incoming = rec("r", "test:unit.status", "fail", "tool", 1.0)
        self.assertEqual(adjudicate(incoming, current, key_type(incoming.key)).kind, "contested")

    def test_older_timestamp_does_not_top_current(self):
        current = rec("a", "test:unit.status", "fail", "tool", 5.0)
        incoming = rec("r", "test:unit.status", "pass", "tool", 1.0)
        self.assertEqual(adjudicate(incoming, current, key_type(incoming.key)).kind, "contested")

    def test_repeat_assertion_does_not_downgrade_source(self):
        current = rec("a", "test:unit.status", "pass", "tool", 1.0)
        incoming = rec("r", "test:unit.status", "pass", "llm", 2.0)
        self.assertEqual(adjudicate(incoming, current, key_type(incoming.key)).kind, "reject")

    def test_missing_source_entry_ids_is_rejected(self):
        incoming = rec("r", "test:unit.status", "pass", "llm", 1.0, entries=())
        self.assertEqual(adjudicate(incoming, None, key_type(incoming.key)).kind, "reject")

    def test_unknown_source_kind_is_rejected(self):
        incoming = rec("r", "test:unit.status", "pass", "hearsay", 1.0)
        self.assertEqual(adjudicate(incoming, None, key_type(incoming.key)).kind, "reject")


class MultiValueKeyTest(unittest.TestCase):
    def test_same_file_twice_is_deduped(self):
        view = LedgerView()
        first = apply_record(view, rec("r1", "file:modified", "src/a.ts", "tool", 1.0))
        second = apply_record(view, rec("r2", "file:modified", "src/a.ts", "tool", 2.0))
        self.assertEqual(first.kind, "accept")
        self.assertEqual(second.kind, "reject")
        self.assertEqual(len(view.active_multi["file:modified"]), 1)

    def test_distinct_values_coexist(self):
        view = LedgerView()
        apply_record(view, rec("r1", "file:modified", "src/a.ts", "tool", 1.0))
        apply_record(view, rec("r2", "file:modified", "src/b.ts", "tool", 2.0))
        self.assertEqual(len(view.active_multi["file:modified"]), 2)

    def test_llm_cannot_write_multi_value_key(self):
        view = LedgerView()
        verdict = apply_record(view, rec("r1", "file:modified", "src/a.ts", "llm", 1.0))
        self.assertEqual(verdict.kind, "reject")
        self.assertNotIn("file:modified", view.active_multi)

    def test_failed_commands_accumulate_without_version_chain(self):
        view = LedgerView()
        apply_record(view, rec("r1", "cmd:failed", "pytest -q", "tool", 1.0))
        apply_record(view, rec("r2", "cmd:failed", "npm test", "tool", 2.0))
        self.assertEqual(len(view.active_multi["cmd:failed"]), 2)

    def test_dependency_manifest_is_multi_value_and_deduped(self):
        view = LedgerView()
        first = apply_record(
            view, rec("r1", "deps:modified", "package.json", "tool", 1.0)
        )
        second = apply_record(
            view, rec("r2", "deps:modified", "package.json", "tool", 2.0)
        )
        self.assertEqual(first.kind, "accept")
        self.assertEqual(second.kind, "reject")
        self.assertEqual(len(view.active_multi["deps:modified"]), 1)


if __name__ == "__main__":
    unittest.main()
