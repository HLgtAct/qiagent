import json
import unittest

from agent_memory.ledger import FactRecord, replay, serialize_active
from agent_memory.probe import build_questions, entry_text, run_probe, split_summary
from agent_memory.provider import FauxProvider
from agent_memory.session import Entry


def region():
    entries = []

    def add(id, role, content, tool_calls=None, tool_call_id=None, exit_code=None):
        data = {"role": role, "content": content}
        if tool_calls:
            data["tool_calls"] = tool_calls
        if tool_call_id:
            data["tool_call_id"] = tool_call_id
        if exit_code is not None:
            data["exit_code"] = exit_code
        entries.append(Entry(id, None, 1.0, "message", data))

    add("e1", "user", "给 user 模块加缓存，禁止新增依赖")
    add(
        "e2",
        "assistant",
        "",
        tool_calls=[
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "edit", "arguments": json.dumps({"path": "src/user.ts"})},
            }
        ],
    )
    add("e3", "tool", "edited src/user.ts", tool_call_id="c1")
    add(
        "e4",
        "assistant",
        "",
        tool_calls=[
            {
                "id": "c2",
                "type": "function",
                "function": {"name": "bash", "arguments": json.dumps({"command": "pytest -q"})},
            }
        ],
    )
    add(
        "e5",
        "tool",
        "AssertionError: expected 3 to equal 13\n1 failed",
        tool_call_id="c2",
        exit_code=1,
    )
    return entries


ARCHIVE = "\n".join(entry_text(entry) for entry in region())
GOOD_SUMMARY = (
    "## Goal\n给 user 模块加缓存\n## Progress\n修改 src/user.ts 后 pytest -q 失败\n## Next Steps\n补过期逻辑"
)
NO_LIST_SUMMARY = "## Goal\n给 user 模块加缓存\n## Progress\n已实现缓存\n## Next Steps\n补过期逻辑"
FABRICATED_SUMMARY = "## Goal\n给 user 模块加缓存\n## Progress\n修改了 src/ghost.ts 并跑通 npm test"


def probe(summary):
    questions = build_questions(region())
    return run_probe(questions, summary, FauxProvider(lambda messages: summary), ARCHIVE)


def ledger_block():
    records = [
        FactRecord("f1", "file:modified", "src/user.ts", "tool", ("e2",), 1.0),
        FactRecord("f2", "cmd:failed", "pytest -q", "tool", ("e4",), 1.0),
    ]
    return serialize_active(replay(records))


class ProbeTest(unittest.TestCase):
    def test_question_set_is_deterministic(self):
        first = build_questions(region())
        second = build_questions(region())
        self.assertEqual([q.id for q in first], [q.id for q in second])
        self.assertEqual([q.expected for q in first], [q.expected for q in second])
        self.assertEqual([q.question for q in first], [q.question for q in second])

    def test_questions_cover_four_templates(self):
        questions = build_questions(region())
        self.assertEqual(
            [q.template_id for q in questions],
            ["files-modified-v1", "failed-commands-v1", "error-snippets-v1", "user-goal-v1"],
        )

    def test_expected_answers_come_from_raw_entries(self):
        questions = {q.template_id: q.expected for q in build_questions(region())}
        self.assertEqual(questions["files-modified-v1"], ("src/user.ts",))
        self.assertEqual(questions["failed-commands-v1"], ("pytest -q",))
        self.assertIn("assertionerror", questions["error-snippets-v1"])

    def test_summary_missing_file_list_lowers_recall(self):
        good = probe(GOOD_SUMMARY)
        bad = probe(NO_LIST_SUMMARY)
        self.assertGreater(good.recall, bad.recall)

    def test_fabricated_summary_raises_hallucination_rate(self):
        good = probe(GOOD_SUMMARY)
        fabricated = probe(FABRICATED_SUMMARY)
        self.assertEqual(good.hallucination_rate, 0.0)
        self.assertGreater(fabricated.hallucination_rate, 0.0)

    def test_abstention_is_excluded_from_hallucination_denominator(self):
        report = probe("(unknown)")
        self.assertEqual(report.answered, 0)
        self.assertEqual(report.hallucination_rate, 0.0)
        self.assertEqual(report.hits, 0)
        self.assertEqual(report.total, 4)

    def test_weak_templates_are_counted_separately(self):
        report = probe(GOOD_SUMMARY)
        self.assertEqual(report.total, 4)
        self.assertEqual(report.weak_total, 2)
        self.assertLessEqual(report.weak_hits, report.weak_total)

    def test_split_summary_separates_narrative_from_ledger(self):
        narrative, block = split_summary(NO_LIST_SUMMARY + "\n\n" + ledger_block())
        self.assertEqual(narrative, NO_LIST_SUMMARY)
        self.assertTrue(block.startswith("<ledger>"))
        self.assertTrue(block.endswith("</ledger>"))

    def test_split_summary_without_ledger_returns_empty_block(self):
        narrative, block = split_summary(NO_LIST_SUMMARY)
        self.assertEqual(narrative, NO_LIST_SUMMARY)
        self.assertEqual(block, "")

    def test_ledger_block_lifts_recall_over_narrative_only_baseline(self):
        full = NO_LIST_SUMMARY + "\n\n" + ledger_block()
        narrative, _ = split_summary(full)
        with_ledger = probe(full)
        baseline = probe(narrative)
        self.assertGreater(with_ledger.recall, baseline.recall)
        self.assertEqual(baseline.hallucination_rate, 0.0)
        self.assertEqual(with_ledger.hallucination_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
