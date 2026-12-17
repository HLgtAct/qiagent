import json
import os
import tempfile
import unittest

from agent_memory.compaction import (
    CompactionError,
    CompactionSettings,
    _is_tool_result,
    compact,
    context_tokens,
    find_cut_point,
    microcompact_items,
    plan_cut,
)
from agent_memory.extract import ToolResult, extract_from_tool_result, extract_user_facts
from agent_memory.ledger import apply_record, fact_to_dict, replay, serialize_active
from agent_memory.provider import FauxProvider, Response, estimate_tokens
from agent_memory.session import ContextItem, SessionStore

SETTINGS = CompactionSettings(
    context_window=400,
    reserve_tokens=50,
    keep_recent_tokens=100,
    enable_llm_claims=False,
)
NARRATIVE = "## Goal\n给 user 模块加缓存\n## Progress\n已实现内存缓存\n## Next Steps\n1. 补过期逻辑\n## Key Decisions\n自建 Map 缓存"


def _round(store, name, args, content, exit_code=None):
    call_id = f"c{len(store.branch())}"
    store.append(
        "message",
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ],
        },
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


def _record(view, store, records):
    for record in records:
        verdict = apply_record(view, record)
        if verdict.kind in ("accept", "contested"):
            store.append("fact", fact_to_dict(record))


def _long_session(store, rounds=6, filler=400, task="给 user 模块加缓存，禁止新增依赖"):
    view = replay([])
    user_entry = store.append("message", {"role": "user", "content": task})
    _record(view, store, extract_user_facts(task, user_entry, ts=store.now(), is_first=True))
    for index in range(rounds):
        entry_id = _round(
            store, "read", {"path": f"src/f{index}.ts"}, "x" * filler
        )
        _record(
            view,
            store,
            extract_from_tool_result(
                "read", {"path": f"src/f{index}.ts"}, ToolResult("x" * filler), entry_id, ts=store.now()
            ),
        )
    return view


class CompactionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "session.jsonl")
        self.store = SessionStore(self.path)

    def test_below_watermark_returns_none(self):
        store = self.store
        store.append("message", {"role": "user", "content": "短任务"})
        view = replay(store.fact_records())
        self.assertIsNone(compact(store, view, FauxProvider([NARRATIVE]), SETTINGS))

    def test_compaction_injects_ledger_matching_active_view(self):
        view = _long_session(self.store)
        result = compact(self.store, view, FauxProvider([NARRATIVE]), SETTINGS)
        self.assertIsNotNone(result)
        self.assertIn(serialize_active(view), result.summary)
        self.assertIn("<ledger>", result.summary)
        self.assertEqual(self.store.build_context()[0]["content"], result.summary)
        self.assertLess(result.tokens_after, result.tokens_before)

    def test_kept_region_starts_at_first_kept_entry(self):
        view = _long_session(self.store)
        result = compact(self.store, view, FauxProvider([NARRATIVE]), SETTINGS)
        context = self.store.build_context()
        kept_ids = [item.entry_id for item in self.store.context_items() if item.kind == "message"]
        self.assertEqual(kept_ids[0], result.first_kept_entry_id)
        self.assertEqual(len(context), 1 + len(kept_ids))

    def test_previous_narrative_is_carried_without_old_ledger(self):
        view = _long_session(self.store)
        state = {"n": 0}

        def responder(messages):
            state["n"] += 1
            return "OLD-SUMMARY-MARKER" if state["n"] == 1 else "NEW-NARRATIVE"

        provider = FauxProvider(responder)
        first = compact(self.store, view, provider, SETTINGS)
        self.assertIsNotNone(first)
        _long_session(self.store, rounds=6)
        second = compact(self.store, view, provider, SETTINGS)
        self.assertIsNotNone(second)
        user_input = provider.calls[-1]["messages"][1]["content"]
        self.assertIn("<previous_summary>\nOLD-SUMMARY-MARKER\n</previous_summary>", user_input)
        self.assertNotIn("<ledger>", user_input)
        self.assertIn("NEW-NARRATIVE", second.summary)

    def test_first_compaction_has_no_previous_summary(self):
        view = _long_session(self.store)
        provider = FauxProvider([NARRATIVE])
        compact(self.store, view, provider, SETTINGS)
        self.assertNotIn("<previous_summary>", provider.calls[0]["messages"][1]["content"])

    def test_provider_failure_leaves_no_compaction_entry(self):
        view = _long_session(self.store)
        provider = FauxProvider([Response("", {}, error="boom"), Response("", {}, error="boom")])
        with self.assertRaises(CompactionError):
            compact(self.store, view, provider, SETTINGS)
        self.assertEqual([e.type for e in self.store.branch() if e.type == "compaction"], [])
        self.assertEqual(self.store.context_items()[0].kind, "message")

    def test_provider_failure_is_retried_once(self):
        view = _long_session(self.store)
        provider = FauxProvider([Response("", {}, error="boom"), NARRATIVE])
        result = compact(self.store, view, provider, SETTINGS)
        self.assertIsNotNone(result)
        self.assertEqual(len(provider.calls), 2)

    def test_claims_are_validated_before_entering_ledger(self):
        task = "给 user 模块加缓存，禁止新增依赖，鉴权用 JWT"
        view = _long_session(self.store, task=task)
        user_entry = self.store.branch()[0].id
        claims = json.dumps(
            [
                {
                    "key": "decision:auth",
                    "value": "JWT",
                    "source_entry_ids": [user_entry],
                    "spans": ["JWT"],
                },
                {
                    "key": "decision:auth",
                    "value": "RS256",
                    "source_entry_ids": [user_entry],
                    "spans": ["RS256"],
                },
            ],
            ensure_ascii=False,
        )
        settings = CompactionSettings(
            context_window=400,
            reserve_tokens=50,
            keep_recent_tokens=100,
            enable_llm_claims=True,
        )
        result = compact(self.store, view, FauxProvider([NARRATIVE, claims]), settings)
        self.assertEqual(result.claims_accepted, 1)
        self.assertEqual(result.claims_rejected, 1)
        self.assertEqual(view.active["decision:auth"].value, "JWT")
        self.assertEqual(view.active["decision:auth"].source_kind, "llm")
        llm_facts = [
            entry for entry in self.store.branch() if entry.type == "fact" and entry.data.get("source_kind") == "llm"
        ]
        self.assertEqual(len(llm_facts), 1)

    def test_claims_failure_does_not_abort_compaction(self):
        view = _long_session(self.store)
        settings = CompactionSettings(
            context_window=400,
            reserve_tokens=50,
            keep_recent_tokens=100,
            enable_llm_claims=True,
        )
        provider = FauxProvider(
            [NARRATIVE, Response("", {}, error="boom"), Response("", {}, error="boom")]
        )
        result = compact(self.store, view, provider, settings)
        self.assertIsNotNone(result)
        self.assertEqual(result.claims_accepted, 0)


class TokenEstimateTest(unittest.TestCase):
    def test_chinese_counts_one_token_per_char(self):
        self.assertEqual(estimate_tokens("给模块加缓存"), 6)

    def test_ascii_keeps_quarter_ratio(self):
        self.assertEqual(estimate_tokens("x" * 400), 100)

    def test_mixed_text_sums_both_parts(self):
        self.assertEqual(estimate_tokens("缓存" + "a" * 8), 4)


class CutPointTest(unittest.TestCase):
    def items(self):
        out = []
        for index in range(5):
            out.append(
                ContextItem(
                    f"a{index}",
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"c{index}",
                                "type": "function",
                                "function": {"name": "read", "arguments": "{}"},
                            }
                        ],
                    },
                )
            )
            out.append(
                ContextItem(f"t{index}", {"role": "tool", "tool_call_id": f"c{index}", "content": "y" * 200})
            )
        return out

    def test_cut_point_never_lands_on_tool_result(self):
        items = self.items()
        for keep in (1, 10, 50, 100, 200, 500, 1000):
            cut = find_cut_point(items, keep)
            if cut < len(items):
                self.assertFalse(_is_tool_result(items[cut].message), f"keep={keep}")

    def test_cut_point_keeps_at_least_one_group(self):
        items = self.items()
        cut = find_cut_point(items, 10_000)
        self.assertLess(cut, len(items))
        self.assertEqual(items[cut].message["role"], "assistant")

    def test_split_turn_prefix_is_separated(self):
        items = [
            ContextItem("u0", {"role": "user", "content": "第一轮"}),
            ContextItem("a0", {"role": "assistant", "content": "x" * 400}),
            ContextItem("u1", {"role": "user", "content": "第二轮"}),
            ContextItem("a1", {"role": "assistant", "content": "y" * 400}),
        ]
        plan = plan_cut(items, 100)
        self.assertEqual(plan.kept_start, 3)
        self.assertEqual(plan.split_start, 2)
        self.assertEqual(plan.main_end, 2)


class MicrocompactTest(unittest.TestCase):
    def test_stale_tool_results_replaced_recent_groups_kept(self):
        items = []
        for index in range(6):
            items.append(
                ContextItem(
                    f"a{index}",
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"c{index}",
                                "type": "function",
                                "function": {"name": "read", "arguments": "{}"},
                            }
                        ],
                    },
                )
            )
            items.append(
                ContextItem(
                    f"t{index}",
                    {"role": "tool", "tool_call_id": f"c{index}", "content": "z" * 2000},
                )
            )
        settings = CompactionSettings(micro_keep_groups=2, micro_min_chars=100)
        out, replaced = microcompact_items(items, settings)
        self.assertEqual(replaced, 4)
        self.assertEqual([item.entry_id for item in out], [item.entry_id for item in items])
        self.assertIn("已清理", out[1].message["content"])
        self.assertIn("entry=t0", out[1].message["content"])
        self.assertEqual(out[-1].message["content"], "z" * 2000)
        self.assertEqual(out[-2].message["tool_calls"], items[-2].message["tool_calls"])

    def test_small_tool_results_are_left_alone(self):
        items = [
            ContextItem("a0", {"role": "assistant", "content": "", "tool_calls": [{"id": "c0"}]}),
            ContextItem("t0", {"role": "tool", "tool_call_id": "c0", "content": "short"}),
        ]
        out, replaced = microcompact_items(items, CompactionSettings(micro_min_chars=100))
        self.assertEqual(replaced, 0)
        self.assertEqual(out, items)

    def test_microcompact_shrinks_context_without_llm(self):
        items = [
            ContextItem("a0", {"role": "assistant", "content": "", "tool_calls": [{"id": "c0"}]}),
            ContextItem("t0", {"role": "tool", "tool_call_id": "c0", "content": "z" * 4000}),
        ]
        before = context_tokens([item.message for item in items])
        out, replaced = microcompact_items(items, CompactionSettings(micro_min_chars=100))
        after = context_tokens([item.message for item in out])
        self.assertEqual(replaced, 1)
        self.assertLess(after, before)


if __name__ == "__main__":
    unittest.main()
