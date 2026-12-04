import json
import os
import tempfile
import unittest

from agent_memory.ledger import FactRecord, fact_to_dict, replay
from agent_memory.session import SessionStore


def counter_ids():
    state = {"n": 0}

    def factory():
        state["n"] += 1
        return f"id{state['n']:03d}"

    return factory


def ticking_clock():
    state = {"t": 0.0}

    def clock():
        state["t"] += 1.0
        return state["t"]

    return clock


def fact(id, key, value, kind="tool", ts=1.0):
    return FactRecord(
        id=id,
        key=key,
        value=value,
        source_kind=kind,
        source_entry_ids=("e1",),
        ts=ts,
    )


class SessionStoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "session.jsonl")

    def store(self):
        return SessionStore(self.path, id_factory=counter_ids(), clock=ticking_clock())

    def test_append_and_load_roundtrip(self):
        store = self.store()
        store.append("message", {"role": "user", "content": "任务"})
        store.append("fact", fact_to_dict(fact("f1", "test:unit.status", "pass")))
        reloaded = SessionStore(self.path)
        reloaded.load(self.path)
        self.assertEqual([e.id for e in reloaded.branch()], [e.id for e in store.branch()])
        self.assertEqual(
            [r.id for r in reloaded.fact_records()], [r.id for r in store.fact_records()]
        )

    def test_header_written_once(self):
        store = self.store()
        store.append("message", {"role": "user", "content": "a"})
        store.append("message", {"role": "assistant", "content": "b"})
        with open(self.path, "r", encoding="utf-8") as fh:
            lines = [json.loads(line) for line in fh if line.strip()]
        self.assertEqual(lines[0]["type"], "session")
        self.assertEqual(sum(1 for line in lines if line.get("type") == "session"), 1)

    def test_bad_line_is_skipped(self):
        store = self.store()
        store.append("message", {"role": "user", "content": "a"})
        store.append("message", {"role": "assistant", "content": "b"})
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write("{ not json\n")
        reloaded = SessionStore(self.path)
        reloaded.load(self.path)
        self.assertEqual(len(reloaded.branch()), 2)

    def test_illegal_header_raises(self):
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"type": "not-a-session"}) + "\n")
        with self.assertRaises(ValueError):
            SessionStore(self.path).load(self.path)

    def test_empty_file_raises(self):
        open(self.path, "w", encoding="utf-8").close()
        with self.assertRaises(ValueError):
            SessionStore(self.path).load(self.path)

    def test_build_context_excludes_fact_entries(self):
        store = self.store()
        store.append("message", {"role": "user", "content": "任务"})
        store.append("fact", fact_to_dict(fact("f1", "test:unit.status", "pass")))
        store.append("message", {"role": "assistant", "content": "好的"})
        context = store.build_context()
        self.assertEqual([m["role"] for m in context], ["user", "assistant"])

    def test_compaction_entry_slices_context(self):
        store = self.store()
        store.append("message", {"role": "user", "content": "m1"})
        store.append("message", {"role": "assistant", "content": "m2"})
        kept_id = store.append("message", {"role": "user", "content": "m3"})
        store.append(
            "compaction",
            {"summary": "SUMMARY", "first_kept_entry_id": kept_id, "tokens_before": 10},
        )
        context = store.build_context()
        self.assertEqual(context[0], {"role": "user", "content": "SUMMARY"})
        self.assertEqual([m["content"] for m in context[1:]], ["m3"])

    def test_fork_returns_ledger_to_that_node(self):
        store = self.store()
        store.append("message", {"role": "user", "content": "任务"})
        first = store.append("fact", fact_to_dict(fact("f1", "test:unit.status", "pass", ts=1.0)))
        store.append("fact", fact_to_dict(fact("f2", "test:unit.status", "fail", ts=2.0)))
        self.assertEqual(replay(store.fact_records()).active["test:unit.status"].value, "fail")
        store.fork(first)
        self.assertEqual(replay(store.fact_records()).active["test:unit.status"].value, "pass")

    def test_append_after_fork_uses_forked_parent(self):
        store = self.store()
        store.append("message", {"role": "user", "content": "m1"})
        second = store.append("message", {"role": "assistant", "content": "m2"})
        store.append("message", {"role": "user", "content": "m3"})
        store.fork(second)
        new_id = store.append("message", {"role": "user", "content": "m4"})
        branch = {entry.id: entry for entry in store.branch()}
        self.assertEqual(branch[new_id].parent_id, second)
        self.assertNotIn("m3", [entry.data.get("content") for entry in store.branch()])

    def test_fork_unknown_entry_raises(self):
        store = self.store()
        store.append("message", {"role": "user", "content": "m1"})
        with self.assertRaises(KeyError):
            store.fork("nope")


if __name__ == "__main__":
    unittest.main()
