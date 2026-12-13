"""Procedural memory tests: embedding, extraction, store, recall, promotion."""

import tempfile
import unittest
from pathlib import Path

from muti_agent.procedural_memory import (
    InMemoryPlaybookStore,
    PlaybookExtractor,
    PlaybookMemory,
    PlaybookPromoter,
    PlaybookRetriever,
    PromotionPolicy,
    RetrievalQuery,
    RunTrace,
    SqlitePlaybookStore,
    ToolCallRecord,
    cosine,
    embed,
    task_signature,
    write_skill_draft,
)
from muti_agent.skills import CaseOutcome, compare_strategies, load_skills


def _trace(
    task: str = "读取配置文件并修复字段",
    *,
    success: bool = True,
    evidence: str = "pytest passed",
    tenant: str | None = "tenant-a",
    role: str | None = "developer",
    created_at: float = 1_000.0,
) -> RunTrace:
    return RunTrace(
        task=task,
        tool_calls=(
            ToolCallRecord("read_lines", {"path": "config.py"}),
            ToolCallRecord("read_lines", {"path": "config.py"}),
            ToolCallRecord("search_text", {"keyword": "field"}),
            ToolCallRecord("apply_patch", {"path": "config.py"}, is_error=True),
            ToolCallRecord("search_text", {"keyword": "field"}),
        ),
        success=success,
        evidence=evidence,
        trace_id="trace-1",
        tenant=tenant,
        role=role,
        tool_versions={"read_lines": "1", "search_text": "1"},
        created_at=created_at,
    )


class EmbeddingTest(unittest.TestCase):
    def test_embedding_is_deterministic_and_normalized(self):
        first = embed("修复配置文件字段")
        second = embed("修复配置文件字段")
        self.assertEqual(first, second)
        self.assertAlmostEqual(cosine(first, second), 1.0, places=6)
        self.assertLess(cosine(first, embed("完全不同的数据库迁移")), 0.9)

    def test_signature_ignores_token_order(self):
        self.assertEqual(
            task_signature("read config then patch"),
            task_signature("patch read config then"),
        )
        self.assertNotEqual(
            task_signature("read config"), task_signature("drop database")
        )


class ExtractionTest(unittest.TestCase):
    def test_unsuccessful_trace_is_not_stored(self):
        self.assertIsNone(
            PlaybookExtractor().extract(_trace(success=False), now=1_000.0)
        )

    def test_missing_evidence_is_not_stored(self):
        self.assertIsNone(
            PlaybookExtractor().extract(_trace(evidence=""), now=1_000.0)
        )

    def test_extraction_drops_failures_and_adjacent_duplicates(self):
        playbook = PlaybookExtractor().extract(_trace(), now=1_000.0)
        self.assertIsNotNone(playbook)
        self.assertEqual(
            [step.tool for step in playbook.steps],
            ["read_lines", "search_text"],
        )
        self.assertIn("tool:read_lines", playbook.preconditions)
        self.assertEqual(playbook.tenant, "tenant-a")
        self.assertEqual(playbook.stats.uses, 0)


class StoreTest(unittest.TestCase):
    def test_in_memory_upsert_deduplicates_by_scope_and_signature(self):
        store = InMemoryPlaybookStore()
        playbook = PlaybookExtractor().extract(_trace(), now=1_000.0)
        first = store.upsert(playbook)
        store.update_stats(first.playbook_id, success=True, now=1_100.0)
        second = store.upsert(playbook)
        self.assertEqual(first.playbook_id, second.playbook_id)
        self.assertEqual(second.stats.success_count, 1)
        self.assertEqual(len(store.list_for("tenant-a", "developer")), 1)
        self.assertEqual(store.list_for("tenant-b"), [])

    def test_sqlite_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SqlitePlaybookStore(Path(tmp) / "memory.db")
            playbook = PlaybookExtractor().extract(_trace(), now=1_000.0)
            saved = store.upsert(playbook)
            store.update_stats(saved.playbook_id, success=True, now=1_100.0)
            loaded = store.get(saved.playbook_id)
            store.close()
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.playbook_id, saved.playbook_id)
        self.assertEqual(loaded.steps[0].tool, "read_lines")
        self.assertEqual(loaded.stats.success_count, 1)
        self.assertEqual(len(loaded.embedding), 256)


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        self.store = InMemoryPlaybookStore()
        extractor = PlaybookExtractor()
        self.similar = self.store.upsert(
            extractor.extract(_trace("读取配置文件并修复字段"), now=1_000.0)
        )
        self.other = self.store.upsert(
            extractor.extract(
                _trace(
                    "读取配置文件并修复字段名",
                    evidence="different evidence",
                    tenant="tenant-b",
                ),
                now=1_000.0,
            )
        )
        for _ in range(3):
            self.store.update_stats(
                self.similar.playbook_id, success=True, now=1_000.0
            )

    def test_tenant_filter_keeps_scopes_apart(self):
        retriever = PlaybookRetriever(self.store, now=1_000.0)
        hints = retriever.recall(
            RetrievalQuery(task="读取配置文件并修复字段", tenant="tenant-a")
        )
        self.assertEqual([hint.playbook_id for hint in hints], [self.similar.playbook_id])

    def test_available_tools_filter(self):
        retriever = PlaybookRetriever(self.store, now=1_000.0)
        hints = retriever.recall(
            RetrievalQuery(
                task="读取配置文件并修复字段",
                tenant="tenant-a",
                available_tools=frozenset({"read_lines"}),
            )
        )
        self.assertEqual(hints, ())

    def test_version_mismatch_invalidates(self):
        retriever = PlaybookRetriever(self.store, now=1_000.0)
        hints = retriever.recall(
            RetrievalQuery(
                task="读取配置文件并修复字段",
                tenant="tenant-a",
                tool_versions={"read_lines": "2"},
            )
        )
        self.assertEqual(hints, ())

    def test_rerank_favours_proven_playbooks(self):
        extractor = PlaybookExtractor()
        fresh = self.store.upsert(
            extractor.extract(
                _trace("读取配置文件并修复字段内容", evidence="fresh evidence"),
                now=1_000.0,
            )
        )
        retriever = PlaybookRetriever(self.store, now=1_000.0)
        hints = retriever.recall(
            RetrievalQuery(
                task="读取配置文件并修复字段",
                tenant="tenant-a",
                top_k=2,
            )
        )
        ids = [hint.playbook_id for hint in hints]
        self.assertIn(self.similar.playbook_id, ids)
        self.assertEqual(ids[0], self.similar.playbook_id)
        self.assertNotEqual(fresh.playbook_id, self.similar.playbook_id)


class PromotionTest(unittest.TestCase):
    def _proven_playbook(self, store: InMemoryPlaybookStore):
        playbook = store.upsert(
            PlaybookExtractor().extract(_trace(), now=1_000.0)
        )
        for index in range(3):
            store.update_stats(
                playbook.playbook_id, success=True, now=1_000.0 + index
            )
        return store.get(playbook.playbook_id)

    def _evaluation(self):
        return compare_strategies(
            [CaseOutcome("c1", True, 5, 100), CaseOutcome("c2", False, 6, 120)],
            [CaseOutcome("c1", True, 3, 90), CaseOutcome("c2", True, 3, 80)],
        )

    def test_gates_block_unproven_or_unevaluated_playbooks(self):
        store = InMemoryPlaybookStore()
        promoter = PlaybookPromoter()
        fresh = store.upsert(PlaybookExtractor().extract(_trace(), now=1_000.0))
        self.assertFalse(promoter.promote(fresh).adopt)
        proven = self._proven_playbook(store)
        self.assertFalse(promoter.promote(proven).adopt)
        self.assertTrue(
            PlaybookPromoter(PromotionPolicy(require_eval=False))
            .promote(proven)
            .adopt
        )

    def test_promoted_draft_roundtrips_through_skill_loader(self):
        store = InMemoryPlaybookStore()
        proven = self._proven_playbook(store)
        result = PlaybookPromoter().promote(
            proven, evaluation=self._evaluation()
        )
        self.assertTrue(result.adopt)
        self.assertEqual(result.draft.allowed_tools, ("read_lines", "search_text"))
        with tempfile.TemporaryDirectory() as tmp:
            write_skill_draft(result.draft, tmp)
            loaded = load_skills(tmp)
        self.assertEqual(loaded.diagnostics, ())
        self.assertEqual(loaded.skills[0].name, result.draft.name)
        self.assertEqual(
            loaded.skills[0].allowed_tools, ("read_lines", "search_text")
        )


class FacadeTest(unittest.TestCase):
    def test_remember_recall_outcome_and_promote(self):
        memory = PlaybookMemory(InMemoryPlaybookStore())
        playbook = memory.remember(_trace(), now=1_000.0)
        self.assertIsNotNone(playbook)
        hints = memory.recall(
            RetrievalQuery(task="读取配置文件并修复字段", tenant="tenant-a")
        )
        self.assertEqual(hints[0].playbook_id, playbook.playbook_id)

        for index in range(3):
            memory.record_outcome(
                playbook.playbook_id, success=True, now=1_000.0 + index
            )
        evaluation = compare_strategies(
            [CaseOutcome("c1", True, 5, 100)],
            [CaseOutcome("c1", True, 3, 80)],
        )
        self.assertTrue(
            memory.promote(playbook.playbook_id, evaluation=evaluation).adopt
        )
        self.assertFalse(memory.promote("missing").adopt)


if __name__ == "__main__":
    unittest.main()
