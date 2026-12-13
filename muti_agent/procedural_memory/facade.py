"""Facade tying extraction, retrieval, outcome updates and promotion together."""

from __future__ import annotations

from time import time

from ..skills.evaluation import StrategyComparison
from .extractor import PlaybookExtractor
from .models import Playbook, PlaybookHint, RunTrace
from .promotion import PlaybookPromoter, PromotionResult
from .retrieval import PlaybookRetriever, RetrievalQuery
from .store import PlaybookStore


class PlaybookMemory:
    def __init__(
        self,
        store: PlaybookStore,
        *,
        extractor: PlaybookExtractor | None = None,
        retriever: PlaybookRetriever | None = None,
        promoter: PlaybookPromoter | None = None,
    ) -> None:
        self.store = store
        self.extractor = extractor or PlaybookExtractor()
        self.retriever = retriever or PlaybookRetriever(store)
        self.promoter = promoter or PlaybookPromoter()

    def remember(self, trace: RunTrace, *, now: float | None = None) -> Playbook | None:
        playbook = self.extractor.extract(trace, now=now)
        return None if playbook is None else self.store.upsert(playbook)

    def recall(self, query: RetrievalQuery) -> tuple[PlaybookHint, ...]:
        return self.retriever.recall(query)

    def record_outcome(
        self, playbook_id: str, *, success: bool, now: float | None = None
    ) -> Playbook | None:
        return self.store.update_stats(
            playbook_id, success=success, now=now if now is not None else time()
        )

    def promote(
        self,
        playbook_id: str,
        *,
        evaluation: StrategyComparison | None = None,
    ) -> PromotionResult:
        playbook = self.store.get(playbook_id)
        if playbook is None:
            return PromotionResult(False, None, "playbook not found")
        return self.promoter.promote(playbook, evaluation=evaluation)
