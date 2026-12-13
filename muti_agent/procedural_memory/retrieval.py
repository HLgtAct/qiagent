"""Recall playbooks: metadata filter first, vector recall second, stats rerank."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from time import time

from .embedding import DEFAULT_DIM, cosine, embed
from .models import Playbook, PlaybookHint
from .store import PlaybookStore


@dataclass(frozen=True)
class RetrievalQuery:
    task: str
    tenant: str | None = None
    role: str | None = None
    # Empty means "availability unknown", not "no tools are available".
    available_tools: frozenset[str] = frozenset()
    tool_versions: Mapping[str, str] = field(default_factory=dict)
    top_k: int = 3
    min_score: float = 0.15


class PlaybookRetriever:
    def __init__(
        self,
        store: PlaybookStore,
        *,
        dim: int = DEFAULT_DIM,
        half_life_days: float = 30.0,
        now: float | None = None,
    ) -> None:
        self.store = store
        self.dim = dim
        self.half_life_days = half_life_days
        self._now = now

    def recall(self, query: RetrievalQuery) -> tuple[PlaybookHint, ...]:
        now = self._now if self._now is not None else time()
        query_vector = embed(query.task, self.dim)
        scored: list[tuple[float, Playbook]] = []
        for playbook in self.store.list_for(query.tenant, query.role):
            if not self._applies(playbook, query):
                continue
            similarity = cosine(query_vector, playbook.embedding)
            if similarity < query.min_score:
                continue
            rerank = (
                0.65 * similarity
                + 0.25 * playbook.stats.success_rate
                + 0.10 * self._recency(playbook, now)
            )
            scored.append((rerank, playbook))
        scored.sort(key=lambda item: (-item[0], item[1].playbook_id))
        return tuple(
            PlaybookHint(
                playbook_id=playbook.playbook_id,
                title=playbook.title,
                description=playbook.description,
                steps=playbook.steps,
                success_rate=playbook.stats.success_rate,
                uses=playbook.stats.uses,
                score=score,
            )
            for score, playbook in scored[: max(1, query.top_k)]
        )

    def _applies(self, playbook: Playbook, query: RetrievalQuery) -> bool:
        if query.available_tools and not playbook.required_tools() <= set(
            query.available_tools
        ):
            return False
        for tool in playbook.required_tools():
            known = playbook.tool_versions.get(tool)
            current = query.tool_versions.get(tool)
            if known is not None and current is not None and known != current:
                return False
        return True

    def _recency(self, playbook: Playbook, now: float) -> float:
        last = playbook.stats.last_used_at or playbook.created_at
        age_days = max(0.0, now - last) / 86400.0
        return 0.5 ** (age_days / self.half_life_days)
