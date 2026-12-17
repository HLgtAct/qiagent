"""Skill visibility and deterministic routing.

Visibility follows the tool layer's default-deny rule: an agent sees only the
skills it declares, and a declared-but-missing skill is a configuration error.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from ..core.models import AgentDefinition
from .models import SkillConfigurationError, SkillDefinition


class SkillRegistry:
    def __init__(self, skills: Iterable[SkillDefinition]) -> None:
        self._skills: dict[str, SkillDefinition] = {}
        for skill in skills:
            if skill.name in self._skills:
                raise SkillConfigurationError(f"duplicate skill: {skill.name}")
            self._skills[skill.name] = skill

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._skills))

    def get(self, name: str) -> SkillDefinition:
        try:
            return self._skills[name]
        except KeyError as exc:
            raise SkillConfigurationError(f"unknown skill: {name}") from exc

    def contains(self, name: str) -> bool:
        return name in self._skills

    def visible_for(self, agent: AgentDefinition) -> tuple[SkillDefinition, ...]:
        declared = tuple(dict.fromkeys(agent.skills))
        missing = [name for name in declared if name not in self._skills]
        if missing:
            raise SkillConfigurationError(
                f"Agent {agent.name} 声明了未加载的 skill：{', '.join(missing)}"
            )
        return tuple(self._skills[name] for name in declared)


class KeywordSkillRouter:
    """Deterministic fallback router; unresolved ties return None on purpose.

    Score = 2 per matched trigger + 1 per description term hit. ASCII triggers
    match whole words so ``patch`` does not fire on ``dispatcher``; CJK triggers
    use substring matching because Chinese text has no word boundaries.
    """

    def __init__(self, *, min_score: int = 2) -> None:
        self.min_score = min_score

    def route(
        self,
        task_text: str,
        skills: Iterable[SkillDefinition],
    ) -> SkillDefinition | None:
        lowered = task_text.lower()
        words = set(_WORD.findall(lowered))
        scored = []
        for skill in skills:
            score = 2 * sum(1 for trigger in skill.triggers if _hit(trigger, lowered, words))
            if score:
                score += sum(1 for term in _terms(skill.description) if term in words)
            if score >= self.min_score:
                scored.append((score, skill))
        if not scored:
            return None
        best = max(score for score, _ in scored)
        winners = [skill for score, skill in scored if score == best]
        return winners[0] if len(winners) == 1 else None


_WORD = re.compile(r"[a-z0-9_]+")


def _hit(trigger: str, lowered: str, words: set[str]) -> bool:
    trigger = trigger.lower().strip()
    if not trigger:
        return False
    if trigger.isascii():
        parts = _WORD.findall(trigger)
        return bool(parts) and all(part in words for part in parts)
    return trigger in lowered


def _terms(description: str) -> set[str]:
    return {word for word in _WORD.findall(description.lower()) if len(word) > 3}
