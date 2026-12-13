"""Skill visibility and deterministic routing.

Visibility follows the tool layer's default-deny rule: an agent sees only the
skills it declares, and a declared-but-missing skill is a configuration error.
"""

from __future__ import annotations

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
    """Deterministic fallback router; ties resolve to None on purpose."""

    def route(
        self,
        task_text: str,
        skills: Iterable[SkillDefinition],
    ) -> SkillDefinition | None:
        lowered = task_text.lower()
        scored = [
            (sum(1 for trigger in skill.triggers if trigger.lower() in lowered), skill)
            for skill in skills
            if skill.triggers
        ]
        scored = [item for item in scored if item[0] > 0]
        if not scored:
            return None
        best = max(score for score, _ in scored)
        winners = [skill for score, skill in scored if score == best]
        return winners[0] if len(winners) == 1 else None
