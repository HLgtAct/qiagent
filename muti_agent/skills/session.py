"""Bind an agent's visible skills to a narrowed tool surface.

A skill never grants tools. When it declares ``allowed-tools`` the effective
surface is the intersection with the agent's already-assembled tool names; an
empty declaration inherits the agent surface unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..core.models import AgentDefinition
from .models import SkillConfigurationError, SkillDefinition, SkillIndexEntry
from .registry import SkillRegistry


@dataclass(frozen=True)
class SkillActivation:
    skill: SkillDefinition
    body: str
    tool_names: tuple[str, ...]
    narrowed: bool


class SkillSession:
    def __init__(
        self,
        agent: AgentDefinition,
        registry: SkillRegistry,
        agent_tool_names: Sequence[str],
    ) -> None:
        self.agent = agent
        self.registry = registry
        self.agent_tool_names = tuple(sorted(set(agent_tool_names)))
        self.visible = registry.visible_for(agent)
        self._by_name = {skill.name: skill for skill in self.visible}

    def index(self) -> tuple[SkillIndexEntry, ...]:
        return tuple(skill.index_entry() for skill in self.visible)

    def index_text(self) -> str:
        return "\n".join(
            f"- {entry.name} (v{entry.version}): {entry.description}"
            for entry in self.index()
        )

    def activation(self, name: str) -> SkillActivation:
        skill = self._by_name.get(name)
        if skill is None:
            raise SkillConfigurationError(
                f"Agent {self.agent.name} 看不到 skill：{name}"
            )
        if skill.allowed_tools:
            effective = tuple(
                sorted(set(self.agent_tool_names) & set(skill.allowed_tools))
            )
            narrowed = True
        else:
            effective = self.agent_tool_names
            narrowed = False
        return SkillActivation(
            skill=skill,
            body=skill.body,
            tool_names=effective,
            narrowed=narrowed,
        )
