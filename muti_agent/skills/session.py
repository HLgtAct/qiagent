"""Bind an agent's visible skills to a narrowed tool surface.

A skill never grants tools. When it declares ``allowed-tools`` the effective
surface is the intersection with the agent's already-assembled tool names; an
empty declaration inherits the agent surface unchanged.

Several skills may be active at once. Their surfaces are unioned: each skill
is a procedure the agent is currently following, and stacking two procedures
must not make either one unusable. The union is still bounded by the agent
surface, so stacking can never widen permissions.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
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
    dropped_tools: tuple[str, ...] = ()


class SkillSession:
    def __init__(
        self,
        agent: AgentDefinition,
        registry: SkillRegistry,
        agent_tool_names: Sequence[str],
        *,
        max_active: int = 3,
    ) -> None:
        if max_active < 1:
            raise ValueError("max_active must be >= 1")
        self.agent = agent
        self.registry = registry
        self.agent_tool_names = tuple(sorted(set(agent_tool_names)))
        self.visible = registry.visible_for(agent)
        self._by_name = {skill.name: skill for skill in self.visible}
        self.max_active = max_active
        self._active: dict[str, SkillActivation] = {}

    def index(self) -> tuple[SkillIndexEntry, ...]:
        return tuple(skill.index_entry() for skill in self.visible)

    def index_text(self) -> str:
        return "\n".join(
            f"- {entry.name} (v{entry.version}): {entry.description}"
            for entry in self.index()
        )

    def activation(self, name: str) -> SkillActivation:
        """Pure lookup: compute what activating ``name`` would mean."""
        skill = self._by_name.get(name)
        if skill is None:
            raise SkillConfigurationError(
                f"Agent {self.agent.name} 看不到 skill：{name}"
            )
        if not skill.allowed_tools:
            return SkillActivation(skill, skill.body, self.agent_tool_names, False)
        surface = set(self.agent_tool_names)
        allowed = set(skill.allowed_tools)
        return SkillActivation(
            skill=skill,
            body=skill.body,
            tool_names=tuple(sorted(surface & allowed)),
            narrowed=True,
            dropped_tools=tuple(sorted(allowed - surface)),
        )

    def activate(self, name: str) -> SkillActivation:
        activation = self.activation(name)
        self._active.pop(name, None)
        self._active[name] = activation
        while len(self._active) > self.max_active:
            self._active.pop(next(iter(self._active)))
        return activation

    def deactivate(self, name: str) -> bool:
        return self._active.pop(name, None) is not None

    def restore(self, names: Iterable[str]) -> tuple[str, ...]:
        """Re-activate persisted skills; names no longer visible are skipped."""
        restored = []
        for name in names:
            if name in self._by_name:
                self.activate(name)
                restored.append(name)
        return tuple(restored)

    @property
    def active_names(self) -> tuple[str, ...]:
        return tuple(self._active)

    def effective_tools(self) -> frozenset[str] | None:
        """None means "no active skill, no narrowing"."""
        if not self._active:
            return None
        allowed: set[str] = set()
        for activation in self._active.values():
            allowed.update(activation.tool_names)
        return frozenset(allowed)
