"""Agent registry with RBAC filtering and keyword recall."""

from __future__ import annotations

import re
from collections.abc import Iterable

from ..core.models import AgentDefinition, Principal, ToolSpec

_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_DESCRIPTION_MARKERS = ("【何时调用】", "【何时不调用】")


class AgentRegistry:
    def __init__(self) -> None:
        self._agents: dict[str, AgentDefinition] = {}

    def register(self, agent: AgentDefinition) -> None:
        self._validate(agent)
        if agent.name in self._agents:
            raise ValueError(f"agent already registered: {agent.name}")
        self._agents[agent.name] = agent

    def get(self, name: str) -> AgentDefinition:
        try:
            return self._agents[name]
        except KeyError as exc:
            raise KeyError(f"unknown agent: {name}") from exc

    def contains(self, name: str) -> bool:
        return name in self._agents

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._agents))

    def all(self) -> tuple[AgentDefinition, ...]:
        return tuple(self._agents[name] for name in self.names())

    def authorized(self, principal: Principal) -> tuple[AgentDefinition, ...]:
        return tuple(
            agent
            for agent in self.all()
            if agent.allowed_roles is None
            or bool(principal.roles.intersection(agent.allowed_roles))
        )

    def recall(
        self, query: str, *, principal: Principal, limit: int
    ) -> tuple[AgentDefinition, ...]:
        """Top-K recall stand-in; production swaps in an embedding index.

        The contract that matters is that the parent model only ever sees agents
        returned by this method after RBAC filtering.
        """
        lowered = query.lower()
        words = set(re.findall(r"[a-z0-9_]+", lowered))
        scored: list[tuple[float, str, AgentDefinition]] = []
        for agent in self.authorized(principal):
            score = 0.0
            if agent.name.lower() in lowered:
                score += 4.0
            for tag in agent.tags:
                if tag.lower() in lowered:
                    score += 3.0
            haystack = f"{agent.name} {agent.description}".lower()
            for word in words:
                if len(word) < 2:
                    continue
                if word in haystack:
                    score += 1.0
            if score > 0:
                scored.append((score, agent.name, agent))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return tuple(agent for _, _, agent in scored[:limit])

    def declarations(self, agents: Iterable[AgentDefinition]) -> tuple[ToolSpec, ...]:
        return tuple(agent.dispatch_tool_spec() for agent in agents)

    def resolve_allowed(
        self, agent: AgentDefinition, principal: Principal
    ) -> tuple[AgentDefinition, ...]:
        """Agents a child may fan out to, filtered by allowlist and RBAC."""
        if not agent.allowed_agents:
            return ()
        authorized = {item.name: item for item in self.authorized(principal)}
        return tuple(
            authorized[name] for name in agent.allowed_agents if name in authorized
        )

    def _validate(self, agent: AgentDefinition) -> None:
        if not _NAME_PATTERN.match(agent.name):
            raise ValueError(
                "agent name must match [a-z][a-z0-9_]{1,63}: "
                f"{agent.name!r}"
            )
        missing = [
            marker
            for marker in _DESCRIPTION_MARKERS
            if marker not in agent.description
        ]
        if missing:
            raise ValueError(
                f"agent {agent.name!r} description must contain "
                f"{' and '.join(missing)} to control routing mistakes"
            )
        if not agent.system_prompt.strip():
            raise ValueError(f"agent {agent.name!r} needs a system prompt")
        if any(not name.strip() for name in agent.tools):
            raise ValueError(f"agent {agent.name!r} has an empty tool name")
        if agent.max_turns < 1:
            raise ValueError(f"agent {agent.name!r} max_turns must be >= 1")
        if agent.max_subagent_depth < 0:
            raise ValueError(
                f"agent {agent.name!r} max_subagent_depth must be >= 0"
            )
        if agent.context not in ("fresh", "fork"):
            raise ValueError(
                f"agent {agent.name!r} context must be fresh or fork"
            )
        if agent.acceptance_role not in ("writer", "read-only", "advisory"):
            raise ValueError(
                f"agent {agent.name!r} acceptance_role must be "
                "writer/read-only/advisory"
            )
        if agent.allowed_roles is not None and not agent.allowed_roles:
            raise ValueError(
                f"agent {agent.name!r} allowed_roles must be non-empty or None"
            )
