"""Side-effect-free launch checks and a stable launch contract digest."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection
from dataclasses import dataclass

from ..core.config import RuntimeConfig
from ..core.models import AgentDefinition, Principal
from ..core.tool_access import RUNTIME_TOOLS, SKILL_SCRIPT_TOOL
from ..core.tools import ToolRegistry
from .registry import AgentRegistry


@dataclass(frozen=True)
class LaunchContract:
    agent: str
    context: str
    model: str | None
    tools: tuple[str, ...]
    digest: str


@dataclass(frozen=True)
class PreflightResult:
    ok: bool
    code: str
    message: str
    contract: LaunchContract | None = None


def resolve_launch_contract(
    *,
    agent: str,
    registry: AgentRegistry,
    tool_registry: ToolRegistry,
    config: RuntimeConfig | None = None,
    context: str | None = None,
    principal: Principal | None = None,
    depth: int = 0,
    skill_names: Collection[str] | None = None,
) -> PreflightResult:
    config = config or RuntimeConfig()
    try:
        config.validate()
    except ValueError as exc:
        return _fail("invalid_config", str(exc))

    try:
        definition = registry.get(agent)
    except KeyError:
        return _fail("unknown_agent", f"unknown agent: {agent}")

    if depth < 0 or depth > config.limits.max_depth:
        return _fail(
            "max_depth_exceeded",
            f"depth {depth} exceeds max_depth {config.limits.max_depth}",
        )

    if principal is not None and not _authorized(definition, principal):
        return _fail(
            "restricted_agent",
            f"principal {principal.user_id!r} is not allowed to launch {agent!r}",
        )

    effective_context = (context or definition.context or config.default_context).strip()
    if effective_context not in ("fresh", "fork"):
        return _fail(
            "invalid_context",
            f"context must be fresh or fork; got {effective_context!r}",
        )

    declared_tools = [name for name in definition.tools if name not in RUNTIME_TOOLS]
    missing_tools = [
        name for name in declared_tools if not tool_registry.contains(name)
    ]
    if missing_tools:
        return _fail(
            "missing_tool",
            "unregistered tools: " + ", ".join(sorted(missing_tools)),
        )

    if principal is not None and config.tool_access is not None:
        if SKILL_SCRIPT_TOOL in definition.tools:
            declared_tools.append(SKILL_SCRIPT_TOOL)
        denied_tools = [
            name
            for name in declared_tools
            if not config.tool_access.allows(principal, name)
        ]
        if denied_tools:
            return _fail(
                "tool_not_granted",
                "tools not granted to principal: "
                + ", ".join(sorted(denied_tools)),
            )

    if SKILL_SCRIPT_TOOL in definition.tools and not definition.skills:
        return _fail(
            "invalid_skill_config",
            f"agent {agent!r} declares {SKILL_SCRIPT_TOOL} but no skills",
        )
    if skill_names is not None:
        missing_skills = [name for name in definition.skills if name not in skill_names]
        if missing_skills:
            return _fail(
                "missing_skill",
                "unloaded skills: " + ", ".join(sorted(missing_skills)),
            )

    if "subagent" in definition.tools:
        if not definition.allowed_agents or definition.max_subagent_depth <= 0:
            return _fail(
                "invalid_subagent_config",
                f"agent {agent!r} declares subagent but has no allowed_agents "
                "or max_subagent_depth",
            )
        unknown_children = [
            name for name in definition.allowed_agents if not registry.contains(name)
        ]
        if unknown_children:
            return _fail(
                "unknown_allowed_agent",
                "unknown allowed agents: " + ", ".join(sorted(unknown_children)),
            )

    contract = LaunchContract(
        agent=definition.name,
        context=effective_context,
        model=definition.model,
        tools=tuple(definition.tools),
        digest=_digest(definition, effective_context),
    )
    return PreflightResult(True, "ok", "launch contract resolved", contract)


def _authorized(agent: AgentDefinition, principal: Principal) -> bool:
    return agent.allowed_roles is None or bool(
        principal.roles.intersection(agent.allowed_roles)
    )


def _digest(agent: AgentDefinition, context: str) -> str:
    payload = {
        "name": agent.name,
        "system_prompt": agent.system_prompt,
        "tools": list(agent.tools),
        "skills": list(agent.skills),
        "allowed_agents": list(agent.allowed_agents)
        if agent.allowed_agents is not None
        else None,
        "context": context,
        "model": agent.model,
        "acceptance_role": agent.acceptance_role,
        "max_turns": agent.max_turns,
        "max_subagent_depth": agent.max_subagent_depth,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _fail(code: str, message: str) -> PreflightResult:
    return PreflightResult(False, code, message)
