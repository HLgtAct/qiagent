"""Convert parsed frontmatter into a core ``AgentDefinition``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..core.models import AgentDefinition

_CONTEXTS = ("fresh", "fork")
_ACCEPTANCE_ROLES = ("writer", "read-only", "advisory")


class AgentDefinitionError(ValueError):
    """Raised when a frontmatter field has an unusable value."""


def definition_from_metadata(
    metadata: Mapping[str, Any], body: str
) -> AgentDefinition:
    name = _text(_pick(metadata, "name"))
    description = _text(_pick(metadata, "description"))
    if not name or not description:
        raise AgentDefinitionError("frontmatter requires name and description")
    if not body.strip():
        raise AgentDefinitionError("agent body (system prompt) is empty")

    return AgentDefinition(
        name=name,
        description=description,
        system_prompt=body.strip(),
        tools=_tuple(_pick(metadata, "tools")),
        allowed_agents=_optional_tuple(
            _pick(metadata, "allowedAgents", "allowed_agents")
        ),
        model=_optional_text(_pick(metadata, "model")),
        context=_choice(
            _pick(metadata, "context", "defaultContext"),
            _CONTEXTS,
            "context",
            "fresh",
        ),
        acceptance_role=_choice(
            _pick(metadata, "acceptanceRole", "acceptance_role"),
            _ACCEPTANCE_ROLES,
            "acceptanceRole",
            "read-only",
        ),
        max_turns=_integer(_pick(metadata, "maxTurns", "max_turns"), 12, "maxTurns"),
        max_subagent_depth=_integer(
            _pick(metadata, "maxSubagentDepth", "max_subagent_depth"),
            0,
            "maxSubagentDepth",
        ),
        allowed_roles=_optional_tuple(
            _pick(metadata, "allowedRoles", "allowed_roles")
        ),
        tags=_tuple(_pick(metadata, "tags")),
        skills=_tuple(_pick(metadata, "skills")),
        requires_mutation_evidence=_boolean(
            _pick(
                metadata,
                "requiresMutationEvidence",
                "requires_mutation_evidence",
            )
        ),
        high_risk=_boolean(_pick(metadata, "highRisk", "high_risk")),
        evidence_tier=_integer(
            _pick(metadata, "evidenceTier", "evidence_tier"), 1, "evidenceTier"
        ),
    )


def _pick(metadata: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in metadata:
            return metadata[key]
    return None


def _text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _optional_text(value: Any) -> str | None:
    text = _text(value)
    return text or None


def _tuple(value: Any) -> tuple[str, ...]:
    if value is None or isinstance(value, bool):
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(
            str(item).strip() for item in value if str(item).strip()
        )
    text = str(value).strip()
    if not text:
        return ()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    return tuple(part.strip() for part in text.split(",") if part.strip())


def _optional_tuple(value: Any) -> tuple[str, ...] | None:
    if value is None:
        return None
    return _tuple(value)


def _integer(value: Any, default: int, field: str) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise AgentDefinitionError(f"{field} must be an integer")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise AgentDefinitionError(f"{field} must be an integer") from exc


def _boolean(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "yes", "on", "1")


def _choice(
    value: Any, allowed: Sequence[str], field: str, default: str
) -> Any:
    text = _text(value)
    if not text:
        return default
    if text not in allowed:
        raise AgentDefinitionError(
            f"{field} must be one of {', '.join(allowed)}; got {text!r}"
        )
    return text
