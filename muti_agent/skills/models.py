"""Skill definitions: a skill is a procedure asset, not an executable."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


class SkillConfigurationError(ValueError):
    """Raised when skill metadata or agent declarations are unusable."""


@dataclass(frozen=True)
class SkillIndexEntry:
    """L1 payload that may stay in the system prompt."""

    name: str
    description: str
    version: str


@dataclass(frozen=True)
class SkillDefinition:
    """One skill directory: SKILL.md plus optional scripts and resources."""

    name: str
    description: str
    version: str
    allowed_tools: tuple[str, ...]
    triggers: tuple[str, ...]
    body: str
    root: Path
    scripts: tuple[str, ...]
    resources: tuple[str, ...]
    digest: str

    def index_entry(self) -> SkillIndexEntry:
        return SkillIndexEntry(self.name, self.description, self.version)


def skill_digest(
    *,
    name: str,
    version: str,
    allowed_tools: tuple[str, ...],
    triggers: tuple[str, ...],
    body: str,
) -> str:
    payload = "\n".join(
        (
            name,
            version,
            ",".join(allowed_tools),
            ",".join(triggers),
            body,
        )
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
