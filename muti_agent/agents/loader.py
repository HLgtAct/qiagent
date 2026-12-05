"""Discover agent markdown files and merge them by source precedence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..core.models import AgentDefinition
from .definition import AgentDefinitionError, definition_from_metadata
from .frontmatter import FrontmatterError, parse_frontmatter

DEFAULT_AGENTS_DIR = Path(__file__).resolve().parents[2] / "agents"


@dataclass(frozen=True)
class AgentSource:
    scope: str
    directory: Path


@dataclass(frozen=True)
class LoadDiagnostic:
    path: str
    message: str


@dataclass(frozen=True)
class LoadResult:
    agents: tuple[AgentDefinition, ...]
    diagnostics: tuple[LoadDiagnostic, ...]
    sources: Mapping[str, str] = field(default_factory=dict)


def load_agents(sources: Sequence[AgentSource]) -> LoadResult:
    by_name: dict[str, AgentDefinition] = {}
    origin: dict[str, str] = {}
    diagnostics: list[LoadDiagnostic] = []

    for source in sources:
        directory = Path(source.directory)
        if not directory.is_dir():
            diagnostics.append(
                LoadDiagnostic(
                    str(directory),
                    f"agent directory not found ({source.scope})",
                )
            )
            continue
        for path in sorted(directory.glob("*.md")):
            try:
                document = parse_frontmatter(path.read_text(encoding="utf-8"))
            except (OSError, FrontmatterError) as exc:
                diagnostics.append(LoadDiagnostic(str(path), str(exc)))
                continue

            name = str(document.metadata.get("name") or "").strip()
            description = str(document.metadata.get("description") or "").strip()
            if not name or not description:
                diagnostics.append(
                    LoadDiagnostic(str(path), "missing name or description; skipped")
                )
                continue

            try:
                definition = definition_from_metadata(document.metadata, document.body)
            except AgentDefinitionError as exc:
                diagnostics.append(LoadDiagnostic(str(path), str(exc)))
                continue

            if name in by_name:
                diagnostics.append(
                    LoadDiagnostic(
                        str(path),
                        f"agent {name!r} overrides {origin[name]}",
                    )
                )
            by_name[name] = definition
            origin[name] = str(path)

    agents = tuple(by_name[name] for name in sorted(by_name))
    return LoadResult(agents, tuple(diagnostics), dict(origin))


def load_builtin_agents() -> LoadResult:
    return load_agents([AgentSource("builtin", DEFAULT_AGENTS_DIR)])
