"""Discover ``skills/<name>/SKILL.md`` directories.

The loader is deliberately strict: a missing name/description or a name that
does not match its directory is a diagnostic, not a silent skip of the whole
directory. Agents that declare a skill which failed to load fail later in
``SkillRegistry.visible_for``.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..agents.frontmatter import FrontmatterError, parse_frontmatter
from .models import SkillDefinition, skill_digest

DEFAULT_SKILLS_DIR = Path(__file__).resolve().parents[2] / "skills"
_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")
_TOOL_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,127}$")


@dataclass(frozen=True)
class SkillLoadDiagnostic:
    path: str
    message: str


@dataclass(frozen=True)
class SkillLoadResult:
    skills: tuple[SkillDefinition, ...]
    diagnostics: tuple[SkillLoadDiagnostic, ...]
    sources: Mapping[str, str] = field(default_factory=dict)


def load_skills(
    directory: str | Path | None = None,
    *,
    known_tools: Collection[str] | None = None,
) -> SkillLoadResult:
    """Load skills; ``known_tools`` turns unknown ``allowed-tools`` into diagnostics.

    An unknown tool name in ``allowed-tools`` would otherwise be dropped silently
    at activation time, so a typo quietly narrows the skill to fewer tools.
    """
    root = Path(directory) if directory is not None else DEFAULT_SKILLS_DIR
    by_name: dict[str, SkillDefinition] = {}
    origin: dict[str, str] = {}
    diagnostics: list[SkillLoadDiagnostic] = []

    if not root.is_dir():
        diagnostics.append(SkillLoadDiagnostic(str(root), "skill directory not found"))
        return SkillLoadResult((), tuple(diagnostics), {})

    for entry in sorted(root.glob("*/SKILL.md")):
        skill_root = entry.parent
        try:
            document = parse_frontmatter(entry.read_text(encoding="utf-8"))
        except (OSError, FrontmatterError) as exc:
            diagnostics.append(SkillLoadDiagnostic(str(entry), str(exc)))
            continue

        name = _text(_pick(document.metadata, "name"))
        description = _text(_pick(document.metadata, "description"))
        if not name or not description:
            diagnostics.append(
                SkillLoadDiagnostic(str(entry), "missing name or description")
            )
            continue
        if not _NAME_PATTERN.match(name):
            diagnostics.append(
                SkillLoadDiagnostic(str(entry), f"invalid skill name: {name!r}")
            )
            continue
        if name != skill_root.name:
            diagnostics.append(
                SkillLoadDiagnostic(
                    str(entry),
                    f"skill name {name!r} does not match directory "
                    f"{skill_root.name!r}",
                )
            )
            continue

        version = _text(_pick(document.metadata, "version")) or "0.0.0"
        allowed_tools = _tuple(
            _pick(document.metadata, "allowed-tools", "allowed_tools", "allowedTools")
        )
        malformed = [tool for tool in allowed_tools if not _TOOL_PATTERN.match(tool)]
        if malformed:
            diagnostics.append(
                SkillLoadDiagnostic(str(entry), f"malformed allowed-tools: {malformed}")
            )
            continue
        if known_tools is not None:
            unknown = sorted(set(allowed_tools) - set(known_tools))
            if unknown:
                diagnostics.append(
                    SkillLoadDiagnostic(
                        str(entry), f"allowed-tools references unknown tools: {unknown}"
                    )
                )
                continue
        triggers = _tuple(_pick(document.metadata, "triggers", "keywords"))
        body = document.body.strip()
        skill = SkillDefinition(
            name=name,
            description=description,
            version=version,
            allowed_tools=allowed_tools,
            triggers=triggers,
            body=body,
            root=skill_root.resolve(),
            scripts=_relative_files(skill_root, "scripts"),
            resources=(
                _relative_files(skill_root, "references")
                + _relative_files(skill_root, "assets")
            ),
            digest=skill_digest(
                name=name,
                version=version,
                allowed_tools=allowed_tools,
                triggers=triggers,
                body=body,
            ),
        )
        if name in by_name:
            diagnostics.append(
                SkillLoadDiagnostic(
                    str(entry), f"skill {name!r} overrides {origin[name]}"
                )
            )
        by_name[name] = skill
        origin[name] = str(entry)

    skills = tuple(by_name[name] for name in sorted(by_name))
    return SkillLoadResult(skills, tuple(diagnostics), dict(origin))


def _relative_files(root: Path, subdir: str) -> tuple[str, ...]:
    base = root / subdir
    if not base.is_dir():
        return ()
    return tuple(
        path.relative_to(root).as_posix()
        for path in sorted(base.rglob("*"))
        if path.is_file()
    )


def _pick(metadata: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in metadata:
            return metadata[key]
    return None


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _tuple(value: Any) -> tuple[str, ...]:
    if value is None or isinstance(value, bool):
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(str(item).strip() for item in value if str(item).strip())
    text = str(value).strip()
    if not text:
        return ()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    return tuple(part.strip() for part in text.split(",") if part.strip())
