"""Automatic read/write hooks around child-agent execution.

These are the 90% path: no LLM call is spent deciding what to persist or how to
hydrate it, and no output format can break the wiring.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from muti_agent.blackboard.codec import dumps_text, normalize_summary, preview
from muti_agent.blackboard.models import Ref, Slot, new_id
from muti_agent.blackboard.ports import Blackboard

DENOISE_THRESHOLD_CHARS = 2_500
DENOISE_PREVIEW_CHARS = 1_200
SUMMARY_CHARS = 200


@dataclass(frozen=True)
class DenoisedObservation:
    """Shape-compatible with ``muti_agent.tools.ToolResult`` (content/is_error)."""

    content: str
    is_error: bool
    ref: Ref | None
    original_chars: int
    truncated: bool


class ObservationDenoiser:
    """Write oversized tool output to ``raw_obs`` and keep a preview in-context."""

    def __init__(
        self,
        blackboard: Blackboard,
        *,
        threshold_chars: int = DENOISE_THRESHOLD_CHARS,
        preview_chars: int = DENOISE_PREVIEW_CHARS,
    ) -> None:
        self._blackboard = blackboard
        self._threshold = threshold_chars
        self._preview_chars = preview_chars

    async def denoise(
        self, *, tool_name: str, content: str, is_error: bool = False
    ) -> DenoisedObservation:
        if is_error or len(content) <= self._threshold:
            return DenoisedObservation(
                content=content,
                is_error=is_error,
                ref=None,
                original_chars=len(content),
                truncated=False,
            )

        slot = Slot("raw_obs", f"{_safe_key(tool_name)}_{new_id('obs')}")
        ref = await self._blackboard.write(
            slot,
            content,
            summary=preview(content, SUMMARY_CHARS),
            source=tool_name,
            kind="text",
        )
        head = content[: self._preview_chars].rstrip()
        injection = (
            f"{head}\n…（已截断：完整内容 {len(content)} 字保存在 {ref.handle}；"
            "需要细节时调用 search_blackboard）"
        )
        return DenoisedObservation(
            content=injection,
            is_error=False,
            ref=ref,
            original_chars=len(content),
            truncated=True,
        )


@dataclass(frozen=True)
class ChildEnvelope:
    """What the child hands back to the master: a handle plus a short summary.

    ``to_dict`` also carries an ``artifacts`` entry so the result can be consumed
    by ``muti_agent.models.SubAgentResult.from_dict`` without translation.
    """

    status: str
    ref_id: str
    summary: str
    kind: str = "text"
    artifact_type: str = "text_report"

    @property
    def ref(self) -> Ref:
        return Ref.parse(self.ref_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "ref_id": self.ref_id,
            "summary": self.summary,
            "artifacts": [
                {
                    "type": self.artifact_type,
                    "ref": self.ref_id,
                    "description": self.summary,
                }
            ],
        }

    def to_json(self) -> str:
        return dumps_text(self.to_dict())


async def fold_and_commit(
    blackboard: Blackboard,
    slot: Slot,
    value: Any,
    *,
    summary: str,
    source: str,
    status: str = "success",
    kind: str = "text",
    score: float | None = None,
    artifact_type: str = "text_report",
) -> ChildEnvelope:
    """Exit hook: compress the full product into the blackboard, return a handle."""

    if status not in ("success", "partial_success"):
        raise ValueError(f"unsupported envelope status: {status!r}")
    ref = await blackboard.write(
        slot, value, summary=summary, source=source, kind=kind, score=score
    )
    return ChildEnvelope(
        status=status,
        ref_id=ref.handle,
        summary=normalize_summary(summary, value),
        kind=kind,
        artifact_type=artifact_type,
    )


def _safe_key(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._-")
    return (cleaned or "tool")[:48]
