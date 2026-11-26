"""Parent/child handoff over the blackboard.

The master never reads payloads. It dispatches with handles; this module turns
those handles into a child-local context, then turns the child's output back
into an envelope that carries a new handle.

    parent payload ──outbound()──> child prompt (refs replaced by values)
    child output  ──inbound()───> {"status": ..., "ref_id": "bb://...", "summary": ...}

Both directions are framework code, so no tokens are spent on copying text and
no model can corrupt a reference in transit.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from muti_agent.blackboard.hooks import (
    ChildEnvelope,
    DenoisedObservation,
    ObservationDenoiser,
    fold_and_commit,
)
from muti_agent.blackboard.models import Slot, SlotSummary
from muti_agent.blackboard.ports import Blackboard
from muti_agent.blackboard.refs import (
    HydrationPolicy,
    HydrationResult,
    ReferenceAudit,
    audit_refs,
    resolve_refs_in_payload,
)
from muti_agent.blackboard.tools import SearchBlackboardTool


@dataclass(frozen=True)
class HandoffResult:
    payload: Any
    hydration: HydrationResult
    envelope: ChildEnvelope | None = None


class BlackboardHandoff:
    def __init__(
        self,
        blackboard: Blackboard,
        *,
        hydration_policy: HydrationPolicy | None = None,
        denoiser: ObservationDenoiser | None = None,
    ) -> None:
        self._blackboard = blackboard
        self._policy = hydration_policy or HydrationPolicy()
        self._denoiser = denoiser

    @property
    def blackboard(self) -> Blackboard:
        return self._blackboard

    async def outbound(self, payload: Any) -> HydrationResult:
        return await resolve_refs_in_payload(
            payload, self._blackboard, policy=self._policy
        )

    async def inbound(
        self,
        *,
        slot: Slot,
        output: Any,
        summary: str,
        source: str,
        kind: str = "text",
        score: float | None = None,
    ) -> ChildEnvelope:
        return await fold_and_commit(
            self._blackboard,
            slot,
            output,
            summary=summary,
            source=source,
            kind=kind,
            score=score,
        )

    async def master_view(self, *, limit: int = 20) -> list[SlotSummary]:
        """Handles + summaries only. This is what a master context should hold."""

        return await self._blackboard.latest_summaries(limit=limit)

    async def audit(self, draft_text: str) -> ReferenceAudit:
        return await audit_refs(draft_text, self._blackboard)

    def search_tool(self) -> SearchBlackboardTool:
        return SearchBlackboardTool(self._blackboard)

    async def denoise(
        self, *, tool_name: str, content: str, is_error: bool = False
    ) -> DenoisedObservation:
        if self._denoiser is None:
            self._denoiser = ObservationDenoiser(self._blackboard)
        return await self._denoiser.denoise(
            tool_name=tool_name, content=content, is_error=is_error
        )


async def run_child_with_blackboard(
    handoff: BlackboardHandoff,
    *,
    payload: Any,
    child: Callable[[Any], Awaitable[Any]],
    output_slot: Slot,
    summary: str,
    source: str,
    kind: str = "text",
    score: float | None = None,
) -> HandoffResult:
    """One complete round trip, with the child treated as an opaque callable."""

    hydration = await handoff.outbound(payload)
    output = await child(hydration.payload)
    envelope = await handoff.inbound(
        slot=output_slot,
        output=output,
        summary=summary,
        source=source,
        kind=kind,
        score=score,
    )
    return HandoffResult(
        payload=hydration.payload, hydration=hydration, envelope=envelope
    )
