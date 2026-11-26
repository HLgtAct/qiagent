"""Redis key layout.

Every key carries ``{trace_id}`` as a hash tag so all keys of one request land
on the same Redis Cluster slot. That is what makes MULTI/EXEC and pipelines
usable across the five key kinds below.
"""

from __future__ import annotations

from muti_agent.blackboard.models import Slot


class BlackboardKeys:
    def __init__(self, trace_id: str) -> None:
        if not trace_id:
            raise ValueError("trace_id must be non-empty")
        # Braces are the cluster hash tag syntax; a colon would make the key
        # ambiguous when parsing index members by hand.
        if any(char in trace_id for char in "{}:"):
            raise ValueError("trace_id must not contain '{', '}' or ':'")
        self.trace_id = trace_id
        self.tag = f"{{{trace_id}}}"

    def seq(self, slot: Slot) -> str:
        return f"bb:{self.tag}:seq:{slot.ns}:{slot.key}"

    def data(self, slot: Slot) -> str:
        return f"bb:{self.tag}:data:{slot.ns}:{slot.key}"

    def rank(self, slot: Slot) -> str:
        return f"bb:{self.tag}:rank:{slot.ns}:{slot.key}"

    def lock(self, slot: Slot) -> str:
        return f"bb:{self.tag}:lock:{slot.ns}:{slot.key}"

    @property
    def index(self) -> str:
        return f"bb:{self.tag}:index"

    @property
    def plan_state(self) -> str:
        return f"bb:{self.tag}:plan_state"

    def all_slot_keys(self, slot: Slot) -> tuple[str, str, str, str]:
        return (self.data(slot), self.rank(slot), self.seq(slot), self.lock(slot))
