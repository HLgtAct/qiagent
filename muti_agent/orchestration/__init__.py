"""Declarative multi-agent orchestration.

Module map:

* ``specs``   -- keyed child specs, lanes, plans and result envelopes
* ``engine``  -- runs.run / runs.all / runs.lanes with one deadline
* ``presets`` -- parallel research, parallel review, review loop, council
"""

from .engine import DEFAULT_MAX_CHILDREN, WorkflowEngine, WorkflowSession
from .presets import (
    ADVISOR_SCHEMA,
    DEFAULT_RESEARCH_ANGLES,
    DEFAULT_REVIEW_ANGLES,
    REVIEW_SCHEMA,
    CouncilReport,
    ResearchAngle,
    ResearchReport,
    ReviewAngle,
    ReviewCounts,
    ReviewLoopReport,
    ReviewReport,
    council,
    parallel_research,
    parallel_review,
    review_loop,
)
from .specs import (
    AllStep,
    ChildOutcome,
    ChildSpec,
    LaneResult,
    LaneSpec,
    LanesStep,
    RunStep,
    WorkflowLimitError,
    WorkflowPlan,
    WorkflowResult,
    WorkflowValidationError,
)

__all__ = [
    "ADVISOR_SCHEMA",
    "AllStep",
    "ChildOutcome",
    "ChildSpec",
    "CouncilReport",
    "DEFAULT_MAX_CHILDREN",
    "DEFAULT_RESEARCH_ANGLES",
    "DEFAULT_REVIEW_ANGLES",
    "LaneResult",
    "LaneSpec",
    "LanesStep",
    "REVIEW_SCHEMA",
    "ResearchAngle",
    "ResearchReport",
    "ReviewAngle",
    "ReviewCounts",
    "ReviewLoopReport",
    "ReviewReport",
    "RunStep",
    "WorkflowEngine",
    "WorkflowLimitError",
    "WorkflowPlan",
    "WorkflowResult",
    "WorkflowSession",
    "WorkflowValidationError",
    "council",
    "parallel_research",
    "parallel_review",
    "review_loop",
]
