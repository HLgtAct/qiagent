"""Tests for declarative workflows and packaged orchestration presets."""

import unittest

from muti_agent.agents import AgentRegistry
from muti_agent.core import (
    AgentDefinition,
    EventBus,
    FunctionTool,
    InMemoryArtifactStore,
    LLMResponse,
    Principal,
    RuntimeConfig,
    SharedState,
    ToolRegistry,
    Usage,
)
from muti_agent.orchestration import (
    AllStep,
    ChildSpec,
    LaneSpec,
    RunStep,
    WorkflowEngine,
    WorkflowPlan,
    council,
    parallel_research,
    parallel_review,
    review_loop,
)
from muti_agent.runtime import ChildAgentRunner, NoopTracer

REVIEW_P1 = {
    "verdict": "OK_WITH_NOTES",
    "p0": 0,
    "p1": 1,
    "p2": 1,
    "findings": [
        {
            "severity": "P1",
            "summary": "guard is missing",
            "evidence": "a.py:10",
            "fix": "add a guard",
        },
        {
            "severity": "P2",
            "summary": "naming could be clearer",
            "evidence": "a.py:20",
            "fix": "rename",
        },
    ],
    "notes": "one fix worth doing now",
}
REVIEW_CLEAN = {
    "verdict": "OK",
    "p0": 0,
    "p1": 0,
    "p2": 0,
    "findings": [],
    "notes": "clean",
}
REVIEW_P0 = {
    "verdict": "BLOCK",
    "p0": 1,
    "p1": 0,
    "p2": 0,
    "findings": [
        {
            "severity": "P0",
            "summary": "data loss",
            "evidence": "b.py:7",
            "fix": "requires a product decision",
        }
    ],
    "notes": "owner decision required",
}


def _review_response(payload) -> LLMResponse:
    import json

    return LLMResponse(content=json.dumps(payload, ensure_ascii=False))


class KeywordLLM:
    """Route responses by markers in the system prompt plus user text."""

    def __init__(self) -> None:
        self.routes: list[tuple[tuple[str, ...], list[LLMResponse]]] = []
        self.calls: list[tuple[str, list]] = []
        self.hits: dict[str, int] = {}

    def add(
        self,
        markers: tuple[str, ...],
        response: LLMResponse,
        *,
        repeat: int = 1,
        label: str | None = None,
    ) -> None:
        self.routes.append(
            (markers, [response for _ in range(repeat)], label or "|".join(markers))
        )

    def calls_for(self, marker: str) -> list[list]:
        return [
            messages
            for system, messages in self.calls
            if marker in system
        ]

    async def complete(self, messages, *, tools=(), model=None, temperature=0.0):
        system = messages[0].content
        text = "\n".join(str(message.content) for message in messages)
        self.calls.append((system, list(messages)))
        for markers, queue, label in self.routes:
            if all(marker in text for marker in markers):
                self.hits[label] = self.hits.get(label, 0) + 1
                if not queue:
                    raise AssertionError(f"no response left for {label!r}")
                if len(queue) > 1:
                    return queue.pop(0)
                return queue[0]
        raise AssertionError(f"no route for prompt: {text[:160]}")


def _principal() -> Principal:
    return Principal(user_id="u-1", roles=frozenset({"developer"}))


def _agent(name: str, marker: str, *, context: str = "fresh") -> AgentDefinition:
    return AgentDefinition(
        name=name,
        description="【何时调用】测试时调用。 【何时不调用】非测试时不要调用。",
        system_prompt=f"{marker} 你是{name}，只做测试分配的工作。",
        tools=("echo",),
        context=context,
    )


def _echo_tool() -> FunctionTool:
    async def handler(arguments, context):
        return f"echo:{arguments.get('q', '')}"

    return FunctionTool(
        name="echo",
        description="echo",
        parameters={
            "type": "object",
            "properties": {"q": {"type": "string"}},
        },
        handler=handler,
    )


def _engine(provider, agents) -> WorkflowEngine:
    registry = AgentRegistry()
    for agent in agents:
        registry.register(agent)
    tool_registry = ToolRegistry()
    tool_registry.register(_echo_tool())
    config = RuntimeConfig()
    runner = ChildAgentRunner(
        llm=provider,
        registry=registry,
        tool_registry=tool_registry,
        config=config,
        tracer=NoopTracer(),
        events=EventBus(),
        store=InMemoryArtifactStore(),
        state=SharedState(),
    )
    return WorkflowEngine(
        runner=runner,
        registry=registry,
        tool_registry=tool_registry,
        config=config,
        tracer=NoopTracer(),
        events=EventBus(),
        store=InMemoryArtifactStore(),
        state=SharedState(),
    )


def _research_engine(provider) -> WorkflowEngine:
    return _engine(
        provider,
        [_agent("researcher", "researcher-agent"), _agent("scout", "scout-agent")],
    )


def _review_engine(provider) -> WorkflowEngine:
    return _engine(provider, [_agent("reviewer", "reviewer-agent")])


def _loop_engine(provider) -> WorkflowEngine:
    return _engine(
        provider,
        [_agent("reviewer", "reviewer-agent"), _agent("worker", "worker-agent")],
    )


class ParallelResearchTest(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_research_preserves_declared_order(self):
        provider = KeywordLLM()
        provider.add(
            ("researcher-agent", "外部证据"),
            LLMResponse(
                content="external-finding",
                usage=Usage(input_tokens=2, output_tokens=1),
            ),
        )
        provider.add(
            ("scout-agent", "本地代码上下文"),
            LLMResponse(content="local-finding"),
        )
        provider.add(
            ("researcher-agent", "实践权衡"),
            LLMResponse(content="tradeoff-finding"),
        )
        report = await parallel_research(
            _research_engine(provider),
            task="compare vector stores",
            principal=_principal(),
            session_id="s-1",
        )
        self.assertTrue(report.ok)
        self.assertEqual(
            [item.key for item in report.findings],
            ["external", "local", "tradeoffs"],
        )
        self.assertTrue(all(item.ok for item in report.findings))
        self.assertIn("external-finding", report.to_text())
        self.assertGreaterEqual(report.workflow.usage.input_tokens, 2)

    async def test_partial_failure_keeps_sibling_findings(self):
        provider = KeywordLLM()
        provider.add(
            ("researcher-agent", "外部证据"),
            LLMResponse(content="external-finding"),
        )
        provider.add(("scout-agent", "本地代码上下文"), LLMResponse(content=""))
        provider.add(
            ("researcher-agent", "实践权衡"),
            LLMResponse(content="tradeoff-finding"),
        )
        report = await parallel_research(
            _research_engine(provider),
            task="compare vector stores",
            principal=_principal(),
            session_id="s-1",
        )
        self.assertFalse(report.ok)
        self.assertEqual(len(report.findings), 3)
        self.assertEqual([item.key for item in report.failures], ["local"])
        self.assertEqual(report.workflow.terminal, "partial")
        self.assertEqual(
            report.findings[1].error_code, "EMPTY_RESPONSE"
        )

    async def test_child_limit_fails_before_launch(self):
        provider = KeywordLLM()
        report = await parallel_research(
            _research_engine(provider),
            task="too many",
            principal=_principal(),
            session_id="s-1",
            max_children=1,
        )
        self.assertFalse(report.ok)
        self.assertEqual(report.workflow.failure_kind, "validation")
        self.assertEqual(provider.calls, [])


class ParallelReviewTest(unittest.IsolatedAsyncioTestCase):
    async def test_structured_reviews_aggregate_counts(self):
        provider = KeywordLLM()
        provider.add(
            ("reviewer-agent", "正确性"),
            _review_response(REVIEW_P1),
        )
        provider.add(("reviewer-agent", "测试与验证"), _review_response(REVIEW_CLEAN))
        provider.add(
            ("reviewer-agent", "简洁与可维护性"), _review_response(REVIEW_CLEAN)
        )
        report = await parallel_review(
            _review_engine(provider),
            target="diff",
            principal=_principal(),
            session_id="s-1",
        )
        self.assertTrue(report.contract_ok)
        self.assertFalse(report.blocked)
        self.assertEqual(report.p1, 1)
        self.assertEqual(report.p2, 1)
        self.assertEqual(len(report.findings("P1")), 1)
        self.assertEqual(report.findings("P1")[0]["reviewer"], "correctness")

    async def test_prose_review_fails_the_json_contract(self):
        provider = KeywordLLM()
        provider.add(("reviewer-agent", "正确性"), LLMResponse(content="looks fine"))
        provider.add(("reviewer-agent", "测试与验证"), _review_response(REVIEW_CLEAN))
        provider.add(
            ("reviewer-agent", "简洁与可维护性"), _review_response(REVIEW_CLEAN)
        )
        report = await parallel_review(
            _review_engine(provider),
            target="diff",
            principal=_principal(),
            session_id="s-1",
        )
        self.assertFalse(report.contract_ok)
        self.assertEqual(
            report.failures[0].error_code, "STRUCTURED_OUTPUT_FAILED"
        )


class ReviewLoopTest(unittest.IsolatedAsyncioTestCase):
    async def test_loop_fixes_p1_then_stops_clean(self):
        class RoundLLM(KeywordLLM):
            async def complete(
                self, messages, *, tools=(), model=None, temperature=0.0
            ):
                system = messages[0].content
                text = "\n".join(str(message.content) for message in messages)
                if "reviewer-agent" in system:
                    self.calls.append((system, list(messages)))
                    if "第 2 轮" in text:
                        return _review_response(REVIEW_CLEAN)
                    return _review_response(REVIEW_P1)
                if "worker-agent" in system:
                    self.calls.append((system, list(messages)))
                    return LLMResponse(content="fixed")
                raise AssertionError(f"no route for {text[:120]}")

        provider = RoundLLM()
        report = await review_loop(
            _loop_engine(provider),
            task="review the change",
            principal=_principal(),
            session_id="s-1",
            max_rounds=3,
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.stop_reason, "clean")
        self.assertEqual(len(report.rounds), 2)
        self.assertEqual(len(report.fixes), 1)
        self.assertEqual(
            sum(
                1
                for system, _ in provider.calls
                if "worker-agent" in system
            ),
            1,
        )

    async def test_p0_stops_for_approval_without_fix(self):
        provider = KeywordLLM()
        provider.add(("reviewer-agent", "正确性"), _review_response(REVIEW_P0))
        provider.add(("reviewer-agent", "测试与验证"), _review_response(REVIEW_CLEAN))
        provider.add(
            ("reviewer-agent", "简洁与可维护性"), _review_response(REVIEW_CLEAN)
        )
        report = await review_loop(
            _loop_engine(provider),
            task="review the change",
            principal=_principal(),
            session_id="s-1",
            max_rounds=3,
        )
        self.assertFalse(report.ok)
        self.assertTrue(report.needs_approval)
        self.assertEqual(report.stop_reason, "blocked")
        self.assertEqual(report.fixes, ())
        self.assertEqual(provider.calls_for("worker-agent"), [])


class CouncilTest(unittest.IsolatedAsyncioTestCase):
    async def test_two_passes_with_curated_packet_and_memo(self):
        provider = KeywordLLM()
        first = {
            "position": "use option A",
            "evidence": ["benchmark"],
            "risks": ["migration"],
            "confidence": 0.7,
        }
        second = {
            "position": "stay with A but add a guard",
            "evidence": ["peer summary"],
            "risks": ["scope"],
            "confidence": 0.8,
        }
        provider.add(
            ("council_a-agent", "第 1 轮"),
            _review_response(first),
        )
        provider.add(
            ("council_a-agent", "第 2 轮"),
            _review_response(second),
        )
        provider.add(
            ("council_b-agent", "第 1 轮"),
            _review_response(first),
        )
        provider.add(
            ("council_b-agent", "第 2 轮"),
            _review_response(second),
        )
        provider.add(("oracle-agent", "备忘录"), LLMResponse(content="memo-text"))
        engine = _engine(
            provider,
            [
                _agent("council_a", "council_a-agent"),
                _agent("council_b", "council_b-agent"),
                _agent("oracle", "oracle-agent"),
            ],
        )
        report = await council(
            engine,
            question="choose an option",
            principal=_principal(),
            session_id="s-1",
            advisors=("council_a", "council_b"),
            max_passes=2,
            chair="oracle",
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.advisors, ("council_a", "council_b"))
        self.assertEqual(len(report.passes), 2)
        self.assertIsNotNone(report.memo)
        self.assertEqual(report.memo.summary, "memo-text")
        second_pass_calls = provider.calls_for("council_a-agent")
        self.assertIn(
            "父级整理的匿名跨顾问材料",
            "\n".join(str(message.content) for message in second_pass_calls[1]),
        )
        self.assertIn("memo-text", report.to_text())

    async def test_unknown_advisor_fails_before_any_child(self):
        provider = KeywordLLM()
        engine = _engine(provider, [_agent("oracle", "oracle-agent")])
        report = await council(
            engine,
            question="q",
            principal=_principal(),
            session_id="s-1",
            advisors=("oracle", "missing"),
        )
        self.assertFalse(report.ok)
        self.assertEqual(report.workflow.failure_kind, "validation")
        self.assertEqual(provider.calls, [])


class WorkflowPrimitiveTest(unittest.IsolatedAsyncioTestCase):
    async def test_lanes_block_only_the_failing_lane(self):
        provider = KeywordLLM()
        provider.add(("scout-agent", "api"), LLMResponse(content="api-plan"))
        provider.add(("scout-agent", "ui"), LLMResponse(content=""))
        provider.add(
            ("reviewer-agent", "api-plan"), LLMResponse(content="api-ok")
        )
        engine = _engine(
            provider,
            [_agent("scout", "scout-agent"), _agent("reviewer", "reviewer-agent")],
        )
        lanes = (
            LaneSpec(
                "api",
                (
                    ChildSpec("plan", "scout", "api plan"),
                    ChildSpec(
                        "review",
                        "reviewer",
                        "review api",
                        use_previous=True,
                    ),
                ),
            ),
            LaneSpec(
                "ui",
                (
                    ChildSpec("plan", "scout", "ui plan"),
                    ChildSpec("review", "reviewer", "review ui"),
                ),
            ),
        )
        async with engine.workflow(
            "lanes_test",
            principal=_principal(),
            session_id="s-1",
        ) as session:
            results = await session.run_lanes(lanes)
            workflow = await session.finish()

        self.assertEqual([lane.key for lane in results], ["api", "ui"])
        api, ui = results
        self.assertEqual(api.status, "completed")
        self.assertEqual(ui.status, "failed")
        self.assertEqual(ui.failed_stage, "ui.plan")
        self.assertTrue(ui.stages[1].skipped)
        self.assertIsNotNone(api.stage("review"))
        self.assertIsNone(api.stage("missing"))
        self.assertEqual(workflow.terminal, "partial")
        self.assertFalse(workflow.ok)

    async def test_static_plan_executes_in_order_and_passes_previous(self):
        provider = KeywordLLM()
        provider.add(("scout-agent", "scan"), LLMResponse(content="scan-output"))
        provider.add(
            ("reviewer-agent", "scan-output"), LLMResponse(content="review-output")
        )
        engine = _engine(
            provider,
            [_agent("scout", "scout-agent"), _agent("reviewer", "reviewer-agent")],
        )
        plan = WorkflowPlan.from_dict(
            {
                "name": "static",
                "task": "goal",
                "steps": [
                    {
                        "type": "run",
                        "child": {
                            "key": "scan",
                            "agent": "scout",
                            "task": "scan the repo",
                        },
                    },
                    {
                        "type": "all",
                        "children": [
                            {
                                "key": "review",
                                "agent": "reviewer",
                                "task": "review it",
                                "use_previous": True,
                            }
                        ],
                    },
                ],
            }
        )
        self.assertEqual(
            [type(step) for step in plan.steps], [RunStep, AllStep]
        )
        result = await engine.run_plan(
            plan, principal=_principal(), session_id="s-1"
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.child("scan").summary, "scan-output")
        self.assertEqual(result.child("review").summary, "review-output")
        review_call = provider.calls_for("reviewer-agent")[0]
        self.assertIn(
            "scan-output",
            "\n".join(str(message.content) for message in review_call),
        )

    async def test_plan_preflight_rejects_unknown_agent(self):
        provider = KeywordLLM()
        engine = _engine(provider, [_agent("scout", "scout-agent")])
        plan = WorkflowPlan(
            name="bad",
            steps=(
                RunStep(ChildSpec("scan", "missing", "scan")),
            ),
        )
        result = await engine.run_plan(
            plan, principal=_principal(), session_id="s-1"
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.failure_kind, "validation")
        self.assertIn("unknown agent", result.error)
        self.assertEqual(provider.calls, [])

    async def test_duplicate_lane_stage_keys_are_allowed_across_lanes(self):
        provider = KeywordLLM()
        provider.add(("scout-agent", "a"), LLMResponse(content="a"))
        provider.add(("scout-agent", "b"), LLMResponse(content="b"))
        engine = _engine(provider, [_agent("scout", "scout-agent")])
        lanes = (
            LaneSpec("one", (ChildSpec("plan", "scout", "a"),)),
            LaneSpec("two", (ChildSpec("plan", "scout", "b"),)),
        )
        async with engine.workflow(
            "lanes_unique", principal=_principal(), session_id="s-1"
        ) as session:
            results = await session.run_lanes(lanes)
            await session.finish()
        self.assertTrue(all(lane.ok for lane in results))
        self.assertEqual(
            [lane.stages[0].key for lane in results],
            ["one.plan", "two.plan"],
        )


if __name__ == "__main__":
    unittest.main()
