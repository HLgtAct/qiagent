"""Tests for the child-agent runtime: delegation, runner, retries, tracing."""

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from observability.tracing import MemorySpanSink, SpanExporter, set_default_exporter

from muti_agent.agents import AgentRegistry
from muti_agent.core import (
    AgentDefinition,
    DispatchRequest,
    EventBus,
    FunctionTool,
    InMemoryArtifactStore,
    LLMResponse,
    Principal,
    RuntimeConfig,
    ScriptedLLM,
    SharedState,
    SubAgentResult,
    ToolCall,
    ToolContext,
    ToolRegistry,
    ToolResult,
    Usage,
)
from muti_agent.core.config import BudgetLimit, Limits, UsageBudget
from muti_agent.runtime import (
    Deadline,
    ErrorKind,
    NoopTracer,
    ObservabilityTracer,
    RetryingLLM,
    RunControl,
    SubAgentTool,
    classify_exception,
)
from muti_agent.runtime.runner import ChildAgentRunner


def _principal(roles=("developer",)) -> Principal:
    return Principal(user_id="u-1", roles=frozenset(roles))


def _agent(
    name: str = "echoer",
    *,
    requires_mutation_evidence: bool = False,
    acceptance_role: str = "read-only",
) -> AgentDefinition:
    return AgentDefinition(
        name=name,
        description="【何时调用】测试时调用。 【何时不调用】非测试时不要调用。",
        system_prompt="你是测试子 Agent。",
        tools=("echo", "fail"),
        acceptance_role=acceptance_role,
        requires_mutation_evidence=requires_mutation_evidence,
    )


async def _echo(arguments, context):
    return ToolResult(content=f"echo:{arguments.get('q', '')}")


async def _fail(arguments, context):
    return ToolResult(content="boom", is_error=True)


def _tool_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        FunctionTool(
            name="echo",
            description="echo",
            parameters={
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
            },
            handler=_echo,
        )
    )
    registry.register(
        FunctionTool(
            name="fail",
            description="fail",
            parameters={"type": "object", "properties": {}},
            handler=_fail,
        )
    )
    return registry


def _context(tracer=None, depth: int = 0) -> ToolContext:
    return ToolContext(
        principal=_principal(),
        session_id="s-1",
        trace_id="trace-test",
        span_id=None,
        depth=depth,
        state=SharedState(),
        store=InMemoryArtifactStore(),
        events=EventBus(),
        tracer=tracer or NoopTracer(),
    )


def _request(agent_name: str, **overrides) -> DispatchRequest:
    data = {
        "agent": agent_name,
        "task_objective": "do it",
        "expected_output": "text",
        "trace_id": "trace-test",
        "timeout_sec": 1.0,
    }
    data.update(overrides)
    return DispatchRequest(**data)


def _runner(
    provider,
    *,
    config: RuntimeConfig | None = None,
    tracer=None,
    agent: AgentDefinition | None = None,
    tools: ToolRegistry | None = None,
):
    agent = agent or _agent()
    registry = AgentRegistry()
    registry.register(agent)
    runner = ChildAgentRunner(
        llm=provider,
        registry=registry,
        tool_registry=tools or _tool_registry(),
        config=config or RuntimeConfig(),
        tracer=tracer or NoopTracer(),
        events=EventBus(),
        store=InMemoryArtifactStore(),
        state=SharedState(),
    )
    return runner, agent


class _EchoDispatcher:
    async def run(self, request, *, principal, session_id):
        return SubAgentResult.success(
            "ok", trace_id=request.trace_id, agent=request.agent
        )


class _SleepDispatcher:
    async def run(self, request, *, principal, session_id):
        await asyncio.sleep(1.0)
        return SubAgentResult.success("late")


class DelegationTest(unittest.IsolatedAsyncioTestCase):
    def _tool(self, *, config=None, dispatcher=None) -> SubAgentTool:
        return SubAgentTool(
            _agent(),
            dispatcher or _EchoDispatcher(),
            config or RuntimeConfig(),
            EventBus(),
            NoopTracer(),
        )

    async def test_depth_guard(self):
        tool = self._tool(config=RuntimeConfig(limits=Limits(max_depth=0)))
        result = await tool.dispatch(
            task_objective="x",
            expected_output="y",
            context_summary="",
            context=_context(depth=0),
        )
        self.assertEqual(result.error_code, "MAX_DEPTH_EXCEEDED")

    async def test_missing_parameters(self):
        result = await self._tool().dispatch(
            task_objective="",
            expected_output="",
            context_summary="",
            context=_context(),
        )
        self.assertEqual(result.error_code, "INVALID_REQUEST")

    async def test_timeout(self):
        tool = self._tool(
            config=RuntimeConfig(limits=Limits(child_timeout_sec=0.02)),
            dispatcher=_SleepDispatcher(),
        )
        result = await tool.dispatch(
            task_objective="x",
            expected_output="y",
            context_summary="",
            context=_context(),
        )
        self.assertEqual(result.error_code, "SUB_AGENT_TIMEOUT")
        self.assertEqual(result.child_status, "timed_out")

    async def test_expired_deadline(self):
        result = await self._tool().dispatch(
            task_objective="x",
            expected_output="y",
            context_summary="",
            context=_context(),
            deadline=Deadline.after(0),
        )
        self.assertEqual(result.error_code, "DEADLINE_EXCEEDED")


class RunnerTest(unittest.IsolatedAsyncioTestCase):
    async def test_success_with_tool_call(self):
        provider = ScriptedLLM(
            responses=[
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(id="c1", name="echo", arguments={"q": "x"}),
                    ),
                    usage=Usage(input_tokens=3, output_tokens=1),
                ),
                LLMResponse(
                    content="done", usage=Usage(input_tokens=2, output_tokens=2)
                ),
            ]
        )
        runner, agent = _runner(provider)
        result = await runner.run(
            _request(agent.name), principal=_principal(), session_id="s-1"
        )
        self.assertTrue(result.is_success, result.summary)
        self.assertEqual(result.summary, "done")
        self.assertEqual(result.usage.turns, 2)
        self.assertEqual(result.usage.tool_calls, 1)
        self.assertEqual(result.usage.input_tokens, 5)
        self.assertEqual(result.usage.output_tokens, 3)

    async def test_requires_mutation_evidence(self):
        agent = _agent(requires_mutation_evidence=True, acceptance_role="writer")
        runner, _ = _runner(
            ScriptedLLM(responses=[LLMResponse(content="done")]), agent=agent
        )
        result = await runner.run(
            _request(agent.name), principal=_principal(), session_id="s-1"
        )
        self.assertEqual(result.error_code, "NO_MUTATION_EVIDENCE")
        self.assertEqual(result.child_status, "acceptance_failed")

    async def test_structured_output_invalid(self):
        runner, agent = _runner(
            ScriptedLLM(responses=[LLMResponse(content="not json")])
        )
        result = await runner.run(
            _request(agent.name, output_schema={"type": "object"}),
            principal=_principal(),
            session_id="s-1",
        )
        self.assertEqual(result.error_code, "STRUCTURED_OUTPUT_FAILED")
        self.assertEqual(result.child_status, "structured_output_failed")

    async def test_structured_output_valid_json_must_satisfy_schema(self):
        schema = {
            "type": "object", "properties": {
                "summary": {"type": "string"},
                "items": {"type": "array", "items": {"type": "integer"}},
            }, "required": ["summary", "items"], "additionalProperties": False,
        }
        for content in ('{}', '{"summary": 1, "items": []}',
                        '{"summary": "ok", "items": [true]}',
                        '{"summary": "ok", "items": [], "extra": 1}'):
            with self.subTest(content=content):
                runner, agent = _runner(ScriptedLLM(responses=[LLMResponse(content=content)]))
                result = await runner.run(_request(agent.name, output_schema=schema),
                                          principal=_principal(), session_id="s-1")
                self.assertEqual(result.error_code, "STRUCTURED_OUTPUT_FAILED")
        runner, agent = _runner(ScriptedLLM(responses=[LLMResponse(content='{"summary": "ok", "items": [1]}')]))
        result = await runner.run(_request(agent.name, output_schema=schema), principal=_principal(), session_id="s-1")
        self.assertTrue(result.is_complete)
        self.assertEqual(result.structured_output["items"], [1])

    async def test_unsupported_output_schema_is_not_silently_accepted(self):
        runner, agent = _runner(ScriptedLLM(responses=[LLMResponse(content='{"count": 1}')]))
        result = await runner.run(_request(agent.name, output_schema={"type": "object", "const": {"count": 2}}),
                                  principal=_principal(), session_id="s-1")
        self.assertEqual(result.error_code, "STRUCTURED_OUTPUT_FAILED")

    async def test_child_clarification_is_machine_readable(self):
        runner, agent = _runner(ScriptedLLM(responses=[LLMResponse(content="", tool_calls=(
            ToolCall("q1", "request_clarification", {"missing_info": "Which file?"}),
        ))]))
        result = await runner.run(_request(agent.name), principal=_principal(), session_id="s-1")
        self.assertEqual(result.status, "need_clarification")
        self.assertEqual(result.missing_info, "Which file?")

    async def test_runner_timeout(self):
        class SlowProvider:
            async def complete(
                self, messages, *, tools=(), model=None, temperature=0.0
            ):
                await asyncio.sleep(1.0)
                return LLMResponse(content="late")

        runner, agent = _runner(
            SlowProvider(),
            config=RuntimeConfig(
                limits=Limits(child_timeout_sec=0.02, max_retries=0)
            ),
        )
        result = await runner.run(
            _request(agent.name), principal=_principal(), session_id="s-1"
        )
        self.assertEqual(result.error_code, "SUB_AGENT_TIMEOUT")
        self.assertEqual(result.child_status, "timed_out")

    async def test_tool_error_marks_span_and_loop_recovers(self):
        sink = MemorySpanSink()
        exporter = SpanExporter(sink, flush_interval=0.01)
        exporter.start()
        set_default_exporter(exporter)
        self.addCleanup(set_default_exporter, None)

        provider = ScriptedLLM(
            responses=[
                LLMResponse(
                    content="",
                    tool_calls=(ToolCall(id="c1", name="fail", arguments={}),),
                ),
                LLMResponse(content="recovered"),
            ]
        )
        runner, agent = _runner(provider, tracer=ObservabilityTracer())
        result = await runner.run(
            _request(agent.name), principal=_principal(), session_id="s-1"
        )
        await exporter.aclose()

        self.assertTrue(result.is_success, result.summary)
        spans = {span.name: span for span in sink.spans}
        self.assertEqual(spans["tool.fail"].status, "ERROR")
        self.assertEqual(spans["child.run"].status, "OK")
        self.assertEqual(
            spans["tool.fail"].parent_span_id, spans["child.run"].span_id
        )
        self.assertEqual(
            spans["llm.complete"].parent_span_id, spans["child.run"].span_id
        )


class _ProviderError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"status {status_code}")
        self.status_code = status_code


class _FlakyProvider:
    def __init__(self, failures: int, error: Exception) -> None:
        self.failures = failures
        self.error = error
        self.calls = 0

    async def complete(self, messages, *, tools=(), model=None, temperature=0.0):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return LLMResponse(content="ok")


async def _no_sleep(delay: float) -> None:
    return None


class RetryTest(unittest.IsolatedAsyncioTestCase):
    def test_error_classification(self):
        self.assertEqual(classify_exception(_ProviderError(429)).kind, ErrorKind.QUOTA)
        self.assertEqual(classify_exception(_ProviderError(503)).kind, ErrorKind.RETRY)
        self.assertEqual(classify_exception(_ProviderError(400)).kind, ErrorKind.FATAL)
        self.assertFalse(classify_exception(asyncio.CancelledError()).retryable)

    async def test_retries_transient_then_succeeds(self):
        provider = _FlakyProvider(2, _ProviderError(503))
        llm = RetryingLLM(
            provider, max_attempts=3, base_delay=0.0, sleep=_no_sleep
        )
        response = await llm.complete([])
        self.assertEqual(response.content, "ok")
        self.assertEqual(provider.calls, 3)

    async def test_does_not_retry_fatal(self):
        provider = _FlakyProvider(1, _ProviderError(400))
        llm = RetryingLLM(
            provider, max_attempts=3, base_delay=0.0, sleep=_no_sleep
        )
        with self.assertRaises(_ProviderError):
            await llm.complete([])
        self.assertEqual(provider.calls, 1)


class DeadlineTest(unittest.TestCase):
    def test_child_deadline_shortens_and_expiry(self):
        deadline = Deadline.after(10)
        child = deadline.child(1)
        self.assertLess(child.remaining(), deadline.remaining())
        self.assertTrue(Deadline.after(0).expired())


class WorkspaceSearchTest(unittest.TestCase):
    def test_walked_files_are_checked_against_workspace_boundary(self):
        from muti_agent.runtime.workspace_tools import _search_text

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            workspace = root / "workspace"
            workspace.mkdir()
            outside = root / "outside.txt"
            outside.write_text("boundary-marker", encoding="utf-8")
            link = workspace / "link.txt"
            link.write_text("boundary-marker", encoding="utf-8")
            resolve = Path.resolve

            def resolve_link(path, *args, **kwargs):
                return outside if path == link else resolve(path, *args, **kwargs)

            with patch.object(Path, "resolve", resolve_link):
                result = _search_text(workspace, "boundary-marker", ".", "", 20)
            self.assertEqual(result, "no hits for 'boundary-marker'")

    def test_search_stops_walking_after_hit_limit(self):
        from muti_agent.runtime.workspace_tools import _search_text

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            file = root / "one.txt"
            file.write_text("marker", encoding="utf-8")

            def files(_):
                yield file
                raise AssertionError("search eagerly exhausted the directory walk")

            with patch("muti_agent.runtime.workspace_tools._walk_files", files):
                result = _search_text(root, "marker", ".", "", 1)
            self.assertIn("one.txt:1: marker", result)

    def test_skipped_directories_are_pruned_before_descent(self):
        from muti_agent.runtime.workspace_tools import _walk_files

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            skipped = root / "node_modules"
            skipped.mkdir()
            (skipped / "ignored.txt").write_text("marker", encoding="utf-8")
            kept = root / "kept.txt"
            kept.write_text("marker", encoding="utf-8")
            with patch.object(Path, "rglob", side_effect=AssertionError("unpruned recursive walk")):
                self.assertEqual(list(_walk_files(root)), [kept])


class HarnessAdoptionTest(unittest.IsolatedAsyncioTestCase):
    async def test_usage_budget_stops_before_the_next_llm_call(self):
        provider = ScriptedLLM(
            responses=[
                LLMResponse(
                    content="",
                    tool_calls=(ToolCall(id="c1", name="echo", arguments={"q": "x"}),),
                    usage=Usage(input_tokens=5),
                ),
                LLMResponse(content="must not be used"),
            ]
        )
        runner, agent = _runner(
            provider,
            config=RuntimeConfig(
                limits=Limits(max_retries=0),
                usage_budget=UsageBudget(
                    tokens=BudgetLimit(hard=1)
                ),
            ),
        )
        result = await runner.run(
            _request(agent.name), principal=_principal(), session_id="s-1"
        )

        self.assertFalse(result.is_success)
        self.assertEqual(result.error_code, "USAGE_BUDGET_EXHAUSTED")
        self.assertEqual(result.child_status, "tool_budget_exhausted")

    async def test_control_stop_is_applied_before_first_llm_call(self):
        provider = ScriptedLLM(
            responses=[LLMResponse(content="must not be used")]
        )
        runner, agent = _runner(provider)
        with tempfile.TemporaryDirectory() as tmp:
            control = RunControl(tmp)
            control.request_stop("operator stop")
            result = await runner.run(
                _request(agent.name),
                principal=_principal(),
                session_id="s-1",
                control=control,
            )

        self.assertEqual(result.error_code, "RUN_STOPPED")
        self.assertEqual(result.child_status, "cancelled")


if __name__ == "__main__":
    unittest.main()
