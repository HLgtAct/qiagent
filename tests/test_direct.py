"""Tests for the direct main-agent loop and parallel dispatch."""

import asyncio
import tempfile
import unittest
from dataclasses import replace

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
    SubAgentResult,
    TaskGoal,
    ToolCall,
    ToolRegistry,
    Usage,
    UserRequest,
)
from muti_agent.core.config import Limits
from muti_agent.runtime import (
    ChildAgentRunner,
    DirectOrchestrator,
    NoopTracer,
    RunRegistry,
)

MAIN_MARKER = "You are the main agent"


class RoutingLLM:
    """Route responses by a marker in the system prompt, with per-marker queues."""

    def __init__(self) -> None:
        self.routes: dict[str, list[LLMResponse]] = {}
        self.calls: dict[str, int] = {}
        self.message_log: list[tuple[str, list]] = []

    def add(self, marker: str, *responses: LLMResponse) -> None:
        self.routes[marker] = list(responses)

    def messages_for(self, marker: str) -> list[list]:
        return [
            messages
            for system, messages in self.message_log
            if marker in system
        ]

    async def complete(self, messages, *, tools=(), model=None, temperature=0.0):
        system = messages[0].content
        self.message_log.append((system, list(messages)))
        for marker, queue in self.routes.items():
            if marker in system:
                self.calls[marker] = self.calls.get(marker, 0) + 1
                if not queue:
                    raise AssertionError(f"no response left for {marker!r}")
                if len(queue) > 1:
                    return queue.pop(0)
                return queue[0]
        raise AssertionError(f"no route for prompt: {system[:80]}")


def _principal() -> Principal:
    return Principal(user_id="u-1", roles=frozenset({"developer"}))


def _user(text: str = "hi") -> UserRequest:
    return UserRequest(text=text, session_id="s-1", principal=_principal())


def _agent(name: str, tools=("echo",)) -> AgentDefinition:
    return AgentDefinition(
        name=name,
        description="【何时调用】测试时调用。 【何时不调用】非测试时不要调用。",
        system_prompt=f"{name}-agent 你是专职子 Agent，只做{name}的工作。",
        tools=tools,
    )


def _dispatch(
    agent: str,
    call_id: str = "d1",
    *,
    objective: str = "do it",
    expected: str = "text",
    context_summary: str = "history",
) -> ToolCall:
    return ToolCall(
        id=call_id,
        name=f"dispatch_{agent}",
        arguments={
            "task_objective": objective,
            "expected_output": expected,
            "context_summary": context_summary,
        },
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


def _clock_tool() -> FunctionTool:
    async def handler(arguments, context):
        return "clock-result"

    return FunctionTool(
        name="clock",
        description="clock",
        parameters={"type": "object", "properties": {}},
        handler=handler,
    )


def _orchestrator(
    provider,
    *,
    agents=(),
    tools=(),
    main_tools=(),
    config: RuntimeConfig | None = None,
) -> DirectOrchestrator:
    registry = AgentRegistry()
    for agent in agents:
        registry.register(agent)
    tool_registry = ToolRegistry()
    for tool in tools:
        tool_registry.register(tool)
    return DirectOrchestrator(
        llm=provider,
        registry=registry,
        tool_registry=tool_registry,
        config=config or RuntimeConfig(),
        tracer=NoopTracer(),
        events=EventBus(),
        store=InMemoryArtifactStore(),
        state=SharedState(),
        main_tools=main_tools,
    )


def _background_orchestrator(provider, root):
    agent = _agent("scout")
    registry = AgentRegistry()
    registry.register(agent)
    tool_registry = ToolRegistry()
    tool_registry.register(_echo_tool())
    config = RuntimeConfig()
    tracer = NoopTracer()
    events = EventBus()
    store = InMemoryArtifactStore()
    state = SharedState()
    runner = ChildAgentRunner(
        llm=provider,
        registry=registry,
        tool_registry=tool_registry,
        config=config,
        tracer=tracer,
        events=events,
        store=store,
        state=state,
    )
    runs = RunRegistry(runner, root)
    orchestrator = DirectOrchestrator(
        llm=provider,
        registry=registry,
        tool_registry=tool_registry,
        config=config,
        tracer=tracer,
        events=events,
        store=store,
        state=state,
        runner=runner,
        runs=runs,
        background=True,
    )
    return orchestrator, runs


class DirectTest(unittest.IsolatedAsyncioTestCase):
    async def test_direct_answer_without_agents(self):
        provider = RoutingLLM()
        provider.add(
            MAIN_MARKER,
            LLMResponse(content="hello", usage=Usage(output_tokens=1)),
        )
        response = await _orchestrator(provider).handle(_user())
        self.assertEqual(response.text, "hello")
        self.assertEqual(response.results, ())
        self.assertEqual(response.turns, 1)
        self.assertEqual(response.usage.output_tokens, 1)

    async def test_single_dispatch_and_synthesis(self):
        provider = RoutingLLM()
        provider.add(
            MAIN_MARKER,
            LLMResponse(
                content="",
                tool_calls=(_dispatch("scout"),),
                usage=Usage(input_tokens=5, output_tokens=2),
            ),
            LLMResponse(
                content="final", usage=Usage(input_tokens=6, output_tokens=3)
            ),
        )
        provider.add(
            "scout-agent",
            LLMResponse(
                content="found", usage=Usage(input_tokens=1, output_tokens=1)
            ),
        )
        orchestrator = _orchestrator(
            provider, agents=[_agent("scout")], tools=[_echo_tool()]
        )
        response = await orchestrator.handle(_user())
        self.assertEqual(response.text, "final")
        self.assertEqual(len(response.results), 1)
        self.assertEqual(response.results[0].agent, "scout")
        self.assertEqual(response.results[0].summary, "found")
        self.assertTrue(response.results[0].is_success)
        self.assertEqual(provider.calls["scout-agent"], 1)
        self.assertEqual(response.usage.input_tokens, 12)
        self.assertEqual(response.usage.output_tokens, 6)

    async def test_parallel_dispatch_preserves_order(self):
        provider = RoutingLLM()
        provider.add(
            MAIN_MARKER,
            LLMResponse(
                content="",
                tool_calls=(
                    _dispatch("scout", "d1"),
                    _dispatch("reviewer", "d2"),
                ),
            ),
            LLMResponse(content="merged"),
        )
        provider.add("scout-agent", LLMResponse(content="scout-ok"))
        provider.add("reviewer-agent", LLMResponse(content="reviewer-ok"))
        orchestrator = _orchestrator(
            provider,
            agents=[_agent("scout"), _agent("reviewer")],
            tools=[_echo_tool()],
        )
        response = await orchestrator.handle(_user())
        self.assertEqual(
            [result.agent for result in response.results],
            ["scout", "reviewer"],
        )
        self.assertEqual(provider.calls["scout-agent"], 1)
        self.assertEqual(provider.calls["reviewer-agent"], 1)

    async def test_unknown_tool_is_reported_to_the_model(self):
        provider = RoutingLLM()
        provider.add(
            MAIN_MARKER,
            LLMResponse(
                content="",
                tool_calls=(ToolCall(id="x1", name="nope", arguments={}),),
            ),
            LLMResponse(content="final"),
        )
        orchestrator = _orchestrator(provider)
        response = await orchestrator.handle(_user())
        self.assertEqual(response.text, "final")
        self.assertEqual(response.results, ())
        second_call = provider.messages_for(MAIN_MARKER)[1]
        self.assertTrue(
            any(
                message.role == "tool" and "未知或未授权工具" in message.content
                for message in second_call
            )
        )

    async def test_failed_child_must_be_visible_in_final_text(self):
        provider = RoutingLLM()
        provider.add(
            MAIN_MARKER,
            LLMResponse(
                content="", tool_calls=(_dispatch("scout"),)
            ),
            LLMResponse(content="all good"),
        )
        provider.add("scout-agent", LLMResponse(content=""))
        orchestrator = _orchestrator(
            provider, agents=[_agent("scout")], tools=[_echo_tool()]
        )
        response = await orchestrator.handle(_user())
        self.assertEqual(response.results[0].error_code, "EMPTY_RESPONSE")
        self.assertTrue(response.text.startswith("【未成功的子任务】"))
        self.assertIn("scout", response.text)
        self.assertIn("EMPTY_RESPONSE", response.text)

    async def test_preflight_rejects_missing_tool(self):
        provider = RoutingLLM()
        provider.add(
            MAIN_MARKER,
            LLMResponse(
                content="",
                tool_calls=(_dispatch("broken"),),
            ),
            LLMResponse(content="done"),
        )
        orchestrator = _orchestrator(
            provider,
            agents=[_agent("broken", tools=("missing",))],
            tools=[_echo_tool()],
        )
        response = await orchestrator.handle(_user())
        self.assertEqual(len(response.results), 1)
        self.assertEqual(response.results[0].error_code, "missing_tool")
        self.assertEqual(response.status, "failed")
        self.assertEqual(response.unmet_goals, ("d1",))
        self.assertIn("missing_tool", response.text)
        second_call = provider.messages_for(MAIN_MARKER)[1]
        self.assertTrue(
            any(
                message.role == "tool"
                and "unregistered tools" in message.content
                for message in second_call
            )
        )

    async def test_parallel_limit_and_overflow_message(self):
        provider = RoutingLLM()
        provider.add(
            MAIN_MARKER,
            LLMResponse(
                content="",
                tool_calls=(
                    _dispatch("scout", "d1"),
                    _dispatch("scout", "d2"),
                    _dispatch("scout", "d3"),
                ),
            ),
            LLMResponse(content="done"),
        )
        provider.add("scout-agent", LLMResponse(content="ok"))
        orchestrator = _orchestrator(
            provider,
            agents=[_agent("scout")],
            tools=[_echo_tool()],
            config=RuntimeConfig(
                limits=Limits(
                    max_parallel_dispatches_per_turn=2, max_handoffs=5
                )
            ),
        )
        response = await orchestrator.handle(_user())
        self.assertEqual(len(response.results), 3)
        self.assertEqual(response.status, "failed")
        self.assertEqual(response.results[2].error_code, "DISPATCH_LIMIT_EXCEEDED")
        self.assertEqual(provider.calls["scout-agent"], 2)
        second_call = provider.messages_for(MAIN_MARKER)[1]
        self.assertTrue(
            any(
                message.role == "tool"
                and "超过单轮并行派发上限" in message.content
                for message in second_call
            )
        )

    async def test_main_tool_execution(self):
        provider = RoutingLLM()
        provider.add(
            MAIN_MARKER,
            LLMResponse(
                content="",
                tool_calls=(ToolCall(id="t1", name="clock", arguments={}),),
            ),
            LLMResponse(content="done"),
        )
        orchestrator = _orchestrator(
            provider, main_tools=("clock",), tools=[_clock_tool()]
        )
        response = await orchestrator.handle(_user())
        self.assertEqual(response.text, "done")
        self.assertEqual(response.results, ())
        second_call = provider.messages_for(MAIN_MARKER)[1]
        self.assertTrue(
            any(
                message.role == "tool"
                and "clock-result" in message.content
                for message in second_call
            )
        )

    async def test_background_dispatch_then_bg_wait(self):
        provider = RoutingLLM()
        provider.add(
            MAIN_MARKER,
            LLMResponse(
                content="", tool_calls=(_dispatch("scout"),)
            ),
            LLMResponse(
                content="",
                tool_calls=(ToolCall(id="w1", name="bg_wait", arguments={}),),
            ),
            LLMResponse(content="done"),
        )
        provider.add("scout-agent", LLMResponse(content="scout-done"))
        with tempfile.TemporaryDirectory() as tmp:
            orchestrator, runs = _background_orchestrator(provider, tmp)
            response = await orchestrator.handle(_user())
            self.assertEqual(response.text, "done")
            self.assertEqual(len(response.results), 1)
            self.assertEqual(response.results[0].summary, "scout-done")
            self.assertEqual(response.background_runs, ())

            second_call = provider.messages_for(MAIN_MARKER)[1]
            self.assertTrue(
                any(
                    message.role == "tool"
                    and '"status": "running"' in message.content
                    and "run_id" in message.content
                    for message in second_call
                )
            )
            third_call = provider.messages_for(MAIN_MARKER)[2]
            self.assertTrue(
                any(
                    message.role == "tool" and "scout-done" in message.content
                    for message in third_call
                )
            )
            await runs.close()

    async def test_direct_agent_limit(self):
        provider = RoutingLLM()
        orchestrator = _orchestrator(
            provider,
            agents=[_agent("a1"), _agent("a2")],
            tools=[_echo_tool()],
            config=RuntimeConfig(direct_agent_limit=1),
        )
        response = await orchestrator.handle(_user())
        self.assertIn("超过 direct 模式上限", response.text)
        self.assertEqual(response.results, ())


class AcceptanceTest(unittest.IsolatedAsyncioTestCase):
    async def test_required_failure_is_visible_even_when_answer_names_agent(self):
        provider = RoutingLLM()
        provider.add(MAIN_MARKER, LLMResponse(content="", tool_calls=(_dispatch("scout"),)),
                     LLMResponse(content="scout finished successfully"))
        provider.add("scout-agent", LLMResponse(content=""))
        response = await _orchestrator(provider, agents=[_agent("scout")], tools=[_echo_tool()]).handle(_user())
        self.assertEqual(response.status, "failed")
        self.assertIn("EMPTY_RESPONSE", response.text)

    async def test_same_goal_recovers_with_another_agent(self):
        first = replace(_dispatch("broken", "d1"), arguments={
            **_dispatch("broken").arguments, "goal_id": "inspect",
        })
        second = replace(_dispatch("scout", "d2"), arguments={
            **_dispatch("scout").arguments, "goal_id": "inspect",
        })
        provider = RoutingLLM()
        provider.add(MAIN_MARKER, LLMResponse(content="", tool_calls=(first,)),
                     LLMResponse(content="", tool_calls=(second,)), LLMResponse(content="done"))
        provider.add("scout-agent", LLMResponse(content="verified"))
        orchestrator = _orchestrator(provider, agents=[_agent("broken", tools=("missing",)), _agent("scout")],
                                     tools=[_echo_tool()])
        response = await orchestrator.handle(_user())
        self.assertEqual(response.status, "success")
        self.assertEqual(response.unmet_goals, ())
        self.assertEqual(len(response.attempts), 2)
        self.assertIn("missing_tool", response.warnings[0])
        self.assertEqual(orchestrator.events.recent()[-1].payload["status"], "success")
        self.assertEqual(orchestrator.events.recent()[-1].type.value, "run_completed")

    async def test_auxiliary_failure_keeps_success_and_warning(self):
        call = replace(_dispatch("broken"), arguments={**_dispatch("broken").arguments, "required": False})
        provider = RoutingLLM()
        provider.add(MAIN_MARKER, LLMResponse(content="", tool_calls=(call,)), LLMResponse(content="done"))
        response = await _orchestrator(provider, agents=[_agent("broken", tools=("missing",))]).handle(_user())
        self.assertEqual(response.status, "success")
        self.assertTrue(response.warnings)
        self.assertIn("执行警告", response.text)

    async def test_declared_required_goal_cannot_be_demoted(self):
        call = replace(_dispatch("scout"), arguments={
            **_dispatch("scout").arguments, "goal_id": "inspect", "required": False,
        })
        provider = RoutingLLM()
        provider.add(MAIN_MARKER, LLMResponse(content="", tool_calls=(call,)), LLMResponse(content="done"))
        orchestrator = _orchestrator(provider, agents=[_agent("scout")], tools=[_echo_tool()])
        request = replace(_user(), goals=(TaskGoal("inspect", "do it", "text"),))
        response = await orchestrator.handle(request)
        self.assertEqual(response.status, "failed")
        self.assertEqual(response.results[0].error_code, "GOAL_CONTRACT_CHANGED")
        self.assertEqual(provider.calls.get("scout-agent", 0), 0)

    async def test_missing_declared_goal_is_not_success(self):
        provider = RoutingLLM()
        provider.add(MAIN_MARKER, LLMResponse(content="done"))
        response = await _orchestrator(provider).handle(replace(_user(), goals=(TaskGoal("verify"),)))
        self.assertEqual(response.status, "failed")
        self.assertEqual(response.unmet_goals, ("verify",))

    async def test_partial_delivery_requires_explicit_permission(self):
        for allowed, expected in ((False, "failed"), (True, "partial_success")):
            with self.subTest(allowed=allowed):
                provider = RoutingLLM()
                provider.add(MAIN_MARKER, LLMResponse(content="", tool_calls=(
                    _dispatch("scout", "d1"), _dispatch("broken", "d2"),
                )), LLMResponse(content="partial report"))
                provider.add("scout-agent", LLMResponse(content="verified"))
                orchestrator = _orchestrator(provider, agents=[_agent("scout"), _agent("broken", tools=("missing",))],
                                             tools=[_echo_tool()])
                response = await orchestrator.handle(replace(_user(), allow_partial=allowed))
                self.assertEqual(response.status, expected)
                self.assertEqual(response.unmet_goals, ("d2",))

    async def test_partial_child_is_not_full_success(self):
        class PartialRunner:
            async def run(self, request, *, principal, session_id):
                return SubAgentResult(status="partial_success", summary="incomplete", agent=request.agent)
        provider = RoutingLLM()
        provider.add(MAIN_MARKER, LLMResponse(content="", tool_calls=(_dispatch("scout"),)), LLMResponse(content="done"))
        orchestrator = _orchestrator(provider, agents=[_agent("scout")], tools=[_echo_tool()])
        orchestrator.runner = PartialRunner()
        response = await orchestrator.handle(_user())
        self.assertEqual(response.status, "failed")
        self.assertFalse(response.results[0].is_complete)

    async def test_schema_from_declared_goal_is_enforced(self):
        schema = {"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"]}
        call = replace(_dispatch("scout"), arguments={**_dispatch("scout").arguments, "goal_id": "inspect"})
        provider = RoutingLLM()
        provider.add(MAIN_MARKER, LLMResponse(content="", tool_calls=(call,)), LLMResponse(content="done"))
        provider.add("scout-agent", LLMResponse(content='{"count": "wrong"}'))
        response = await _orchestrator(provider, agents=[_agent("scout")], tools=[_echo_tool()]).handle(
            replace(_user(), goals=(TaskGoal("inspect", "do it", "text", output_schema=schema),)))
        self.assertEqual(response.status, "failed")
        self.assertEqual(response.results[0].error_code, "STRUCTURED_OUTPUT_FAILED")

    async def test_main_output_schema_is_enforced_without_changing_valid_json(self):
        schema = {"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"]}
        for text, expected in (('{"count": 2}', "success"), ('{"count": "bad"}', "failed")):
            provider = RoutingLLM()
            provider.add(MAIN_MARKER, LLMResponse(content=text))
            response = await _orchestrator(provider).handle(replace(_user(), output_schema=schema))
            self.assertEqual(response.status, expected)
            self.assertEqual(response.text, text)

    async def test_clarification_stops_other_tools_in_same_turn(self):
        calls = []
        async def handler(arguments, context):
            calls.append("called")
            return "changed"
        write = FunctionTool(name="write", description="write", parameters={"type": "object"},
                             handler=handler, mutation=True)
        provider = RoutingLLM()
        provider.add(MAIN_MARKER, LLMResponse(content="", tool_calls=(
            ToolCall("q1", "request_clarification", {"missing_info": "Which file?"}),
            ToolCall("w1", "write", {}),
        )))
        response = await _orchestrator(provider, main_tools=("write",), tools=[write]).handle(_user())
        self.assertEqual(response.status, "need_clarification")
        self.assertEqual(response.execution_status, "waiting")
        self.assertEqual(calls, [])

    async def test_background_required_task_is_pending_and_request_scoped(self):
        release = asyncio.Event()
        class SlowRunner:
            async def run(self, request, *, principal, session_id, **kwargs):
                await release.wait()
                return SubAgentResult.success("verified", agent=request.agent)
        provider = RoutingLLM()
        provider.add(MAIN_MARKER, LLMResponse(content="", tool_calls=(_dispatch("scout"),)), LLMResponse(content="done"))
        with tempfile.TemporaryDirectory() as tmp:
            orchestrator, runs = _background_orchestrator(provider, tmp)
            runs.runner = SlowRunner()
            response = await orchestrator.handle(_user())
            self.assertIsNone(response.status)
            self.assertEqual(response.execution_status, "running")
            self.assertTrue(response.background_runs)
            provider.add(MAIN_MARKER, LLMResponse(content="other answer"))
            other = await orchestrator.handle(replace(_user(), session_id="s-2"))
            self.assertEqual(other.status, "success")
            self.assertEqual(other.background_runs, ())
            release.set()
            await runs.close()

    async def test_completed_background_result_cannot_override_new_contract(self):
        from muti_agent.core import DispatchRequest
        old_schema = {"type": "object"}
        new_schema = {"type": "object", "required": ["verified"]}
        provider = RoutingLLM()
        provider.add("scout-agent", LLMResponse(content='{"old": true}'))
        with tempfile.TemporaryDirectory() as tmp:
            orchestrator, runs = _background_orchestrator(provider, tmp)
            handle = await runs.launch(
                DispatchRequest("scout", "do it", "text", goal_id="inspect", output_schema=old_schema),
                principal=_principal(), session_id="s-1",
            )
            await runs.wait(handle.run_id)
            provider.add(MAIN_MARKER, LLMResponse(content="", tool_calls=(
                ToolCall("w1", "bg_wait", {"run_ids": [handle.run_id]}),
            )), LLMResponse(content="done"))
            request = replace(_user(), goals=(TaskGoal("inspect", "do it", "text", output_schema=new_schema),))
            response = await orchestrator.handle(request)
            self.assertEqual(response.status, "failed")
            self.assertEqual(response.results[0].error_code, "GOAL_CONTRACT_CHANGED")
            await runs.close()

    async def test_dependency_gate_prevents_child_execution(self):
        call = replace(_dispatch("scout"), arguments={**_dispatch("scout").arguments, "goal_id": "verify"})
        provider = RoutingLLM()
        provider.add(MAIN_MARKER, LLMResponse(content="", tool_calls=(call,)), LLMResponse(content="done"))
        orchestrator = _orchestrator(provider, agents=[_agent("scout")], tools=[_echo_tool()])
        response = await orchestrator.handle(replace(_user(), goals=(
            TaskGoal("build"), TaskGoal("verify", "do it", "text", depends_on=("build",)),
        )))
        self.assertEqual(response.status, "failed")
        self.assertEqual(response.results[0].error_code, "DEPENDENCY_UNMET")
        self.assertEqual(provider.calls.get("scout-agent", 0), 0)

    async def test_timeout_preserves_failed_status(self):
        class SlowProvider:
            async def complete(self, messages, **kwargs):
                await asyncio.Event().wait()
        config = RuntimeConfig(limits=Limits(orchestrator_timeout_sec=0.02))
        response = await _orchestrator(SlowProvider(), config=config).handle(_user())
        self.assertEqual(response.status, "failed")
        self.assertEqual(response.execution_status, "timed_out")
        self.assertEqual(response.error_code, "ORCHESTRATOR_TIMEOUT")

    async def test_cancellation_propagates_and_never_emits_success(self):
        entered = asyncio.Event()
        class SlowProvider:
            async def complete(self, messages, **kwargs):
                entered.set()
                await asyncio.Event().wait()
        orchestrator = _orchestrator(SlowProvider())
        task = asyncio.create_task(orchestrator.handle(_user()))
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        event = orchestrator.events.recent()[-1]
        self.assertEqual(event.payload["execution_status"], "cancelled")
        self.assertEqual(event.type.value, "run_failed")

    async def test_required_reference_audit_outage_blocks_success(self):
        from types import SimpleNamespace
        class FailingAudit:
            settings = SimpleNamespace(audit_answers=True, fail_on_dangling_refs=True)
            async def audit(self, text):
                raise RuntimeError("offline")
        provider = RoutingLLM()
        provider.add(MAIN_MARKER, LLMResponse(content="verified"))
        orchestrator = _orchestrator(provider)
        original = orchestrator._audit_answer
        async def audit(text):
            orchestrator.blackboard_hooks = FailingAudit()
            return await original(text)
        orchestrator._audit_answer = audit
        with self.assertLogs("muti_agent.runtime.direct", level="ERROR"):
            response = await orchestrator.handle(_user())
        self.assertEqual(response.status, "failed")
        self.assertEqual(response.error_code, "REFERENCE_AUDIT_FAILED")
        self.assertFalse(response.reference_audit["ok"])

    async def test_writer_child_timeout_blocks_later_main_tool_mutation(self):
        calls = []
        async def write_handler(arguments, context):
            calls.append("write")
            return "written"
        write = FunctionTool(name="write", description="write", parameters={"type": "object"},
                             handler=write_handler, mutation=True)
        writer = replace(_agent("writer"), acceptance_role="writer")
        class HangingWriterLLM:
            def __init__(self):
                self.main = 0
            async def complete(self, messages, **kwargs):
                if MAIN_MARKER in messages[0].content:
                    self.main += 1
                    if self.main == 1:
                        return LLMResponse(content="", tool_calls=(_dispatch("writer"),))
                    if self.main == 2:
                        return LLMResponse(content="", tool_calls=(ToolCall("w1", "write", {}),))
                    return LLMResponse(content="done")
                await asyncio.Event().wait()
        response = await _orchestrator(
            HangingWriterLLM(), agents=[writer], main_tools=("write",), tools=[write, _echo_tool()],
            config=RuntimeConfig(tool_timeout_sec=0.01),
        ).handle(_user())
        self.assertEqual(calls, [])
        self.assertIsNone(response.status)
        self.assertEqual(response.error_code, "SIDE_EFFECT_UNCERTAIN")
        self.assertEqual(response.results[0].error_code, "SIDE_EFFECT_UNCERTAIN")

    async def test_unknown_write_blocks_success_and_another_write(self):
        calls = []
        async def handler(arguments, context):
            calls.append("write")
            await asyncio.Event().wait()
        write = FunctionTool(name="write", description="write", parameters={"type": "object"},
                             handler=handler, mutation=True)
        provider = RoutingLLM()
        provider.add(MAIN_MARKER,
                     LLMResponse(content="", tool_calls=(ToolCall("w1", "write", {}),)),
                     LLMResponse(content="", tool_calls=(ToolCall("w2", "write", {}),)),
                     LLMResponse(content="done"))
        response = await _orchestrator(provider, main_tools=("write",), tools=[write],
                                       config=RuntimeConfig(tool_timeout_sec=0.01)).handle(_user())
        self.assertIsNone(response.status)
        self.assertEqual(response.execution_status, "waiting")
        self.assertEqual(response.error_code, "SIDE_EFFECT_UNCERTAIN")
        self.assertEqual(calls, ["write"])


if __name__ == "__main__":
    unittest.main()
