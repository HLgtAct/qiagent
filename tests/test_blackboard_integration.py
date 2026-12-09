"""End-to-end tests for the optional blackboard integration in the runtime."""

import unittest

from observability.tracing import MemorySpanSink, SpanExporter, set_default_exporter

from muti_agent.agents import AgentRegistry
from muti_agent.blackboard import (
    BlackboardFacade,
    FakeRedis,
    InMemoryBlackboard,
    RedisBlackboard,
    Ref,
    Slot,
)
from muti_agent.core import (
    AgentDefinition,
    DispatchRequest,
    EventBus,
    FunctionTool,
    InMemoryArtifactStore,
    LLMResponse,
    Principal,
    RuntimeConfig,
    SharedState,
    ToolCall,
    ToolRegistry,
    UserRequest,
)
from muti_agent.harness import HarnessToolResult
from muti_agent.runtime import (
    ChildAgentRunner,
    DirectOrchestrator,
    NoopTracer,
    ObservabilityTracer,
)
from muti_agent.runtime.blackboard_hooks import (
    BlackboardHookSettings,
    BlackboardHooks,
)

MAIN_MARKER = "You are the main agent"


class RecordingLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def complete(self, messages, *, tools=(), model=None, temperature=0.0):
        self.calls.append(list(messages))
        return self.responses.pop(0)


class RoutingLLM:
    def __init__(self):
        self.routes = {}
        self.message_log = {}

    def add(self, marker, *responses):
        self.routes[marker] = list(responses)

    async def complete(self, messages, *, tools=(), model=None, temperature=0.0):
        system = messages[0].content
        for marker, queue in self.routes.items():
            if marker in system:
                self.message_log.setdefault(marker, []).append(list(messages))
                if len(queue) > 1:
                    return queue.pop(0)
                return queue[0]
        raise AssertionError(f"no route for prompt: {system[:80]}")


def _principal() -> Principal:
    return Principal(user_id="u-1", roles=frozenset({"developer"}))


def _user(text: str = "hi") -> UserRequest:
    return UserRequest(text=text, session_id="s-1", principal=_principal())


def _agent(name: str = "scout", tools=()) -> AgentDefinition:
    return AgentDefinition(
        name=name,
        description=(
            "【何时调用】测试时调用。 【何时不调用】非测试时不要调用。"
        ),
        system_prompt=f"{name}-agent 你是专职子 Agent。",
        tools=tools,
    )


def _dump_tool(size: int = 2_000) -> FunctionTool:
    async def handler(arguments, context):
        return "x" * size

    return FunctionTool(
        name="dump",
        description="dump a large payload",
        parameters={"type": "object", "properties": {}},
        handler=handler,
    )


def _orchestrator(
    provider,
    *,
    agents=(),
    tools=(),
    main_tools=(),
    blackboard=None,
    blackboard_hooks=None,
    tracer=None,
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
        config=RuntimeConfig(),
        tracer=tracer or NoopTracer(),
        events=EventBus(),
        store=InMemoryArtifactStore(),
        state=SharedState(),
        main_tools=main_tools,
        blackboard=blackboard,
        blackboard_hooks=blackboard_hooks,
    )


class ToolDenoiseTest(unittest.IsolatedAsyncioTestCase):
    async def test_large_tool_output_becomes_a_handle(self):
        sink = MemorySpanSink()
        exporter = SpanExporter(sink, flush_interval=0.01)
        exporter.start()
        set_default_exporter(exporter)
        self.addCleanup(set_default_exporter, None)

        blackboard = InMemoryBlackboard("trace-denoise")
        hooks = BlackboardHooks(
            blackboard,
            settings=BlackboardHookSettings(
                denoise_threshold_chars=100,
                denoise_preview_chars=40,
            ),
        )
        provider = RecordingLLM(
            [
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(id="c1", name="dump", arguments={}),
                    ),
                ),
                LLMResponse(content="done"),
            ]
        )
        orchestrator = _orchestrator(
            provider,
            tools=[_dump_tool()],
            main_tools=("dump",),
            blackboard_hooks=hooks,
            tracer=ObservabilityTracer(),
        )
        response = await orchestrator.handle(_user())
        await exporter.aclose()

        self.assertEqual(response.text, "done")
        tool_messages = [
            message
            for message in provider.calls[1]
            if message.role == "tool"
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertIn("bb://raw_obs/", tool_messages[0].content)
        self.assertIn("已截断", tool_messages[0].content)
        self.assertNotIn("x" * 2_000, tool_messages[0].content)

        spans = {span.name: span for span in sink.spans}
        tool_span = spans["tool.dump"]
        self.assertTrue(tool_span.attributes["blackboard.denoised"])
        self.assertEqual(
            tool_span.attributes["blackboard.original_chars"], 2_000
        )
        ref = Ref.parse(tool_span.attributes["blackboard.ref"])
        self.assertEqual(await blackboard.read(ref), "x" * 2_000)

        slots = await blackboard.list_slots()
        self.assertTrue(any(slot.ns == "raw_obs" for slot in slots))


class DispatchHydrationTest(unittest.IsolatedAsyncioTestCase):
    async def test_dispatch_context_handle_is_hydrated_for_the_child(self):
        blackboard = InMemoryBlackboard("trace-hydrate")
        ref = await blackboard.write(
            Slot("evidence", "e1"),
            "HYDRATED-EVIDENCE",
            summary="evidence",
            source="test",
            kind="text",
        )
        provider = RoutingLLM()
        provider.add(
            MAIN_MARKER,
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id="d1",
                        name="dispatch_scout",
                        arguments={
                            "task_objective": "read it",
                            "expected_output": "text",
                            "context_summary": ref.handle,
                        },
                    ),
                ),
            ),
            LLMResponse(content="final"),
        )
        provider.add("scout-agent", LLMResponse(content="child-ok"))
        orchestrator = _orchestrator(
            provider,
            agents=[_agent()],
            blackboard=blackboard,
        )

        response = await orchestrator.handle(_user())

        self.assertEqual(response.text, "final")
        child_calls = provider.message_log["scout-agent"]
        child_context = "\n".join(
            message.content for message in child_calls[0]
        )
        self.assertIn("HYDRATED-EVIDENCE", child_context)
        self.assertNotIn(ref.handle, child_context)


class ChildFoldTest(unittest.IsolatedAsyncioTestCase):
    async def test_long_child_output_returns_a_handle(self):
        blackboard = InMemoryBlackboard("trace-fold")
        hooks = BlackboardHooks(
            blackboard,
            settings=BlackboardHookSettings(
                child_output_threshold_chars=50
            ),
        )
        agent = _agent("writer")
        registry = AgentRegistry()
        registry.register(agent)
        runner = ChildAgentRunner(
            llm=RecordingLLM([LLMResponse(content="y" * 400)]),
            registry=registry,
            tool_registry=ToolRegistry(),
            config=RuntimeConfig(),
            tracer=NoopTracer(),
            events=EventBus(),
            store=InMemoryArtifactStore(),
            state=SharedState(),
            blackboard_hooks=hooks,
        )

        result = await runner.run(
            DispatchRequest(
                agent="writer",
                task_objective="write",
                expected_output="text",
                trace_id="trace-1",
                timeout_sec=5.0,
            ),
            principal=_principal(),
            session_id="s-1",
        )

        self.assertTrue(result.is_success, result.summary)
        self.assertEqual(len(result.artifacts), 1)
        self.assertTrue(result.artifacts[0].ref.startswith("bb://child_out/"))
        self.assertLessEqual(len(result.summary), 300)
        stored = await blackboard.read(Ref.parse(result.artifacts[0].ref))
        self.assertEqual(stored, "y" * 400)


class EndToEndFoldTest(unittest.IsolatedAsyncioTestCase):
    async def test_direct_dispatch_receives_a_child_handle(self):
        blackboard = InMemoryBlackboard("trace-e2e")
        hooks = BlackboardHooks(
            blackboard,
            settings=BlackboardHookSettings(
                child_output_threshold_chars=50
            ),
        )
        provider = RecordingLLM(
            [
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="d1",
                            name="dispatch_writer",
                            arguments={
                                "task_objective": "write",
                                "expected_output": "text",
                            },
                        ),
                    ),
                ),
                LLMResponse(content="q" * 400),
                LLMResponse(content="final"),
            ]
        )
        orchestrator = _orchestrator(
            provider,
            agents=[_agent("writer")],
            blackboard=blackboard,
            blackboard_hooks=hooks,
        )

        response = await orchestrator.handle(_user())

        self.assertEqual(response.text, "final")
        self.assertEqual(len(response.results), 1)
        artifact = response.results[0].artifacts[0]
        self.assertTrue(artifact.ref.startswith("bb://child_out/"))
        self.assertLessEqual(len(response.results[0].summary), 300)
        tool_message = next(
            message
            for message in provider.calls[-1]
            if message.role == "tool"
        )
        self.assertIn("bb://child_out/", tool_message.content)
        self.assertNotIn("q" * 400, tool_message.content)


class SearchToolTest(unittest.IsolatedAsyncioTestCase):
    async def test_child_can_search_a_blackboard_handle(self):
        blackboard = InMemoryBlackboard("trace-search")
        ref = await blackboard.write(
            Slot("evidence", "e2"),
            "alpha\nbeta needle",
            summary="evidence",
            source="test",
            kind="text",
        )
        provider = RecordingLLM(
            [
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="s1",
                            name="search_blackboard",
                            arguments={
                                "ref": ref.handle,
                                "keyword": "needle",
                            },
                        ),
                    ),
                ),
                LLMResponse(content="found"),
            ]
        )
        agent = _agent("scout")
        registry = AgentRegistry()
        registry.register(agent)
        runner = ChildAgentRunner(
            llm=provider,
            registry=registry,
            tool_registry=ToolRegistry(),
            config=RuntimeConfig(),
            tracer=NoopTracer(),
            events=EventBus(),
            store=InMemoryArtifactStore(),
            state=SharedState(),
            blackboard=blackboard,
        )

        result = await runner.run(
            DispatchRequest(
                agent="scout",
                task_objective="search",
                expected_output="text",
                trace_id="trace-1",
                timeout_sec=5.0,
            ),
            principal=_principal(),
            session_id="s-1",
        )

        self.assertTrue(result.is_success, result.summary)
        tool_message = next(
            message
            for message in provider.calls[1]
            if message.role == "tool"
        )
        self.assertIn("beta needle", tool_message.content)
        self.assertNotIn("未知或未授权工具", tool_message.content)


class ReferenceAuditTest(unittest.IsolatedAsyncioTestCase):
    async def test_dangling_handle_is_reported_on_the_answer(self):
        blackboard = InMemoryBlackboard("trace-audit")
        provider = RecordingLLM(
            [LLMResponse(content="见 bb://evidence/missing")]
        )
        orchestrator = _orchestrator(provider, blackboard=blackboard)

        response = await orchestrator.handle(_user())

        self.assertIsNotNone(response.reference_audit)
        self.assertFalse(response.reference_audit["ok"])
        self.assertEqual(
            response.reference_audit["dangling"],
            ["bb://evidence/missing"],
        )
        self.assertTrue(response.text.startswith("【引用校验失败】"))


class DegradedBlackboardTest(unittest.IsolatedAsyncioTestCase):
    async def test_facade_degrades_and_still_denoises(self):
        redis = FakeRedis()
        primary = RedisBlackboard(redis, "trace-degraded")
        fallback = InMemoryBlackboard("fallback")
        facade = BlackboardFacade(primary, fallback)
        redis.inject_failure("redis down")

        hooks = BlackboardHooks(
            facade,
            settings=BlackboardHookSettings(
                denoise_threshold_chars=100,
                denoise_preview_chars=40,
            ),
        )
        result = await hooks.after_tool_result(
            ToolCall(id="c1", name="dump", arguments={}),
            HarnessToolResult(content="z" * 800),
        )

        self.assertIn("bb://raw_obs/", result.content)
        self.assertTrue(facade.degraded)
        ref = Ref.parse(result.attributes["blackboard.ref"])
        self.assertEqual(await facade.read(ref), "z" * 800)


if __name__ == "__main__":
    unittest.main()
