"""Tests for the direct main-agent loop and parallel dispatch."""

import tempfile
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
        self.assertEqual(response.results, ())
        self.assertEqual(response.text, "done")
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
        self.assertEqual(len(response.results), 2)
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


if __name__ == "__main__":
    unittest.main()
