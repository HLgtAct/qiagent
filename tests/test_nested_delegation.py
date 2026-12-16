"""Nested sub-agent dispatch: depth limits, envelopes, and usage roll-up."""

import unittest
from dataclasses import replace

from muti_agent.agents import AgentRegistry
from muti_agent.core import (
    AgentDefinition,
    EventBus,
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
from muti_agent.runtime import DirectOrchestrator, NoopTracer

MAIN_MARKER = "You are the main agent"


def _principal() -> Principal:
    return Principal(user_id="u-1", roles=frozenset({"developer"}))


def _user(text: str = "run the task") -> UserRequest:
    return UserRequest(text=text, session_id="s-1", principal=_principal())


def _agent(
    name: str,
    *,
    tools=(),
    allowed=(),
    max_subagent_depth: int = 0,
) -> AgentDefinition:
    return AgentDefinition(
        name=name,
        description=(
            "【何时调用】测试时调用。 【何时不调用】非测试时不要调用。"
        ),
        system_prompt=f"{name}-agent 你是 {name}。",
        tools=tools,
        allowed_agents=tuple(allowed) or None,
        max_subagent_depth=max_subagent_depth,
    )


def _dispatch(name: str, call_id: str = "d1") -> ToolCall:
    return ToolCall(
        id=call_id,
        name=f"dispatch_{name}",
        arguments={
            "task_objective": f"do {name}",
            "expected_output": "text",
        },
    )


class RoutingLLM:
    def __init__(self):
        self.queues = {}
        self.counts = {}
        self.logs = {}

    def add(self, marker, *responses):
        self.queues[marker] = list(responses)

    async def complete(self, messages, *, tools=(), model=None, temperature=0.0):
        system = messages[0].content
        for marker, queue in self.queues.items():
            if marker in system:
                self.counts[marker] = self.counts.get(marker, 0) + 1
                self.logs.setdefault(marker, []).append(list(messages))
                if not queue:
                    raise AssertionError(f"no response left for {marker}")
                if len(queue) > 1:
                    return queue.pop(0)
                return queue[0]
        raise AssertionError(f"no route for prompt: {system[:80]}")


def _orchestrator(provider, agents) -> DirectOrchestrator:
    registry = AgentRegistry()
    for agent in agents:
        registry.register(agent)
    return DirectOrchestrator(
        llm=provider,
        registry=registry,
        tool_registry=ToolRegistry(),
        config=RuntimeConfig(),
        tracer=NoopTracer(),
        events=EventBus(),
        store=InMemoryArtifactStore(),
        state=SharedState(),
    )


def _usage() -> Usage:
    return Usage(input_tokens=1, output_tokens=1)


class NestedDelegationTest(unittest.IsolatedAsyncioTestCase):
    async def test_grandchild_is_reachable_and_usage_rolls_up(self):
        provider = RoutingLLM()
        provider.add(
            MAIN_MARKER,
            LLMResponse(
                content="", tool_calls=(_dispatch("lead"),), usage=_usage()
            ),
            LLMResponse(content="final", usage=_usage()),
        )
        provider.add(
            "lead-agent",
            LLMResponse(
                content="", tool_calls=(_dispatch("worker"),), usage=_usage()
            ),
            LLMResponse(content="lead-done", usage=_usage()),
        )
        provider.add(
            "worker-agent",
            LLMResponse(content="grand", usage=_usage()),
        )
        orchestrator = _orchestrator(
            provider,
            [
                _agent(
                    "lead",
                    tools=("subagent",),
                    allowed=("worker",),
                    max_subagent_depth=1,
                ),
                _agent("worker"),
            ],
        )

        response = await orchestrator.handle(_user())

        self.assertEqual(response.text, "final")
        self.assertEqual(len(response.results), 1)
        self.assertEqual(response.results[0].agent, "lead")
        self.assertEqual(response.results[0].summary, "lead-done")
        self.assertEqual(provider.counts["worker-agent"], 1)

        lead_second = provider.logs["lead-agent"][1]
        self.assertTrue(
            any(
                message.role == "tool" and "grand" in message.content
                for message in lead_second
            )
        )
        main_second = provider.logs[MAIN_MARKER][1]
        self.assertTrue(
            any(
                message.role == "tool" and "lead-done" in message.content
                for message in main_second
            )
        )
        # main 2 + lead (2 own + 1 nested) + worker already inside lead = 5
        self.assertEqual(response.usage.input_tokens, 5)
        self.assertEqual(response.usage.output_tokens, 5)
        # lead turns include its own two calls plus the worker's one.
        self.assertEqual(response.results[0].usage.turns, 3)
        self.assertEqual(response.results[0].usage.tool_calls, 1)

    async def test_max_subagent_depth_hides_the_dispatch_tool(self):
        provider = RoutingLLM()
        provider.add(
            MAIN_MARKER,
            LLMResponse(
                content="", tool_calls=(_dispatch("lead"),), usage=_usage()
            ),
            LLMResponse(content="final", usage=_usage()),
        )
        provider.add(
            "lead-agent",
            LLMResponse(
                content="", tool_calls=(_dispatch("mid"),), usage=_usage()
            ),
            LLMResponse(content="lead-done", usage=_usage()),
        )
        provider.add(
            "mid-agent",
            LLMResponse(
                content="",
                tool_calls=(_dispatch("worker"),),
                usage=_usage(),
            ),
            LLMResponse(content="mid-done", usage=_usage()),
        )
        provider.add(
            "worker-agent",
            LLMResponse(content="worker-should-not-run", usage=_usage()),
        )
        orchestrator = _orchestrator(
            provider,
            [
                _agent(
                    "lead",
                    tools=("subagent",),
                    allowed=("mid",),
                    max_subagent_depth=2,
                ),
                _agent(
                    "mid",
                    tools=("subagent",),
                    allowed=("worker",),
                    max_subagent_depth=1,
                ),
                _agent("worker"),
            ],
        )

        response = await orchestrator.handle(_user())

        self.assertEqual(response.status, "failed")
        self.assertEqual(response.results[0].error_code, "REQUIRED_GOAL_UNMET")
        self.assertIn("final", response.text)
        self.assertEqual(provider.counts.get("worker-agent", 0), 0)
        mid_second = provider.logs["mid-agent"][1]
        self.assertTrue(
            any(
                message.role == "tool"
                and "未知或未授权工具" in message.content
                and "dispatch_worker" in message.content
                for message in mid_second
            )
        )


class NestedAcceptanceTest(unittest.IsolatedAsyncioTestCase):
    async def test_required_grandchild_failure_reaches_main(self):
        provider = RoutingLLM()
        provider.add(MAIN_MARKER, LLMResponse(content="", tool_calls=(_dispatch("lead"),)),
                     LLMResponse(content="lead succeeded"))
        provider.add("lead-agent", LLMResponse(content="", tool_calls=(_dispatch("worker"),)),
                     LLMResponse(content="lead done"))
        provider.add("worker-agent", LLMResponse(content=""))
        orchestrator = _orchestrator(provider, [
            _agent("lead", tools=("subagent",), allowed=("worker",), max_subagent_depth=1),
            _agent("worker"),
        ])
        response = await orchestrator.handle(_user())
        self.assertEqual(response.status, "failed")
        self.assertEqual(response.results[0].error_code, "REQUIRED_GOAL_UNMET")
        self.assertTrue(any("EMPTY_RESPONSE" in warning for warning in response.warnings))

    async def test_auxiliary_grandchild_failure_is_warning_not_parent_failure(self):
        call = replace(_dispatch("worker"), arguments={**_dispatch("worker").arguments, "required": False})
        provider = RoutingLLM()
        provider.add(MAIN_MARKER, LLMResponse(content="", tool_calls=(_dispatch("lead"),)), LLMResponse(content="done"))
        provider.add("lead-agent", LLMResponse(content="", tool_calls=(call,)), LLMResponse(content="lead done"))
        provider.add("worker-agent", LLMResponse(content=""))
        orchestrator = _orchestrator(provider, [
            _agent("lead", tools=("subagent",), allowed=("worker",), max_subagent_depth=1), _agent("worker"),
        ])
        response = await orchestrator.handle(_user())
        self.assertEqual(response.status, "success")
        self.assertTrue(any("EMPTY_RESPONSE" in warning for warning in response.warnings))

    async def test_nested_writer_uncertainty_blocks_followup_write(self):
        from muti_agent.core import FunctionTool, ToolResult
        write_calls = []
        async def write_handler(arguments, context):
            write_calls.append("called")
            return ToolResult(content="maybe applied", attributes={"tool.side_effect_uncertain": True})
        write = FunctionTool(name="write", description="write", parameters={"type": "object"},
                             handler=write_handler, mutation=True)
        provider = RoutingLLM()
        provider.add(MAIN_MARKER, LLMResponse(content="", tool_calls=(_dispatch("lead"),)),
                     LLMResponse(content="done"))
        provider.add("lead-agent", LLMResponse(content="", tool_calls=(_dispatch("writer"),)),
                     LLMResponse(content="", tool_calls=(ToolCall("w1", "write", {}),)),
                     LLMResponse(content="lead done"))
        provider.add("writer-agent", LLMResponse(content="", tool_calls=(ToolCall("ww", "write", {}),)),
                     LLMResponse(content="writer done"))
        lead = _agent("lead", tools=("subagent", "write"), allowed=("writer",), max_subagent_depth=1)
        writer = replace(_agent("writer"), acceptance_role="writer", tools=("write",))
        registry = AgentRegistry()
        registry.register(lead)
        registry.register(writer)
        tools = ToolRegistry()
        tools.register(write)
        orchestrator = DirectOrchestrator(
            llm=provider, registry=registry, tool_registry=tools,
            config=RuntimeConfig(), tracer=NoopTracer(),
            events=EventBus(), store=InMemoryArtifactStore(), state=SharedState(),
        )
        response = await orchestrator.handle(_user())
        self.assertEqual(len(write_calls), 1)
        self.assertIsNone(response.status)
        self.assertEqual(response.error_code, "SIDE_EFFECT_UNCERTAIN")
        self.assertEqual(response.results[0].error_code, "SIDE_EFFECT_UNCERTAIN")

    async def test_nested_output_schema_is_enforced(self):
        call = replace(_dispatch("worker"), arguments={
            **_dispatch("worker").arguments, "output_schema": {
                "type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"],
            },
        })
        provider = RoutingLLM()
        provider.add(MAIN_MARKER, LLMResponse(content="", tool_calls=(_dispatch("lead"),)), LLMResponse(content="done"))
        provider.add("lead-agent", LLMResponse(content="", tool_calls=(call,)), LLMResponse(content="lead done"))
        provider.add("worker-agent", LLMResponse(content='{"count": "wrong"}'))
        orchestrator = _orchestrator(provider, [
            _agent("lead", tools=("subagent",), allowed=("worker",), max_subagent_depth=1), _agent("worker"),
        ])
        response = await orchestrator.handle(_user())
        self.assertEqual(response.status, "failed")
        self.assertTrue(any("STRUCTURED_OUTPUT_FAILED" in warning for warning in response.warnings))


if __name__ == "__main__":
    unittest.main()
