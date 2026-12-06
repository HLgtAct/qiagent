"""Contract tests for muti_agent.core: serialization, config, tools, events."""

import unittest
from contextlib import asynccontextmanager

from muti_agent.core import (
    AgentDefinition,
    BudgetSignal,
    ChatMessage,
    Event,
    EventBus,
    EventType,
    FunctionTool,
    InMemoryArtifactStore,
    LLMResponse,
    Principal,
    RuntimeConfig,
    ScriptedLLM,
    SharedState,
    SubAgentResult,
    ToolBudget,
    ToolBudgetTracker,
    ToolContext,
    ToolRegistry,
    Usage,
)
from muti_agent.core.config import AuthorityPolicy, Limits
from muti_agent.core.models import DispatchRequest
from muti_agent.core.prompts import CHILD_BOUNDARY_INSTRUCTION, build_child_messages


class _NullSpan:
    span_id = "span-test"

    def add_usage(self, usage):
        pass

    def set_attribute(self, key, value):
        pass


class _NullTracer:
    def new_trace_id(self):
        return "trace-test"

    def span(self, name, *, trace_id, parent=None, **attributes):
        @asynccontextmanager
        async def _cm():
            yield _NullSpan()

        return _cm()


class CoreContractsTest(unittest.TestCase):
    def test_envelope_round_trip_keeps_usage_and_child_status(self):
        result = SubAgentResult.success(
            "ok",
            usage=Usage(input_tokens=3, output_tokens=5),
            trace_id="trace-1",
            agent="scout",
        )
        restored = SubAgentResult.from_json(result.to_json())
        self.assertEqual(restored.status, "success")
        self.assertEqual(restored.child_status, "completed")
        self.assertEqual(restored.usage.input_tokens, 3)
        self.assertEqual(restored.usage.output_tokens, 5)
        self.assertTrue(restored.is_success)

    def test_failure_envelope_is_not_success(self):
        result = SubAgentResult.failure(
            "timeout", "SUB_AGENT_TIMEOUT", child_status="timed_out"
        )
        self.assertFalse(result.is_success)
        self.assertTrue(result.is_failure)
        self.assertEqual(result.child_status, "timed_out")

    def test_agent_definition_projects_dispatch_tool(self):
        agent = AgentDefinition(
            name="scout",
            description="代码侦察",
            system_prompt="inspect",
        )
        spec = agent.dispatch_tool_spec()
        self.assertEqual(spec.name, "dispatch_scout")
        self.assertEqual(
            spec.parameters["required"], ["task_objective", "expected_output"]
        )

    def test_config_validates_limits_and_unknown_authority_fails_closed(self):
        RuntimeConfig().validate()
        with self.assertRaises(ValueError):
            RuntimeConfig(limits=Limits(max_depth=-1)).validate()
        with self.assertRaises(ValueError):
            AuthorityPolicy(decisions={"not_a_real_action": "auto"}).validate()
        self.assertEqual(AuthorityPolicy().resolve("not_a_real_action"), "confirm")

    def test_shared_state_snapshot_and_restore(self):
        state = SharedState()
        state.set("user_id", "u-1", source="test")
        snapshot = state.snapshot()
        restored = SharedState()
        restored.restore(snapshot)
        self.assertEqual(restored.get("user_id"), "u-1")
        self.assertTrue(restored.delete("user_id"))
        self.assertIsNone(restored.get("user_id"))

    def test_tool_budget_reports_soft_once_then_hard(self):
        budget = ToolBudgetTracker(ToolBudget(soft=1, hard=2))
        self.assertEqual(budget.record("read"), BudgetSignal.SOFT_EXCEEDED)
        self.assertEqual(budget.record("read"), BudgetSignal.OK)
        self.assertEqual(budget.record("read"), BudgetSignal.OK)
        self.assertEqual(budget.check("read"), BudgetSignal.HARD_EXCEEDED)
        budget.restore(0)
        self.assertEqual(budget.used, 0)

    def test_chat_message_round_trip_keeps_tool_outcome(self):
        message = ChatMessage(
            role="tool",
            content="1 failed",
            tool_call_id="c1",
            name="bash",
            is_error=True,
            exit_code=1,
        )
        restored = ChatMessage.from_dict(message.to_dict())
        self.assertTrue(restored.is_error)
        self.assertEqual(restored.exit_code, 1)

    def test_child_messages_carry_boundary_instruction(self):
        request = DispatchRequest(
            agent="scout",
            task_objective="检查认证流程",
            expected_output="文件清单 + 风险",
            context_summary="仓库根目录",
        )
        messages = build_child_messages("你是侦察 Agent", request)
        self.assertEqual(messages[0].role, "system")
        self.assertIn(CHILD_BOUNDARY_INSTRUCTION, messages[0].content)
        self.assertIn("检查认证流程", messages[-1].content)


class CoreAsyncContractsTest(unittest.IsolatedAsyncioTestCase):
    async def test_scripted_llm_returns_scripted_response(self):
        provider = ScriptedLLM(
            responses=[LLMResponse(content="hi", usage=Usage(output_tokens=2))]
        )
        response = await provider.complete([])
        self.assertEqual(response.content, "hi")
        self.assertEqual(response.usage.output_tokens, 2)
        with self.assertRaises(RuntimeError):
            await provider.complete([])

    async def test_event_bus_publishes_and_keeps_history(self):
        events = EventBus()
        seen = []
        unsubscribe = events.subscribe(lambda event: seen.append(event))
        await events.publish(Event(EventType.RUN_COMPLETED, "trace-1"))
        self.assertEqual(len(seen), 1)
        self.assertEqual(len(events.recent("trace-1")), 1)
        self.assertEqual(events.recent("other"), [])
        unsubscribe()
        await events.publish(Event(EventType.RUN_FAILED, "trace-1"))
        self.assertEqual(len(seen), 1)

    async def test_tool_registry_executes_function_tool(self):
        async def handler(arguments, context):
            return f"echo:{arguments['q']}"

        tool = FunctionTool(
            name="echo",
            description="echo input",
            parameters={
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
            },
            handler=handler,
        )
        registry = ToolRegistry()
        registry.register(tool)
        self.assertEqual(registry.names(), ("echo",))
        with self.assertRaises(ValueError):
            registry.register(tool)

        context = ToolContext(
            principal=Principal(user_id="u-1"),
            session_id="s-1",
            trace_id="trace-1",
            span_id=None,
            depth=0,
            state=SharedState(),
            store=InMemoryArtifactStore(),
            events=EventBus(),
            tracer=_NullTracer(),
        )
        outcome = await registry.get("echo").run({"q": "x"}, context)
        self.assertEqual(outcome.content, "echo:x")
        self.assertFalse(outcome.is_error)

    async def test_artifact_store_round_trip(self):
        store = InMemoryArtifactStore()
        artifact = await store.put(
            "full report",
            kind="text_report",
            description="child output",
            trace_id="trace-1",
        )
        self.assertEqual(await store.get(artifact.ref), "full report")


if __name__ == "__main__":
    unittest.main()
