"""Contract tests for muti_agent.core: serialization, config, tools, events."""

import unittest
from contextlib import asynccontextmanager
from dataclasses import replace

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
from muti_agent.core.models import DispatchRequest, TaskGoal, TaskLedger, UserRequest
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

    def test_child_messages_inherit_parent_constraints(self):
        request = DispatchRequest(
            agent="scout",
            task_objective="检查认证流程",
            expected_output="文件清单",
            constraints=("禁止新增依赖",),
        )
        messages = build_child_messages("你是侦察 Agent", request)
        self.assertIn("- 禁止新增依赖", messages[0].content)
        self.assertEqual(DispatchRequest.from_dict(request.to_dict()), request)
        plain = build_child_messages("你是侦察 Agent", replace(request, constraints=()))
        self.assertNotIn("用户约束", plain[0].content)


class TaskAcceptanceTest(unittest.TestCase):
    def test_goal_and_request_contracts_round_trip(self):
        goal = TaskGoal("verify", "check", "json", False, {"type": "object"}, ("build",))
        request = DispatchRequest("scout", "check", "json", goals=(goal,), allow_partial=True,
                                  goal_id="parent", required=False)
        self.assertEqual(DispatchRequest.from_dict(request.to_dict()), request)
        user = UserRequest("check", "s-1", Principal("u-1"), goals=(goal,), allow_partial=True,
                           output_schema={"type": "object"})
        self.assertEqual(UserRequest.from_dict(user.to_dict()), user)
        self.assertTrue(DispatchRequest.from_dict({"agent": "scout", "task_objective": "x",
                                                   "expected_output": "text"}).required)

    def test_partial_success_is_usable_but_not_complete(self):
        result = SubAgentResult(status="partial_success", summary="partial")
        self.assertTrue(result.is_success)
        self.assertFalse(result.is_complete)

    def test_alternative_attempt_must_have_explicit_same_goal_id(self):
        ledger = TaskLedger()
        first = ledger.start({"goal_id": "g", "task_objective": "check", "expected_output": "text"}, "c1", "a")
        first.result = SubAgentResult.failure("error", "READ_ERROR")
        second = ledger.start({"goal_id": "g", "task_objective": "check", "expected_output": "text"}, "c2", "b")
        second.result = SubAgentResult.success("verified")
        self.assertEqual(ledger.assess().status, "success")
        self.assertEqual(len(ledger.assess().warnings), 1)
        unrelated = ledger.start({"task_objective": "check", "expected_output": "text"}, "c3", "b")
        unrelated.result = SubAgentResult.failure("another failed task", "READ_ERROR")
        self.assertEqual(ledger.assess().status, "failed")

    def test_unknown_side_effect_cannot_be_overwritten_by_later_success(self):
        ledger = TaskLedger()
        arguments = {"goal_id": "write", "task_objective": "change", "expected_output": "receipt"}
        first = ledger.start(arguments, "c1", "writer")
        first.result = SubAgentResult.failure("unknown", "SIDE_EFFECT_UNCERTAIN")
        second = ledger.start(arguments, "c2", "writer")
        self.assertEqual(second.result.error_code, "SIDE_EFFECT_UNCERTAIN")
        second.result = SubAgentResult.success("claimed")
        self.assertIsNone(ledger.assess().status)
        self.assertEqual(ledger.assess().execution_status, "waiting")

    def test_failed_dependency_is_not_executed_and_can_resume_after_recovery(self):
        ledger = TaskLedger((TaskGoal("build", "build", "text"),
                             TaskGoal("verify", "verify", "text", depends_on=("build",))))
        verify = ledger.start({"goal_id": "verify", "task_objective": "verify", "expected_output": "text"}, "c1", "tester")
        self.assertEqual(verify.result.error_code, "DEPENDENCY_UNMET")
        build = ledger.start({"goal_id": "build", "task_objective": "build", "expected_output": "text"}, "c2", "writer")
        build.result = SubAgentResult.success("built")
        verify = ledger.start({"goal_id": "verify", "task_objective": "verify", "expected_output": "text"}, "c3", "tester")
        self.assertIsNone(verify.result)
        verify.result = SubAgentResult.success("passed")
        self.assertEqual(ledger.assess().status, "success")

    def test_auxiliary_success_cannot_make_failed_required_work_partial(self):
        ledger = TaskLedger((TaskGoal("required"), TaskGoal("optional", required=False)))
        required = ledger.start({"goal_id": "required", "task_objective": "x", "expected_output": "y"}, "c1", "a")
        required.result = SubAgentResult.failure("failed", "READ_ERROR")
        optional = ledger.start({"goal_id": "optional", "task_objective": "x", "expected_output": "y"}, "c2", "b")
        optional.result = SubAgentResult.success("ok")
        self.assertEqual(ledger.assess(allow_partial=True).status, "failed")

    def test_warning_round_trip_and_nested_propagation(self):
        result = SubAgentResult.success("verified", warnings=("auxiliary failure",))
        self.assertEqual(SubAgentResult.from_json(result.to_json()).warnings, result.warnings)
        ledger = TaskLedger()
        attempt = ledger.start({"task_objective": "check", "expected_output": "text"}, "c1", "lead")
        attempt.result = result
        self.assertIn("auxiliary failure", ledger.assess().warnings)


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
