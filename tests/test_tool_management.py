"""Tool access assembly and execution guard tests."""

import asyncio
import unittest

from muti_agent.agents import AgentRegistry
from muti_agent.agents.preflight import resolve_launch_contract
from muti_agent.core import (
    AgentDefinition,
    EventBus,
    FunctionTool,
    GuardedTool,
    InMemoryArtifactStore,
    LLMResponse,
    Principal,
    RuntimeConfig,
    ScriptedLLM,
    SharedState,
    ToolAccessError,
    ToolAccessPolicy,
    ToolCall,
    ToolContext,
    ToolRegistry,
    ToolResult,
    assemble_tools,
    cap_tool_result,
    validate_arguments,
)
from muti_agent.harness import HarnessToolContext, ToolRegistryExecutor
from muti_agent.runtime import NoopTracer
from muti_agent.runtime.runner import (
    AgentConfigurationError,
    ChildAgentRunner,
)

_ECHO_SCHEMA = {
    "type": "object",
    "properties": {"q": {"type": "string"}},
    "required": ["q"],
    "additionalProperties": False,
}


def _principal(*roles: str) -> Principal:
    return Principal(user_id="u-1", roles=frozenset(roles))


def _agent(*tools: str, name: str = "echoer") -> AgentDefinition:
    return AgentDefinition(
        name=name,
        description="【何时调用】测试时调用。 【何时不调用】非测试时不要调用。",
        system_prompt="你是测试子 Agent。",
        tools=tuple(tools),
    )


def _registry(calls: list | None = None) -> ToolRegistry:
    calls = calls if calls is not None else []

    async def echo(arguments, context):
        calls.append(arguments)
        return ToolResult(content=str(arguments.get("q", "")))

    async def write(arguments, context):
        calls.append(arguments)
        return ToolResult(content="written")

    registry = ToolRegistry()
    registry.register(
        FunctionTool(
            name="echo",
            description="echo",
            parameters=_ECHO_SCHEMA,
            handler=echo,
        )
    )
    registry.register(
        FunctionTool(
            name="write",
            description="write",
            parameters={"type": "object", "properties": {}},
            handler=write,
            mutation=True,
        )
    )
    return registry


def _context() -> ToolContext:
    return ToolContext(
        principal=_principal("developer"),
        session_id="s-1",
        trace_id="trace-test",
        span_id=None,
        depth=0,
        state=SharedState(),
        store=InMemoryArtifactStore(),
        events=EventBus(),
        tracer=NoopTracer(),
    )


def _runner(config: RuntimeConfig, registry: ToolRegistry | None = None):
    agents = AgentRegistry()
    agents.register(_agent("echo"))
    return ChildAgentRunner(
        llm=ScriptedLLM(responses=[LLMResponse(content="ok")]),
        registry=agents,
        tool_registry=registry or _registry(),
        config=config,
        tracer=NoopTracer(),
        events=EventBus(),
        store=InMemoryArtifactStore(),
        state=SharedState(),
    )


class ToolAccessAssemblyTest(unittest.TestCase):
    def test_declared_tools_only_and_empty_by_default(self):
        registry = _registry()
        self.assertEqual(
            tuple(assemble_tools(_agent("echo"), _principal(), registry)),
            ("echo",),
        )
        self.assertEqual(assemble_tools(_agent(), _principal(), registry), {})

    def test_unknown_tool_fails_fast(self):
        with self.assertRaises(ToolAccessError):
            assemble_tools(_agent("missing"), _principal(), _registry())

    def test_subagent_reserved_name_is_not_a_registry_tool(self):
        assembled = assemble_tools(_agent("subagent"), _principal(), _registry())
        self.assertEqual(assembled, {})

    def test_role_policy_narrows_declaration(self):
        policy = ToolAccessPolicy(
            roles={"reader": frozenset({"workspace.read"})},
            groups={"workspace.read": frozenset({"echo"})},
        )
        registry = _registry()
        self.assertIn(
            "echo", assemble_tools(_agent("echo"), _principal("reader"), registry, policy)
        )
        with self.assertRaises(ToolAccessError):
            assemble_tools(
                _agent("echo", "write"), _principal("reader"), registry, policy
            )

    def test_empty_policy_grants_nothing(self):
        with self.assertRaises(ToolAccessError):
            assemble_tools(
                _agent("echo"), _principal("admin"), _registry(), ToolAccessPolicy()
            )

    def test_policy_without_matching_role_denies(self):
        policy = ToolAccessPolicy(
            roles={"admin": frozenset({"echo"})},
        )
        with self.assertRaises(ToolAccessError):
            assemble_tools(_agent("echo"), _principal("reader"), _registry(), policy)


class GuardedToolTest(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_arguments_never_reach_handler(self):
        calls: list = []
        guarded = GuardedTool(_registry(calls).get("echo"))
        outcome = await guarded.run({"q": 1}, _context())
        self.assertTrue(outcome.is_error)
        self.assertTrue(outcome.attributes["tool.validation_error"])
        self.assertEqual(calls, [])

    async def test_missing_required_and_unknown_key_are_rejected(self):
        guarded = GuardedTool(_registry().get("echo"))
        self.assertTrue((await guarded.run({}, _context())).is_error)
        self.assertTrue(
            (await guarded.run({"q": "x", "extra": 1}, _context())).is_error
        )

    async def test_valid_arguments_pass_through(self):
        guarded = GuardedTool(_registry().get("echo"))
        outcome = await guarded.run({"q": "x"}, _context())
        self.assertFalse(outcome.is_error)
        self.assertEqual(outcome.content, "x")

    async def test_output_is_truncated_with_structured_marker(self):
        async def big(arguments, context):
            return ToolResult(content="x" * 40)

        tool = FunctionTool(
            name="big",
            description="big",
            parameters={"type": "object", "properties": {}},
            handler=big,
        )
        outcome = await GuardedTool(tool, max_output_chars=10).run({}, _context())
        self.assertTrue(outcome.content.startswith("x" * 10))
        self.assertIn("输出已截断", outcome.content)
        self.assertTrue(outcome.attributes["tool.truncated"])
        self.assertEqual(outcome.attributes["tool.output_chars"], 40)

    async def test_output_under_limit_is_untouched(self):
        async def small(arguments, context):
            return ToolResult(content="ok")

        tool = FunctionTool(
            name="small",
            description="small",
            parameters={"type": "object", "properties": {}},
            handler=small,
        )
        outcome = await GuardedTool(tool, max_output_chars=10).run({}, _context())
        self.assertEqual(outcome.content, "ok")
        self.assertEqual(dict(outcome.attributes), {})

    async def test_validation_can_be_disabled(self):
        calls: list = []
        guarded = GuardedTool(_registry(calls).get("echo"), validate=False)
        outcome = await guarded.run({"q": 1}, _context())
        self.assertFalse(outcome.is_error)
        self.assertEqual(len(calls), 1)

    def test_validator_accepts_object_schema_contract(self):
        tool = _registry().get("echo")
        self.assertEqual(validate_arguments(tool.spec, {"q": "x"}), [])
        self.assertTrue(validate_arguments(tool.spec, {"q": 1}))
        self.assertTrue(validate_arguments(tool.spec, ["x"]))

    def test_cap_leaves_small_results_alone(self):
        result = ToolResult(content="abc")
        self.assertIs(cap_tool_result(result, 10), result)


class RuntimeWiringTest(unittest.TestCase):
    def test_child_runner_applies_role_policy(self):
        policy = ToolAccessPolicy(roles={"admin": frozenset({"echo"})})
        runner = _runner(RuntimeConfig(tool_access=policy))
        with self.assertRaises(AgentConfigurationError):
            runner._child_tools(_agent("echo"), _principal("reader"))

    def test_child_runner_wraps_tools_with_guard(self):
        policy = ToolAccessPolicy(roles={"developer": frozenset({"echo"})})
        runner = _runner(RuntimeConfig(tool_access=policy))
        tools = runner._child_tools(_agent("echo"), _principal("developer"))
        self.assertIsInstance(tools["echo"], GuardedTool)

    def test_preflight_reports_denied_tool(self):
        policy = ToolAccessPolicy(roles={"admin": frozenset({"echo"})})
        agents = AgentRegistry()
        agents.register(_agent("echo"))
        outcome = resolve_launch_contract(
            agent="echoer",
            registry=agents,
            tool_registry=_registry(),
            config=RuntimeConfig(tool_access=policy),
            principal=_principal("reader"),
        )
        self.assertFalse(outcome.ok)
        self.assertEqual(outcome.code, "tool_not_granted")

    def test_tool_registry_executor_allowlist(self):
        registry = _registry()
        executor = ToolRegistryExecutor(
            registry,
            context_factory=lambda context: _context(),
            allowed={"echo"},
        )
        self.assertEqual([spec.name for spec in executor.specs()], ["echo"])

    def test_tool_registry_executor_rejects_unlisted_tool(self):
        registry = _registry()
        executor = ToolRegistryExecutor(
            registry,
            context_factory=lambda context: _context(),
            allowed={"echo"},
        )
        with self.assertRaises(KeyError):
            asyncio.run(
                executor.execute(
                    ToolCall(id="c1", name="write", arguments={}),
                    HarnessToolContext(
                        run_id="r", trace_id="t", turn=1, tool_call_id="c"
                    ),
                )
            )

    def test_tool_registry_executor_rejects_unknown_allowlist(self):
        with self.assertRaises(ValueError):
            ToolRegistryExecutor(
                _registry(),
                context_factory=lambda context: _context(),
                allowed={"missing"},
            )


if __name__ == "__main__":
    unittest.main()
