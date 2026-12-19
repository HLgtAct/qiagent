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
from muti_agent.core.tools import validate_output
from muti_agent.harness import HarnessToolContext, ToolRegistryExecutor
from muti_agent.orchestration.presets import ADVISOR_SCHEMA, REVIEW_SCHEMA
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

    def test_runtime_subagent_requires_an_explicit_role_grant(self):
        agent = _agent("subagent")
        with self.assertRaises(ToolAccessError):
            assemble_tools(agent, _principal("reader"), _registry(), ToolAccessPolicy())
        policy = ToolAccessPolicy(roles={"reader": frozenset({"subagent"})})
        self.assertEqual(assemble_tools(agent, _principal("reader"), _registry(), policy), {})

    def test_preflight_also_denies_ungranted_subagent(self):
        agents = AgentRegistry()
        agents.register(_agent("subagent"))
        outcome = resolve_launch_contract(
            agent="echoer", registry=agents, tool_registry=_registry(),
            config=RuntimeConfig(tool_access=ToolAccessPolicy()),
            principal=_principal("reader"),
        )
        self.assertEqual(outcome.code, "tool_not_granted")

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


class OutputValidationTest(unittest.TestCase):
    def test_missing_required_fields_report_output_paths(self):
        self.assertEqual(validate_output(_ECHO_SCHEMA, {}), ["output.q 缺失"])
        schema = {
            "type": "object",
            "properties": {"rows": {"type": "array", "items": _ECHO_SCHEMA}},
            "required": ["rows"],
        }
        self.assertEqual(
            validate_output(schema, {"rows": [{}]}), ["output.rows[0].q 缺失"]
        )

    def test_wrong_types_and_booleans_are_rejected(self):
        for expected, value in (
            ("object", []), ("array", {}), ("string", 1), ("boolean", 1),
            ("integer", True), ("integer", 1.0), ("number", False),
            ("number", "1"),
        ):
            with self.subTest(expected=expected, value=value):
                errors = validate_output({"type": expected}, value)
                self.assertTrue(errors)
                self.assertIn(f"output 应为 {expected}", errors[0])

    def test_nested_arrays_and_enums(self):
        schema = {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "string", "enum": ["P0", "P1"]},
            },
        }
        self.assertEqual(validate_output(schema, [["P0", "P1"], []]), [])
        errors = validate_output(schema, [["P2"]])
        self.assertEqual(len(errors), 1)
        self.assertIn("output[0][0]", errors[0])
        self.assertTrue(validate_output(schema, [[1]]))
        self.assertTrue(validate_output(schema, ["P0"]))

    def test_extra_fields_are_rejected_at_each_object_level(self):
        schema = {
            "type": "object",
            "properties": {"entry": _ECHO_SCHEMA},
            "additionalProperties": False,
        }
        errors = validate_output(schema, {"entry": {"q": "ok", "extra": 1}, "x": 1})
        self.assertEqual(len(errors), 2)
        self.assertTrue(any("output.entry.extra" in error for error in errors))
        self.assertTrue(any("output.x" in error for error in errors))
        self.assertEqual(validate_output(schema, {"entry": {"q": "ok"}}), [])
        self.assertEqual(validate_output({"additionalProperties": True}, {"x": 1}), [])

    def test_numeric_and_length_bounds_are_inclusive(self):
        cases = (
            ({"type": "number", "minimum": 0.25, "maximum": 0.75},
             (0.25, 0.75), (0, 1)),
            ({"type": "integer", "minimum": -1, "maximum": 1},
             (-1, 1), (-2, 2)),
            ({"type": "string", "minLength": 1, "maxLength": 2},
             ("a", "ab"), ("", "abc")),
            ({"type": "array", "items": {"type": "integer"},
              "minItems": 1, "maxItems": 2},
             ([1], [1, 2]), ([], [1, 2, 3])),
        )
        for schema, valid, invalid in cases:
            for value in valid:
                with self.subTest(schema=schema, value=value):
                    self.assertEqual(validate_output(schema, value), [])
            for value in invalid:
                with self.subTest(schema=schema, value=value):
                    self.assertTrue(validate_output(schema, value))

    def test_project_preset_schemas_accept_valid_outputs(self):
        review = {
            "verdict": "OK", "p0": 0, "p1": 0, "p2": 0,
            "findings": [{"severity": "P2", "summary": "note", "evidence": "a:1"}],
        }
        advisor = {
            "position": "agree", "evidence": ["a:1"], "risks": [],
            "confidence": 0.8, "open_questions": [],
        }
        self.assertEqual(validate_output(REVIEW_SCHEMA, review), [])
        self.assertEqual(validate_output(ADVISOR_SCHEMA, advisor), [])
        self.assertTrue(validate_output(REVIEW_SCHEMA, {**review, "p0": True}))
        self.assertTrue(validate_output(ADVISOR_SCHEMA, {**advisor, "confidence": 2}))
        errors = validate_output(REVIEW_SCHEMA, {**review, "findings": [{}]})
        self.assertTrue(any("output.findings[0].severity" in error for error in errors))

    def test_annotations_are_ignored_without_inserting_defaults(self):
        schema = {
            **_ECHO_SCHEMA,
            "title": "Report", "description": "An output report",
            "default": {"q": "fallback"}, "examples": [{"q": "example"}],
            "$comment": "annotation only", "deprecated": False,
            "readOnly": True, "writeOnly": False,
        }
        value = {"q": "ok"}
        self.assertEqual(validate_output(schema, value), [])
        self.assertEqual(value, {"q": "ok"})
        missing = {}
        self.assertEqual(validate_output(schema, missing), ["output.q 缺失"])
        self.assertEqual(missing, {})

    def test_unsupported_keywords_fail_closed(self):
        for keyword, constraint in (
            ("const", 1), ("oneOf", [{"type": "integer"}]),
            ("anyOf", [{}]), ("allOf", [{}]), ("not", {}),
            ("$ref", "#/definitions/report"), ("format", "email"),
            ("pattern", ".*"), ("multipleOf", 2), ("uniqueItems", True),
            ("minProperties", 1), ("if", {}), ("unknown", True),
        ):
            with self.subTest(keyword=keyword):
                errors = validate_output({keyword: constraint}, 1)
                self.assertTrue(errors)
                self.assertIn(f"schema.{keyword}", errors[0])
                self.assertIn("不支持", errors[0])

    def test_unused_nested_schemas_are_also_checked(self):
        cases = (
            ({"properties": {"optional": {"const": 1}}}, {},
             "schema.properties.optional.const"),
            ({"type": "array", "items": {"oneOf": [{}]}}, [], "schema.items.oneOf"),
            ({"properties": {"optional": {"required": "q"}}}, {},
             "schema.properties.optional.required"),
            ({"items": {"type": "unknown"}}, [], "schema.items.type"),
        )
        for schema, value, path in cases:
            with self.subTest(path=path):
                errors = validate_output(schema, value)
                self.assertTrue(any(path in error for error in errors))
                self.assertTrue(all(error.startswith("schema") for error in errors))

    def test_malformed_schema_shapes_are_rejected(self):
        cases = (
            None, True, False, [], "object",
            {"type": None}, {"type": 1}, {"type": "unknown"}, {"type": "null"},
            {"type": ["string", "integer"]},
            {"enum": None}, {"enum": "OK"}, {"enum": []}, {"enum": ["OK", "OK"]},
            {"enum": [1, 1.0]}, {"enum": [float("nan")]}, {"enum": [{1: "x"}]},
            {"properties": []}, {"properties": None}, {"properties": {"q": None}},
            {"properties": {"q": True}}, {"properties": {1: {}}},
            {"required": None}, {"required": "q"}, {"required": [1]},
            {"required": ["q", "q"]},
            {"items": []}, {"items": None}, {"items": True},
            {"additionalProperties": {}}, {"additionalProperties": 0},
            {"additionalProperties": "false"},
        )
        for schema in cases:
            with self.subTest(schema=schema):
                errors = validate_output(schema, {})
                self.assertTrue(errors)
                self.assertTrue(all(error.startswith("schema") for error in errors))

    def test_malformed_bounds_are_rejected(self):
        for keyword in ("minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems"):
            invalid = (None, True, "1", float("inf"), float("nan"))
            if keyword not in ("minimum", "maximum"):
                invalid += (-1, 1.5)
            for value in invalid:
                with self.subTest(keyword=keyword, value=value):
                    errors = validate_output({keyword: value}, {})
                    self.assertTrue(any(f"schema.{keyword}" in error for error in errors))
        for lower, upper in (
            ("minimum", "maximum"), ("minLength", "maxLength"), ("minItems", "maxItems")
        ):
            with self.subTest(lower=lower, upper=upper):
                self.assertTrue(validate_output({lower: 2, upper: 1}, {}))

    def test_enum_uses_json_equality_including_nested_booleans(self):
        for choices, valid, invalid in (
            ([1], 1.0, True), ([False], False, 0),
            ([{"values": [1]}], {"values": [1.0]}, {"values": [True]}),
        ):
            with self.subTest(choices=choices):
                self.assertEqual(validate_output({"enum": choices}, valid), [])
                errors = validate_output({"enum": choices}, invalid)
                self.assertTrue(errors)
                self.assertIn("output 必须是", errors[0])
        self.assertEqual(validate_output({"enum": [True, 1]}, True), [])
        self.assertEqual(validate_output({"enum": [None]}, None), [])
        schema = {"properties": {"q": {"enum": [1]}}}
        self.assertTrue(validate_output(schema, {"q": True}))
        self.assertTrue(validate_output({"items": {"enum": [1]}}, [True]))

    def test_non_json_values_are_rejected(self):
        circular = []
        circular.append(circular)
        for value in (
            float("nan"), float("inf"), float("-inf"), {"n": float("nan")},
            {1: "value"}, {"q": {1}}, (1, 2), circular,
        ):
            with self.subTest(value=value):
                errors = validate_output({}, value)
                self.assertTrue(errors)
                self.assertTrue(errors[0].startswith("output"))

    def test_schema_cycles_reject_but_shared_subschemas_are_allowed(self):
        cyclic = {"type": "object", "properties": {}}
        cyclic["properties"]["loop"] = cyclic
        self.assertIn("循环引用", validate_output(cyclic, {})[0])
        shared = {"properties": {"left": _ECHO_SCHEMA, "right": _ECHO_SCHEMA}}
        self.assertEqual(validate_output(shared, {"left": {"q": "a"}, "right": {"q": "b"}}), [])

    def test_argument_validation_keeps_its_permissive_legacy_behavior(self):
        for schema, value in (
            ({"const": {}}, {"q": "ok"}),
            ({"properties": {"q": {"enum": [1]}}}, {"q": True}),
            ({"properties": {"q": {"type": ["integer"]}}}, {"q": "ok"}),
            ({"required": "q"}, {}),
        ):
            with self.subTest(schema=schema):
                tool = FunctionTool(
                    name="legacy", description="legacy", parameters=schema,
                    handler=_registry().get("echo").run,
                )
                self.assertEqual(validate_arguments(tool.spec, value), [])
                self.assertTrue(validate_output(schema, value))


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
