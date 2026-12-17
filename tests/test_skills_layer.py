"""Skill layer tests: loading, visibility, activation, script boundary, eval."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from muti_agent.agents import AgentRegistry
from muti_agent.agents.preflight import resolve_launch_contract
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
    ToolAccessPolicy,
    ToolCall,
    ToolContext,
    ToolRegistry,
    ToolResult,
)
from muti_agent.runtime import NoopTracer
from muti_agent.runtime.runner import ChildAgentRunner
from muti_agent.skills import (
    CaseOutcome,
    KeywordSkillRouter,
    SkillConfigurationError,
    SkillRegistry,
    SkillSession,
    build_skill_tools,
    compare_strategies,
    load_skills,
)

_SKILL_TEMPLATE = """---
name: {name}
description: {description}
version: 0.1.0
{allowed}
triggers: 修复, patch
---

{body}
"""


def _write_skill(
    root: Path,
    name: str,
    *,
    description: str = "【何时调用】测试时调用。 【何时不调用】非测试时不要调用。",
    allowed: str = "allowed-tools: read_lines, search_text",
    body: str = "1. 先读取，再修改。",
    scripts: dict[str, str] | None = None,
) -> Path:
    skill_root = root / name
    skill_root.mkdir(parents=True)
    (skill_root / "SKILL.md").write_text(
        _SKILL_TEMPLATE.format(
            name=name, description=description, allowed=allowed, body=body
        ),
        encoding="utf-8",
    )
    for relative, content in (scripts or {}).items():
        path = skill_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return skill_root


def _agent(*skills: str) -> AgentDefinition:
    return AgentDefinition(
        name="worker",
        description="【何时调用】测试时调用。 【何时不调用】非测试时不要调用。",
        system_prompt="你是测试 Agent。",
        skills=tuple(skills),
    )


def _context() -> ToolContext:
    return ToolContext(
        principal=Principal(user_id="u-1", roles=frozenset({"developer"})),
        session_id="s-1",
        trace_id="trace-test",
        span_id=None,
        depth=0,
        state=SharedState(),
        store=InMemoryArtifactStore(),
        events=EventBus(),
        tracer=NoopTracer(),
    )


class SkillLoaderTest(unittest.TestCase):
    def test_loads_metadata_scripts_and_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_skill(root, "alpha", scripts={"scripts/run.py": "print(1)"})
            result = load_skills(root)
        self.assertEqual(result.diagnostics, ())
        self.assertEqual(len(result.skills), 1)
        skill = result.skills[0]
        self.assertEqual(skill.name, "alpha")
        self.assertEqual(skill.allowed_tools, ("read_lines", "search_text"))
        self.assertEqual(skill.triggers, ("修复", "patch"))
        self.assertIn("scripts/run.py", skill.scripts)
        self.assertEqual(len(skill.digest), 16)

    def test_name_must_match_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skill_root = root / "alpha"
            skill_root.mkdir()
            (skill_root / "SKILL.md").write_text(
                "---\nname: beta\ndescription: x\n---\nbody\n",
                encoding="utf-8",
            )
            result = load_skills(root)
        self.assertEqual(result.skills, ())
        self.assertIn("does not match directory", result.diagnostics[0].message)

    def test_missing_description_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skill_root = root / "alpha"
            skill_root.mkdir()
            (skill_root / "SKILL.md").write_text(
                "---\nname: alpha\n---\nbody\n",
                encoding="utf-8",
            )
            result = load_skills(root)
        self.assertEqual(result.skills, ())
        self.assertIn("missing name or description", result.diagnostics[0].message)


class SkillVisibilityTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        _write_skill(root, "alpha")
        _write_skill(root, "beta", allowed="")
        self.registry = SkillRegistry(load_skills(root).skills)

    def tearDown(self):
        self._tmp.cleanup()

    def test_default_deny_and_declared_visibility(self):
        self.assertEqual(self.registry.visible_for(_agent()), ())
        self.assertEqual(
            [skill.name for skill in self.registry.visible_for(_agent("alpha"))],
            ["alpha"],
        )

    def test_declared_but_missing_skill_fails(self):
        with self.assertRaises(SkillConfigurationError):
            self.registry.visible_for(_agent("missing"))

    def test_activation_narrows_tools(self):
        session = SkillSession(
            _agent("alpha"),
            self.registry,
            ("read_lines", "search_text", "apply_patch"),
        )
        activation = session.activation("alpha")
        self.assertEqual(activation.tool_names, ("read_lines", "search_text"))
        self.assertTrue(activation.narrowed)
        self.assertIn("alpha", session.index_text())

    def test_empty_allowed_tools_inherits_agent_surface(self):
        session = SkillSession(
            _agent("beta"), self.registry, ("read_lines", "apply_patch")
        )
        activation = session.activation("beta")
        self.assertEqual(activation.tool_names, ("apply_patch", "read_lines"))
        self.assertFalse(activation.narrowed)

    def test_invisible_skill_cannot_be_activated(self):
        session = SkillSession(_agent("alpha"), self.registry, ("read_lines",))
        with self.assertRaises(SkillConfigurationError):
            session.activation("beta")


class SkillToolsTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        _write_skill(
            self.root,
            "alpha",
            allowed="allowed-tools: read_lines, run_skill_script",
            scripts={"scripts/run.py": "print(1)"},
        )
        registry = SkillRegistry(load_skills(self.root).skills)
        self.session = SkillSession(
            _agent("alpha"), registry, ("read_lines", "run_skill_script")
        )
        self.tools = {tool.spec.name: tool for tool in build_skill_tools(self.session)}

    def tearDown(self):
        self._tmp.cleanup()

    async def test_load_skill_returns_body_and_resources(self):
        outcome = await self.tools["load_skill"].run({"name": "alpha"}, _context())
        self.assertFalse(outcome.is_error)
        self.assertIn("先读取，再修改", outcome.content)
        self.assertIn("scripts/run.py", outcome.content)
        self.assertEqual(outcome.attributes["skill.name"], "alpha")

    async def test_load_unknown_skill_is_error(self):
        outcome = await self.tools["load_skill"].run({"name": "beta"}, _context())
        self.assertTrue(outcome.is_error)

    async def test_script_tool_is_mutating_and_guarded(self):
        tool = self.tools["run_skill_script"]
        self.assertTrue(tool.mutation)
        self.assertEqual(tool.authority_action, "execute_mutation")

        outcome = await tool.run(
            {"skill": "alpha", "script": "scripts/run.py"}, _context()
        )
        self.assertFalse(outcome.is_error)
        self.assertIn("[dry-run]", outcome.content)

    async def test_script_path_escape_is_rejected(self):
        outcome = await self.tools["run_skill_script"].run(
            {"skill": "alpha", "script": "../outside.py"}, _context()
        )
        self.assertTrue(outcome.is_error)
        self.assertIn("escapes", outcome.content)

    async def test_undeclared_script_is_rejected(self):
        (self.root / "alpha" / "helper.py").write_text("print(2)", encoding="utf-8")
        outcome = await self.tools["run_skill_script"].run(
            {"skill": "alpha", "script": "helper.py"}, _context()
        )
        self.assertTrue(outcome.is_error)
        self.assertIn("not declared", outcome.content)

    def test_load_only_mode_omits_script_tool(self):
        tools = build_skill_tools(self.session, include_scripts=False)
        self.assertEqual([tool.spec.name for tool in tools], ["load_skill"])

    async def test_on_activate_receives_narrowed_activation(self):
        seen = []
        tools = build_skill_tools(self.session, on_activate=seen.append)
        await tools[0].run({"name": "alpha"}, _context())
        self.assertEqual(seen[0].tool_names, ("read_lines", "run_skill_script"))


def _runtime_tools(calls: list) -> ToolRegistry:
    async def record(arguments, context):
        calls.append(context.trace_id)
        return ToolResult(content="ok")

    registry = ToolRegistry()
    for name in ("read_lines", "apply_patch"):
        registry.register(FunctionTool(
            name=name,
            description=name,
            parameters={"type": "object", "properties": {}},
            handler=record,
            mutation=name == "apply_patch",
        ))
    return registry


def _call(tool: str, call_id: str, **arguments) -> LLMResponse:
    return LLMResponse(tool_calls=(ToolCall(id=call_id, name=tool, arguments=arguments),))


class SkillRuntimeWiringTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        _write_skill(root, "alpha", allowed="allowed-tools: read_lines")
        self.skills = SkillRegistry(load_skills(root).skills)

    def tearDown(self):
        self._tmp.cleanup()

    def _runner(self, agent, llm, calls, *, skills=True, config=None):
        agents = AgentRegistry()
        agents.register(agent)
        return ChildAgentRunner(
            llm=llm,
            registry=agents,
            tool_registry=_runtime_tools(calls),
            config=config or RuntimeConfig(),
            tracer=NoopTracer(),
            events=EventBus(),
            store=InMemoryArtifactStore(),
            state=SharedState(),
            skill_registry=self.skills if skills else None,
        )

    async def _run(self, runner, agent):
        return await runner.run(
            DispatchRequest(agent=agent.name, task_objective="修复", expected_output="结论"),
            principal=Principal(user_id="u-1", roles=frozenset({"developer"})),
            session_id="s-1",
        )

    async def test_loaded_skill_narrows_tools_at_execution(self):
        agent = replace(_agent("alpha"), tools=("read_lines", "apply_patch"))
        seen_specs = []
        script = [
            _call("load_skill", "c1", name="alpha"),
            _call("apply_patch", "c2"),
            _call("read_lines", "c3"),
            LLMResponse(content="done"),
        ]

        def respond(messages, tools, model):
            seen_specs.append(sorted(spec.name for spec in tools))
            return script.pop(0)

        calls = []
        runner = self._runner(agent, ScriptedLLM(responder=respond), calls)
        result = await self._run(runner, agent)
        self.assertTrue(result.is_success, result.summary)
        self.assertEqual(len(calls), 1)
        self.assertIn("apply_patch", seen_specs[0])
        self.assertIn("load_skill", seen_specs[0])
        self.assertNotIn("apply_patch", seen_specs[1])
        self.assertIn("load_skill", seen_specs[1])

    async def test_skill_index_is_injected_into_system_prompt(self):
        agent = _agent("alpha")
        prompts = []

        def respond(messages, tools, model):
            prompts.append(messages[0].content)
            return LLMResponse(content="done")

        runner = self._runner(agent, ScriptedLLM(responder=respond), [])
        await self._run(runner, agent)
        self.assertIn("- alpha (v0.1.0)", prompts[0])

    async def test_declared_missing_skill_is_config_error(self):
        agent = _agent("missing")
        runner = self._runner(agent, ScriptedLLM(responses=[]), [])
        result = await self._run(runner, agent)
        self.assertEqual(result.error_code, "INVALID_AGENT_CONFIG")

    async def test_without_skill_registry_runtime_is_unchanged(self):
        agent = replace(_agent("alpha"), tools=("read_lines",))
        specs = []

        def respond(messages, tools, model):
            specs.append(sorted(spec.name for spec in tools))
            return LLMResponse(content="done")

        runner = self._runner(agent, ScriptedLLM(responder=respond), [], skills=False)
        result = await self._run(runner, agent)
        self.assertTrue(result.is_success, result.summary)
        self.assertNotIn("load_skill", specs[0])

    async def test_script_tool_requires_skills_and_role_grant(self):
        agent = replace(_agent(), tools=("run_skill_script",))
        runner = self._runner(agent, ScriptedLLM(responses=[]), [])
        result = await self._run(runner, agent)
        self.assertEqual(result.error_code, "INVALID_AGENT_CONFIG")

        agent = replace(_agent("alpha"), tools=("read_lines", "run_skill_script"))
        policy = ToolAccessPolicy(roles={"developer": frozenset({"read_lines"})})
        runner = self._runner(
            agent, ScriptedLLM(responses=[]), [],
            config=RuntimeConfig(tool_access=policy),
        )
        result = await self._run(runner, agent)
        self.assertEqual(result.error_code, "INVALID_AGENT_CONFIG")
        self.assertIn("run_skill_script", result.summary)

    def test_preflight_reports_skill_misconfiguration(self):
        agents = AgentRegistry()
        agents.register(_agent("missing"))
        outcome = resolve_launch_contract(
            agent="worker",
            registry=agents,
            tool_registry=ToolRegistry(),
            skill_names=self.skills.names(),
        )
        self.assertEqual(outcome.code, "missing_skill")


class SkillRoutingTest(unittest.TestCase):
    def test_keyword_router_matches_and_rejects_ties(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_skill(root, "alpha")
            _write_skill(root, "beta")
            skills = load_skills(root).skills
        router = KeywordSkillRouter()
        self.assertIsNone(router.route("帮我修复一个 bug", skills))
        self.assertEqual(router.route("please patch it", skills), None)
        single = (skills[0],)
        self.assertEqual(router.route("修复 bug", single).name, "alpha")


class GoldSetComparisonTest(unittest.TestCase):
    def test_guided_flow_wins_on_success_rate(self):
        free = [
            CaseOutcome("c1", True, 5, 100),
            CaseOutcome("c2", False, 6, 120),
        ]
        guided = [
            CaseOutcome("c1", True, 3, 90),
            CaseOutcome("c2", True, 3, 80),
        ]
        comparison = compare_strategies(free, guided)
        self.assertTrue(comparison.adopt)
        self.assertIn("success rate", comparison.reason)

    def test_no_gain_keeps_free_selection(self):
        free = [CaseOutcome("c1", True, 3, 80)]
        guided = [CaseOutcome("c1", True, 3, 80)]
        self.assertFalse(compare_strategies(free, guided).adopt)

    def test_case_sets_must_match(self):
        with self.assertRaises(ValueError):
            compare_strategies(
                [CaseOutcome("c1", True)], [CaseOutcome("c2", True)]
            )


if __name__ == "__main__":
    unittest.main()
