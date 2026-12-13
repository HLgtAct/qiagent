"""Skill layer tests: loading, visibility, activation, script boundary, eval."""

import tempfile
import unittest
from pathlib import Path

from muti_agent.core import (
    AgentDefinition,
    EventBus,
    InMemoryArtifactStore,
    Principal,
    SharedState,
    ToolContext,
    ToolRegistry,
)
from muti_agent.runtime import NoopTracer
from muti_agent.skills import (
    CaseOutcome,
    DryRunScriptRunner,
    KeywordSkillRouter,
    SkillConfigurationError,
    SkillRegistry,
    SkillSession,
    build_skill_tools,
    compare_strategies,
    load_skills,
    register_skill_tools,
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

    def test_register_skill_tools(self):
        registry = ToolRegistry()
        names = register_skill_tools(
            registry, self.session, DryRunScriptRunner()
        )
        self.assertEqual(names, ("load_skill", "run_skill_script"))
        self.assertTrue(registry.contains("load_skill"))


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
