"""Tests for agent frontmatter, loading, registry, and launch preflight."""

import tempfile
import unittest
from pathlib import Path

from muti_agent.agents import (
    AgentRegistry,
    AgentSource,
    FrontmatterError,
    definition_from_metadata,
    load_agents,
    load_builtin_agents,
    parse_frontmatter,
    resolve_launch_contract,
)
from muti_agent.agents.definition import AgentDefinitionError
from muti_agent.core import (
    AgentDefinition,
    Principal,
    ToolRegistry,
    ToolSpec,
)

BUILTIN_NAMES = ["oracle", "researcher", "reviewer", "scout", "worker"]
BUILTIN_TOOLS = {
    "apply_patch",
    "list_dir",
    "list_symbols",
    "query_spans",
    "read_lines",
    "search_text",
}


class _StubTool:
    mutation = False
    authority_action = None

    def __init__(self, name: str) -> None:
        self.spec = ToolSpec(
            name=name,
            description="stub",
            parameters={"type": "object", "properties": {}},
        )

    async def run(self, arguments, context):
        raise AssertionError("stub tool must not run in preflight tests")


def _builtin_registry() -> AgentRegistry:
    registry = AgentRegistry()
    for agent in load_builtin_agents().agents:
        registry.register(agent)
    return registry


def _stub_tool_registry(names=BUILTIN_TOOLS) -> ToolRegistry:
    registry = ToolRegistry()
    for name in sorted(names):
        registry.register(_StubTool(name))
    return registry


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


class FrontmatterTest(unittest.TestCase):
    def test_scalar_list_mapping_and_block_scalars(self):
        document = parse_frontmatter(
            """---
name: demo
description: >
  第一行
  【何时调用】需要时
  【何时不调用】不需要时
tools: read_lines, search_text
enabled: true
maxTurns: 8
nested:
  scope: project
  path: MEMORY.md
items:
  - a
  - b
literal: |
  第一行
  第二行
---
body
"""
        )
        metadata = document.metadata
        self.assertEqual(metadata["name"], "demo")
        self.assertIn("【何时调用】需要时", metadata["description"])
        self.assertEqual(metadata["tools"], "read_lines, search_text")
        self.assertIs(metadata["enabled"], True)
        self.assertEqual(metadata["maxTurns"], 8)
        self.assertEqual(metadata["nested"], {"scope": "project", "path": "MEMORY.md"})
        self.assertEqual(metadata["items"], ["a", "b"])
        self.assertEqual(metadata["literal"], "第一行\n第二行")
        self.assertEqual(document.body, "body")

    def test_unclosed_fence_raises(self):
        with self.assertRaises(FrontmatterError):
            parse_frontmatter("---\nname: x\n")

    def test_plain_markdown_has_no_metadata(self):
        document = parse_frontmatter("hello\nworld")
        self.assertEqual(dict(document.metadata), {})
        self.assertEqual(document.body, "hello\nworld")


class DefinitionTest(unittest.TestCase):
    def test_aliases_and_type_conversion(self):
        agent = definition_from_metadata(
            {
                "name": "demo",
                "description": "【何时调用】x 【何时不调用】y",
                "tools": "read_lines, search_text",
                "acceptanceRole": "writer",
                "maxTurns": "6",
                "allowedRoles": ["developer"],
                "requiresMutationEvidence": "yes",
                "context": "fork",
            },
            "body",
        )
        self.assertEqual(agent.tools, ("read_lines", "search_text"))
        self.assertEqual(agent.acceptance_role, "writer")
        self.assertEqual(agent.max_turns, 6)
        self.assertEqual(agent.allowed_roles, ("developer",))
        self.assertTrue(agent.requires_mutation_evidence)
        self.assertEqual(agent.context, "fork")

    def test_missing_name_or_body_is_rejected(self):
        with self.assertRaises(AgentDefinitionError):
            definition_from_metadata({"description": "d"}, "body")
        with self.assertRaises(AgentDefinitionError):
            definition_from_metadata(
                {"name": "x", "description": "d"}, "   "
            )

    def test_invalid_context_is_rejected(self):
        with self.assertRaises(AgentDefinitionError):
            definition_from_metadata(
                {"name": "x", "description": "d", "context": "parallel"}, "body"
            )


class LoaderTest(unittest.TestCase):
    def test_builtin_agents_load_and_register(self):
        result = load_builtin_agents()
        self.assertEqual(result.diagnostics, ())
        self.assertEqual([agent.name for agent in result.agents], BUILTIN_NAMES)
        by_name = {agent.name: agent for agent in result.agents}
        self.assertEqual(by_name["oracle"].context, "fork")
        self.assertEqual(by_name["worker"].acceptance_role, "writer")
        self.assertTrue(by_name["worker"].requires_mutation_evidence)
        for agent in result.agents:
            self.assertIn("【何时调用】", agent.description)
            self.assertIn("【何时不调用】", agent.description)
            self.assertTrue(agent.system_prompt.strip())
        registry = AgentRegistry()
        for agent in result.agents:
            registry.register(agent)

    def test_incomplete_files_are_skipped_with_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "skipped.md", "---\nname: skipped\n---\nbody")
            _write(
                root / "empty.md",
                "---\nname: empty\n"
                "description: 【何时调用】x 【何时不调用】y\n---\n",
            )
            result = load_agents([AgentSource("test", root)])
            self.assertEqual(result.agents, ())
            self.assertEqual(len(result.diagnostics), 2)

    def test_later_source_overrides_earlier(self):
        with tempfile.TemporaryDirectory() as user, tempfile.TemporaryDirectory() as project:
            _write(
                Path(user) / "x.md",
                "---\nname: x\n"
                "description: 【何时调用】a 【何时不调用】b\n"
                "model: model-a\n---\nbody",
            )
            _write(
                Path(project) / "x.md",
                "---\nname: x\n"
                "description: 【何时调用】a 【何时不调用】b\n"
                "model: model-b\n---\nbody",
            )
            result = load_agents(
                [
                    AgentSource("user", Path(user)),
                    AgentSource("project", Path(project)),
                ]
            )
            self.assertEqual(len(result.agents), 1)
            self.assertEqual(result.agents[0].model, "model-b")
            self.assertEqual(len(result.diagnostics), 1)
            self.assertIn("overrides", result.diagnostics[0].message)


class RegistryTest(unittest.TestCase):
    def test_description_markers_and_name_are_enforced(self):
        with self.assertRaises(ValueError):
            AgentRegistry().register(
                AgentDefinition(name="plain", description="no markers", system_prompt="x")
            )
        with self.assertRaises(ValueError):
            AgentRegistry().register(
                AgentDefinition(
                    name="Bad-Name",
                    description="【何时调用】x 【何时不调用】y",
                    system_prompt="x",
                )
            )

    def test_rbac_and_recall_filter_unauthorized_agents(self):
        registry = _builtin_registry()
        analyst = Principal(user_id="u-1", roles=frozenset({"analyst"}))
        names = {agent.name for agent in registry.authorized(analyst)}
        self.assertIn("scout", names)
        self.assertIn("researcher", names)
        self.assertNotIn("worker", names)

        hits = [
            agent.name
            for agent in registry.recall("代码侦察 文件", principal=analyst, limit=3)
        ]
        self.assertIn("scout", hits)

    def test_resolve_allowed_applies_child_allowlist_and_rbac(self):
        registry = _builtin_registry()
        lead = AgentDefinition(
            name="lead",
            description="【何时调用】x 【何时不调用】y",
            system_prompt="p",
            tools=("subagent",),
            allowed_agents=("scout", "worker"),
            max_subagent_depth=1,
        )
        registry.register(lead)
        developer = Principal(user_id="dev", roles=frozenset({"developer"}))
        analyst = Principal(user_id="ana", roles=frozenset({"analyst"}))
        self.assertEqual(
            [agent.name for agent in registry.resolve_allowed(lead, developer)],
            ["scout", "worker"],
        )
        self.assertEqual(
            [agent.name for agent in registry.resolve_allowed(lead, analyst)],
            ["scout"],
        )


class PreflightTest(unittest.TestCase):
    def setUp(self):
        self.registry = _builtin_registry()
        self.tools = _stub_tool_registry()

    def test_ok_contract_is_stable(self):
        first = resolve_launch_contract(
            agent="scout", registry=self.registry, tool_registry=self.tools
        )
        self.assertTrue(first.ok, first.message)
        self.assertEqual(first.contract.agent, "scout")
        self.assertEqual(first.contract.context, "fresh")
        self.assertEqual(len(first.contract.digest), 16)
        second = resolve_launch_contract(
            agent="scout", registry=self.registry, tool_registry=self.tools
        )
        self.assertEqual(first.contract.digest, second.contract.digest)

    def test_unknown_agent(self):
        result = resolve_launch_contract(
            agent="missing", registry=self.registry, tool_registry=self.tools
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.code, "unknown_agent")

    def test_missing_tool_fails_closed(self):
        partial = _stub_tool_registry({"read_lines", "search_text"})
        result = resolve_launch_contract(
            agent="worker", registry=self.registry, tool_registry=partial
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.code, "missing_tool")
        self.assertIn("apply_patch", result.message)

    def test_restricted_agent(self):
        guest = Principal(user_id="guest", roles=frozenset({"guest"}))
        result = resolve_launch_contract(
            agent="worker",
            registry=self.registry,
            tool_registry=self.tools,
            principal=guest,
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.code, "restricted_agent")

    def test_depth_and_context_are_validated(self):
        too_deep = resolve_launch_contract(
            agent="scout",
            registry=self.registry,
            tool_registry=self.tools,
            depth=3,
        )
        self.assertEqual(too_deep.code, "max_depth_exceeded")
        bad_context = resolve_launch_contract(
            agent="scout",
            registry=self.registry,
            tool_registry=self.tools,
            context="parallel",
        )
        self.assertEqual(bad_context.code, "invalid_context")

    def test_nested_subagent_config(self):
        bad = AgentDefinition(
            name="delegator",
            description="【何时调用】x 【何时不调用】y",
            system_prompt="p",
            tools=("subagent",),
        )
        self.registry.register(bad)
        result = resolve_launch_contract(
            agent="delegator", registry=self.registry, tool_registry=self.tools
        )
        self.assertEqual(result.code, "invalid_subagent_config")

        good = AgentDefinition(
            name="delegator_good",
            description="【何时调用】x 【何时不调用】y",
            system_prompt="p",
            tools=("subagent",),
            allowed_agents=("scout",),
            max_subagent_depth=1,
        )
        self.registry.register(good)
        result = resolve_launch_contract(
            agent="delegator_good", registry=self.registry, tool_registry=self.tools
        )
        self.assertTrue(result.ok, result.message)


if __name__ == "__main__":
    unittest.main()
