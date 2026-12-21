"""End-to-end direct-loop demo: python -m muti_agent.runtime.demo.

The parent dispatches scout and reviewer in parallel, each child uses a
read-only workspace tool, and the parent synthesizes both envelopes.
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from observability.tracing import MemorySpanSink, SpanExporter, set_default_exporter

from ..agents.loader import load_builtin_agents
from ..agents.registry import AgentRegistry
from ..core.config import RuntimeConfig
from ..core.events import EventBus
from ..core.llm import LLMResponse
from ..core.models import Principal, ToolCall, Usage, UserRequest
from ..core.state import SharedState
from ..core.storage import InMemoryArtifactStore
from ..core.tools import ToolRegistry
from ..rag import InMemoryDocumentRetriever, load_documents
from ..skills import RUN_SKILL_SCRIPT_TOOL, SkillRegistry, load_skills
from .direct import DirectOrchestrator
from .docker_python_tool import SANDBOX_PYTHON_TOOL, build_docker_python_tool
from .rag_tools import RAG_SEARCH_TOOL, build_rag_search_tool
from .tracing import ObservabilityTracer
from .workspace_tools import build_workspace_tools

REPO_ROOT = Path(__file__).resolve().parents[2]


class DemoLLM:
    """Deterministic provider: routes by the child system prompt."""

    def __init__(self) -> None:
        self.calls = {"main": 0, "scout": 0, "reviewer": 0}

    async def complete(
        self, messages, *, tools=(), model=None, temperature=0.0
    ) -> LLMResponse:
        system = messages[0].content
        if "You are the main agent" in system:
            self.calls["main"] += 1
            if any(tool.name == SANDBOX_PYTHON_TOOL for tool in tools):
                if self.calls["main"] == 1:
                    return LLMResponse(
                        content="",
                        tool_calls=(ToolCall(
                            id="d-sandbox", name=SANDBOX_PYTHON_TOOL,
                            arguments={"code": "print(sum(range(1, 11)))"},
                        ),),
                    )
                return LLMResponse(content=messages[-1].content)
            if self.calls["main"] == 1:
                return LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="d-scout",
                            name="dispatch_scout",
                            arguments={
                                "task_objective": (
                                    "读取 agents/scout.md 前 12 行，"
                                    "确认它的工具白名单与职责"
                                ),
                                "context_summary": "仓库根目录",
                                "expected_output": "文件路径 + 工具清单 + 一句话职责",
                            },
                        ),
                        ToolCall(
                            id="d-reviewer",
                            name="dispatch_reviewer",
                            arguments={
                                "task_objective": (
                                    "检索 preflight.py 中 missing_tool 分支，"
                                    "说明工具缺失时的失败语义"
                                ),
                                "context_summary": "仓库根目录",
                                "expected_output": "证据路径 + 失败语义结论",
                            },
                        ),
                    ),
                    usage=Usage(input_tokens=20, output_tokens=10),
                )
            return LLMResponse(
                content=(
                    "结论：scout 声明了 4 个只读工具并负责代码侦察；"
                    "reviewer 确认 preflight 在工具未注册时 fail closed。"
                ),
                usage=Usage(input_tokens=30, output_tokens=15),
            )

        if "你是代码库侦察子 Agent" in system:
            self.calls["scout"] += 1
            if self.calls["scout"] == 1:
                return LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="s-read",
                            name="read_lines",
                            arguments={
                                "path": "agents/scout.md",
                                "start": 1,
                                "count": 12,
                            },
                        ),
                    ),
                    usage=Usage(input_tokens=10, output_tokens=4),
                )
            return LLMResponse(
                content=(
                    "scout：agents/scout.md 声明 tools: list_dir, read_lines, "
                    "search_text, list_symbols；职责是代码侦察。"
                ),
                usage=Usage(input_tokens=15, output_tokens=8),
            )

        if "你是只读评审子 Agent" in system:
            self.calls["reviewer"] += 1
            if self.calls["reviewer"] == 1:
                return LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="r-search",
                            name="search_text",
                            arguments={
                                "keyword": "missing_tool",
                                "path": "muti_agent/agents/preflight.py",
                                "max_hits": 5,
                            },
                        ),
                    ),
                    usage=Usage(input_tokens=10, output_tokens=4),
                )
            return LLMResponse(
                content=(
                    "reviewer：preflight 的 missing_tool 分支在工具未注册时"
                    "拒绝启动，属于失败关闭。"
                ),
                usage=Usage(input_tokens=15, output_tokens=8),
            )

        raise AssertionError(f"unexpected prompt: {system[:80]}")


def build_demo(*, sandbox_image: str | None = None):
    registry = AgentRegistry()
    for agent in load_builtin_agents().agents:
        registry.register(agent)

    tools = ToolRegistry()
    for tool in build_workspace_tools(REPO_ROOT):
        tools.register(tool)
    documents = load_documents(REPO_ROOT, (
        "agents/researcher.md", "skills/evidence-research/SKILL.md",
    ))
    tools.register(build_rag_search_tool(InMemoryDocumentRetriever(documents)))
    main_tools = (RAG_SEARCH_TOOL,)
    if sandbox_image is not None:
        tools.register(build_docker_python_tool(sandbox_image))
        main_tools += (SANDBOX_PYTHON_TOOL,)

    # apply_patch is not wired in the demo, but skills may legitimately reference it.
    loaded = load_skills(
        known_tools={*tools.names(), RUN_SKILL_SCRIPT_TOOL, "apply_patch"}
    )
    for diagnostic in loaded.diagnostics:
        print(f"[skill] {diagnostic.path}: {diagnostic.message}")

    sink = MemorySpanSink()
    exporter = SpanExporter(sink, flush_interval=0.01)
    exporter.start()
    set_default_exporter(exporter)

    orchestrator = DirectOrchestrator(
        llm=DemoLLM(),
        registry=registry,
        tool_registry=tools,
        config=RuntimeConfig(),
        tracer=ObservabilityTracer(),
        events=EventBus(),
        store=InMemoryArtifactStore(),
        state=SharedState(),
        main_tools=main_tools,
        skill_registry=SkillRegistry(loaded.skills),
    )
    return orchestrator, exporter, sink


async def main(*, sandbox_image: str | None = None) -> int:
    orchestrator, exporter, sink = build_demo(sandbox_image=sandbox_image)
    try:
        response = await orchestrator.handle(
            UserRequest(
                text=(
                    "在沙箱中计算 1 到 10 的和" if sandbox_image is not None
                    else "并行检查 scout 的职责与 reviewer 的失败语义"
                ),
                session_id="demo-session",
                principal=Principal(user_id="demo", roles=frozenset({"analyst"})),
            )
        )
    finally:
        await exporter.aclose()
    sandbox_status = None
    if sandbox_image is None:
        print("status:", response.execution_status, response.status)
    else:
        sandbox_status = next((
            span.attributes["sandbox.status"] for span in sink.spans
            if "sandbox.status" in span.attributes
        ), "not_run")
        print("sandbox:", sandbox_status)
    print("answer:")
    print(response.text)
    print("\nresults:")
    for result in response.results:
        print(result.to_json())
    print("\nspans:")
    for span in sorted(sink.spans, key=lambda item: item.start_time):
        print(
            f"  {span.span_type:6} {span.name:16} "
            f"{span.status:8} parent={span.parent_span_id}"
        )
    return int(sandbox_status not in (None, "ok"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sandbox-image", help="已存在于 Docker 中的可信 Linux Python 镜像")
    raise SystemExit(asyncio.run(main(sandbox_image=parser.parse_args().sandbox_image)))
