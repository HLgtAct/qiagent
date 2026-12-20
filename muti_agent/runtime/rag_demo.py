from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Iterable
from pathlib import Path

from ..agents.registry import AgentRegistry
from ..core.llm import LLMProvider, LLMResponse
from ..core.models import Principal, ToolCall, UserRequest
from ..core.tools import ToolRegistry
from ..rag import InMemoryDocumentRetriever, load_documents
from .direct import DirectOrchestrator
from .rag_tools import RAG_SEARCH_TOOL, build_rag_search_tool


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOCUMENTS = ("agents/researcher.md", "skills/evidence-research/SKILL.md")


class OfflineRagLLM:
    async def complete(self, messages, *, tools=(), model=None, temperature=0.0):
        latest = messages[-1]
        if latest.role != "tool":
            query = next(message.content for message in reversed(messages) if message.role == "user")
            return LLMResponse(tool_calls=(ToolCall(
                id="rag-demo-search", name=RAG_SEARCH_TOOL, arguments={"query": query},
            ),))
        if latest.is_error:
            return LLMResponse(content=f"检索失败：{latest.content}")
        payload = json.loads(latest.content)
        if not payload["evidence"]:
            return LLMResponse(content="未检索到相关文档证据，无法据此作答；可换关键词再查。")
        evidence = "\n\n".join(
            f"[{hit['citation']}] score={hit['score']}\n{hit['text']}"
            for hit in payload["evidence"]
        )
        return LLMResponse(content="离线演示检索证据（未调用真实生成模型）：\n" + evidence)


def build_rag_demo(
    root: str | Path = REPO_ROOT,
    documents: Iterable[str | Path] = DEFAULT_DOCUMENTS,
    *,
    llm: LLMProvider | None = None,
) -> DirectOrchestrator:
    retriever = InMemoryDocumentRetriever(load_documents(root, documents))
    tools = ToolRegistry()
    tools.register(build_rag_search_tool(retriever))
    return DirectOrchestrator(
        llm=llm or OfflineRagLLM(),
        registry=AgentRegistry(),
        tool_registry=tools,
        main_tools=(RAG_SEARCH_TOOL,),
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description="零新增依赖的本地 RAG 演示：哈希检索，不下载模型。")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--document", action="append", help="相对 root 的 md/txt 文件，可重复指定")
    parser.add_argument("--query", default="文档检索 文件 行号 原文 证据")
    args = parser.parse_args()
    try:
        orchestrator = build_rag_demo(
            args.root, args.document if args.document is not None else DEFAULT_DOCUMENTS,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    response = await orchestrator.handle(UserRequest(
        text=args.query,
        session_id="rag-demo-session",
        principal=Principal(user_id="rag-demo", roles=frozenset({"analyst"})),
    ))
    print("embedding: feature hashing, not semantic; generation: offline scripted")
    print("status:", response.execution_status, "turns:", response.turns)
    print(response.text)


if __name__ == "__main__":
    asyncio.run(main())
