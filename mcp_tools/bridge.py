"""把 MCP server 的工具表翻译成 agent_memory.loop 的 TOOLS 格式，并转发调用。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from mcp import Client
from mcp.types import TextContent

from .server import mcp


@dataclass(frozen=True)
class ToolResult:
    content: str
    is_error: bool = False
    structured: dict | None = None


def to_declarations(tools: Any) -> list[dict]:
    """MCP 的 input_schema 本身就是 JSON Schema，可以直接当 function.parameters 用。"""
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema,
            },
        }
        for tool in tools
    ]


class McpBridge:
    def __init__(self, client: Client, declarations: list[dict]) -> None:
        self._client = client
        self.declarations = declarations

    async def call(self, name: str, arguments: dict) -> ToolResult:
        result = await self._client.call_tool(name, arguments)
        # content 是多种 block 的联合类型，必须先 isinstance 才能取 .text
        text = "\n".join(
            block.text for block in result.content if isinstance(block, TextContent)
        )
        # 工具里 raise ToolError 不会让客户端抛异常，只会返回 is_error=True
        # content 给模型读，structured_content 给代码读，两边同时存在
        return ToolResult(
            content=text,
            is_error=bool(result.is_error),
            structured=result.structured_content,
        )


@asynccontextmanager
async def bridge(server: Any = mcp) -> AsyncIterator[McpBridge]:
    """Client 的整个生命周期就是 async with，出了块不能再用，所以连接必须由调用方持有。"""
    async with Client(server) as client:
        listed = await client.list_tools()
        yield McpBridge(client, to_declarations(listed.tools))
