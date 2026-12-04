"""不接 agent 循环，直接看 MCP 工具表和调用结果长什么样。

运行：python -X utf8 -m mcp_tools.demo
"""

from __future__ import annotations

import json

import anyio

from .bridge import bridge

CALLS: tuple[tuple[str, dict], ...] = (
    ("list_dir", {"path": "."}),
    ("read_lines", {"path": "agent_memory/loop.py", "start": 145, "count": 6}),
    ("search_text", {"keyword": "ALLOWED_COMMANDS", "suffix": ".py", "max_hits": 5}),
    ("read_lines", {"path": "../../Windows/System32/drivers/etc/hosts"}),
    ("list_symbols", {"path": "mcp_tools/server.py"}),
    ("query_spans", {"path": "spans.jsonl", "span_type": "llm"}),
    ("sqlite_query", {"db_path": "spans.jsonl", "sql": "DROP TABLE t"}),
)


async def main() -> None:
    async with bridge() as tools:
        print(json.dumps(tools.declarations, ensure_ascii=False, indent=2))
        for name, arguments in CALLS:
            result = await tools.call(name, arguments)
            print(f"\n=== {name}({arguments}) is_error={result.is_error} ===")
            print(result.content)
            if result.structured is not None:
                print(f"--- structured_content ---\n{result.structured}")


if __name__ == "__main__":
    anyio.run(main)
