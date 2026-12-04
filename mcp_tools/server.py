"""只读工具的 MCP server。

六个工具都限制在 WORKSPACE_ROOT 内，且都不经过 shell：
list_dir      列目录
read_lines    按行号范围读文本
search_text   字面子串搜索
list_symbols  用 ast 列出 Python 定义（结构化返回）
query_spans   筛选并汇总 JSONL 轨迹
sqlite_query  只读 SELECT
"""

from __future__ import annotations

import ast
import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Iterator

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

WORKSPACE_ROOT = Path(os.environ.get("QIAGENT_WORKSPACE", ".")).resolve()
MAX_ENTRIES = 200
MAX_LINES = 200
MAX_LINE_CHARS = 400
MAX_HITS = 50
MAX_SYMBOLS = 200
MAX_SPANS = 200
MAX_ROWS = 200
MAX_FILE_BYTES = 2_000_000
SKIP_DIRS = {".git", ".venv", "__pycache__", "node_modules"}

mcp = MCPServer(
    "qiagent-fs",
    instructions="只读文件访问。所有路径都相对工作区根目录，不要传绝对路径。",
)


def _resolve(path: str) -> Path:
    # resolve() 会展开符号链接，所以指向工作区外的软链也在这里被拦下
    candidate = (WORKSPACE_ROOT / path).resolve()
    if candidate != WORKSPACE_ROOT and WORKSPACE_ROOT not in candidate.parents:
        raise ToolError(f"路径越出工作区：{path}")
    return candidate


def _walk(root: Path) -> Iterator[Path]:
    for entry in sorted(root.iterdir(), key=lambda item: item.name.lower()):
        if entry.is_symlink():
            continue
        if entry.is_dir():
            if entry.name in SKIP_DIRS or entry.name.startswith("."):
                continue
            yield from _walk(entry)
        elif entry.is_file():
            yield entry


@mcp.tool()
def list_dir(path: str = ".", include_hidden: bool = False) -> str:
    """列出目录下的直接子项，每行一个：类型 相对路径 字节数。

    何时调用：需要知道某个目录里有什么文件。
    何时不调用：已知文件名时直接用 read_lines；要看子目录内容要再次调用本工具。
    """
    target = _resolve(path)
    if not target.is_dir():
        raise ToolError(f"不是目录：{path}")
    rows: list[str] = []
    for child in sorted(target.iterdir(), key=lambda item: (item.is_file(), item.name.lower())):
        if not include_hidden and child.name.startswith("."):
            continue
        kind = "dir " if child.is_dir() else "file"
        try:
            size = "-" if child.is_dir() else str(child.stat().st_size)
        except OSError:
            size = "?"
        rows.append(f"{kind} {child.relative_to(WORKSPACE_ROOT).as_posix()} {size}")
    if not rows:
        return f"[空目录] {path}"
    if len(rows) > MAX_ENTRIES:
        head = "\n".join(rows[:MAX_ENTRIES])
        return f"{head}\n[只显示前 {MAX_ENTRIES} 项，共 {len(rows)} 项]"
    return "\n".join(rows)


@mcp.tool()
def read_lines(path: str, start: int = 1, count: int = 50) -> str:
    """按行号范围读取 UTF-8 文本文件，返回“行号<TAB>内容”。

    何时调用：已知文件路径，要看其中一段。
    何时不调用：不知道文件在哪时先用 search_text；本工具不做全文搜索。
    """
    if start < 1:
        raise ToolError("start 必须 >= 1")
    if count < 1 or count > MAX_LINES:
        raise ToolError(f"count 必须在 1..{MAX_LINES} 之间")
    target = _resolve(path)
    if not target.is_file():
        raise ToolError(f"不是文件：{path}")
    try:
        text = target.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ToolError(f"不是 UTF-8 文本：{path}") from exc
    lines = text.splitlines()
    if start > len(lines):
        return f"[文件共 {len(lines)} 行，start={start} 超出范围]"
    picked = lines[start - 1 : start - 1 + count]
    return "\n".join(
        f"{number}\t{line[:MAX_LINE_CHARS]}{'…' if len(line) > MAX_LINE_CHARS else ''}"
        for number, line in enumerate(picked, start=start)
    )


@mcp.tool()
def search_text(keyword: str, path: str = ".", suffix: str = "", max_hits: int = 20) -> str:
    """在工作区内按字面子串搜索文本，返回“相对路径:行号:内容”。

    何时调用：需要定位某个标识符或字符串出现在哪些文件里。
    何时不调用：已知文件路径时用 read_lines；本工具不解析正则表达式。
    """
    if not keyword.strip():
        raise ToolError("keyword 不能为空")
    if max_hits < 1 or max_hits > MAX_HITS:
        raise ToolError(f"max_hits 必须在 1..{MAX_HITS} 之间")
    root = _resolve(path)
    if not root.is_dir():
        raise ToolError(f"不是目录：{path}")
    needle = keyword.casefold()
    hits: list[str] = []
    for file in _walk(root):
        if suffix and file.suffix != suffix:
            continue
        try:
            if file.stat().st_size > MAX_FILE_BYTES:
                continue
            text = file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            if needle not in line.casefold():
                continue
            rel = file.relative_to(WORKSPACE_ROOT).as_posix()
            hits.append(f"{rel}:{number}:{line[:MAX_LINE_CHARS]}")
            if len(hits) >= max_hits:
                return "\n".join(hits) + f"\n[已达 max_hits={max_hits} 上限，可能还有命中]"
    if not hits:
        return f"[无命中] keyword={keyword!r} path={path!r} suffix={suffix!r}"
    return "\n".join(hits)


class Symbol(BaseModel):
    kind: str
    name: str
    line: int
    end_line: int
    parent: str


class SymbolPage(BaseModel):
    path: str
    total: int
    truncated: bool
    symbols: list[Symbol]


def _symbol(kind: str, node: ast.AST, parent: str = "") -> Symbol:
    return Symbol(
        kind=kind,
        name=getattr(node, "name", "?"),
        line=node.lineno,
        end_line=getattr(node, "end_lineno", None) or node.lineno,
        parent=parent,
    )


def _collect_symbols(tree: ast.Module) -> list[Symbol]:
    found: list[Symbol] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found.append(_symbol("function", node))
        elif isinstance(node, ast.ClassDef):
            found.append(_symbol("class", node))
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    found.append(_symbol("method", child, node.name))
    return found


@mcp.tool()
def list_symbols(path: str) -> SymbolPage:
    """列出 Python 文件顶层的函数、类以及类里的方法，含起止行号。

    何时调用：需要知道某个 .py 文件有哪些定义、某个名字在哪一行。
    何时不调用：只看某段源码时用 read_lines；函数内部的嵌套定义不在返回里。
    """
    target = _resolve(path)
    if not target.is_file():
        raise ToolError(f"不是文件：{path}")
    if target.suffix != ".py":
        raise ToolError(f"只支持 .py 文件：{path}")
    try:
        tree = ast.parse(target.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        raise ToolError(f"语法错误，无法解析 {path}：第 {exc.lineno} 行 {exc.msg}") from exc
    symbols = _collect_symbols(tree)
    return SymbolPage(
        path=path,
        total=len(symbols),
        truncated=len(symbols) > MAX_SYMBOLS,
        symbols=symbols[:MAX_SYMBOLS],
    )


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


@mcp.tool()
def query_spans(
    path: str = "spans.jsonl",
    trace_id: str = "",
    span_type: str = "",
    status: str = "",
    limit: int = 20,
) -> str:
    """按条件筛选 JSONL 轨迹文件里的 span，返回一行汇总加若干条明细。

    何时调用：需要统计某次运行的 span 数量、耗时或 token 用量。
    何时不调用：要看完整原始记录时用 read_lines；本工具只投影固定字段。
    """
    if limit < 1 or limit > MAX_SPANS:
        raise ToolError(f"limit 必须在 1..{MAX_SPANS} 之间")
    target = _resolve(path)
    if not target.is_file():
        raise ToolError(f"不是文件：{path}")
    matched: list[dict] = []
    bad_lines = 0
    for raw in target.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError:
            bad_lines += 1
            continue
        if trace_id and record.get("trace_id") != trace_id:
            continue
        if span_type and record.get("span_type") != span_type:
            continue
        if status and record.get("status") != status:
            continue
        matched.append(record)
    if not matched:
        return (
            f"[无命中] path={path!r} trace_id={trace_id!r} "
            f"span_type={span_type!r} status={status!r}"
        )
    total_ms = 0.0
    input_tokens = 0
    output_tokens = 0
    rows: list[str] = []
    for record in matched:
        attributes = record.get("attributes") or {}
        start = record.get("start_time")
        end = record.get("end_time")
        duration = (
            (end - start) * 1000
            if isinstance(start, (int, float)) and isinstance(end, (int, float))
            else 0.0
        )
        used_in = _as_int(attributes.get("gen_ai.usage.input_tokens"))
        used_out = _as_int(attributes.get("gen_ai.usage.output_tokens"))
        total_ms += duration
        input_tokens += used_in
        output_tokens += used_out
        rows.append(
            f"{record.get('span_id', '?')} {record.get('span_type', '?')} "
            f"{record.get('name', '?')} {record.get('status', '?')} "
            f"{duration:.1f}ms in={used_in} out={used_out}"
        )
    summary = (
        f"共 {len(matched)} 条 span，合计 {total_ms:.1f}ms，"
        f"input_tokens={input_tokens}，output_tokens={output_tokens}"
    )
    if bad_lines:
        summary += f"；另有 {bad_lines} 行不是合法 JSON，已跳过"
    body = "\n".join(rows[:limit])
    if len(rows) > limit:
        body += f"\n[只显示前 {limit} 条，共 {len(rows)} 条]"
    return f"{summary}\n{body}"


class QueryPage(BaseModel):
    columns: list[str]
    rows: list[list[Any]]
    truncated: bool


ALLOWED_SQLITE_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
}


def _readonly_authorizer(
    action: int, arg1: Any, arg2: Any, dbname: Any, source: Any
) -> int:
    # authorizer 才是真正的边界；上面的首词检查只负责给出好懂的报错
    return sqlite3.SQLITE_OK if action in ALLOWED_SQLITE_ACTIONS else sqlite3.SQLITE_DENY


@mcp.tool()
def sqlite_query(db_path: str, sql: str, limit: int = 50) -> QueryPage:
    """对工作区内的 SQLite 库执行只读查询，返回列名和行。

    何时调用：需要统计或筛选 .db 里的数据，语句必须是 SELECT 或 WITH 开头。
    何时不调用：需要写数据时本工具一律拒绝；库文件不存在时先确认路径。
    """
    if limit < 1 or limit > MAX_ROWS:
        raise ToolError(f"limit 必须在 1..{MAX_ROWS} 之间")
    statement = sql.strip().rstrip(";").strip()
    if not statement:
        raise ToolError("sql 不能为空")
    first = statement.split(None, 1)[0].lower()
    if first not in ("select", "with"):
        raise ToolError(f"只允许 SELECT 或 WITH 开头的语句，收到：{first!r}")
    target = _resolve(db_path)
    if not target.is_file():
        raise ToolError(f"不是文件：{db_path}")
    connection = sqlite3.connect(f"{target.as_uri()}?mode=ro", uri=True)
    try:
        connection.set_authorizer(_readonly_authorizer)
        cursor = connection.execute(statement)
        columns = [item[0] for item in cursor.description or []]
        rows = cursor.fetchmany(limit + 1)
    except sqlite3.Error as exc:
        raise ToolError(f"查询失败：{exc}") from exc
    finally:
        connection.close()
    return QueryPage(
        columns=columns,
        rows=[list(row) for row in rows[:limit]],
        truncated=len(rows) > limit,
    )


if __name__ == "__main__":
    mcp.run()
