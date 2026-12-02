"""可运行走查：python -m tracing.demo

覆盖：并发子协程上下文继承、LLM 首字事件、异常/超时/取消三种终态、
跨服务 traceparent 续接、大字段截断外置、敏感信息脱敏、背压丢弃。
"""

from __future__ import annotations

import asyncio

from .context import current_trace_id, init_trace_context, new_trace_id, trace_span
from .exporter import MemorySpanSink, SpanExporter, set_default_exporter
from .models import SpanRecord, group_by_parent
from .propagation import inject, server_context
from .truncate import InMemoryExternalStore


async def llm_step() -> None:
    async with trace_span(
        "llm", "deepseek-chat", **{"gen_ai.request.model": "deepseek-chat"}
    ) as span:
        prompt = (
            "请根据以下资料回答用户问题。" * 80
            + " api_key=sk-abc123def456ghi789 联系人手机号 13812345678"
        )
        span.set_attribute("gen_ai.prompt", prompt)
        await asyncio.sleep(0.05)
        span.add_event("gen_ai.first_token")
        await asyncio.sleep(0.05)
        span.set_attribute("gen_ai.usage.input_tokens", 1200)
        span.set_attribute("gen_ai.usage.output_tokens", 350)
        span.set_attribute("gen_ai.response.finish_reasons", ["stop"])


async def tool_ok() -> None:
    async with trace_span(
        "tool", "mcp:query_db", **{"tool.name": "query_db", "tool.call_id": "call_1"}
    ) as span:
        await asyncio.sleep(0.1)
        span.set_attribute("tool.result", "42 rows")


async def tool_bad() -> None:
    async with trace_span("tool", "mcp:send_mail", **{"tool.name": "send_mail"}) as span:
        await asyncio.sleep(0.02)
        raise ValueError("smtp auth failed")


async def tool_timeout() -> None:
    async with trace_span("tool", "mcp:slow_scan", **{"tool.name": "slow_scan"}):
        async with asyncio.timeout(0.05):
            await asyncio.sleep(1.0)


async def tool_cancelled() -> None:
    async with trace_span("tool", "mcp:long_poll", **{"tool.name": "long_poll"}):
        await asyncio.sleep(10)


async def sub_agent() -> None:
    async with trace_span(
        "agent",
        "worker_agent",
        **{"qiagent.node_id": "worker-1", "qiagent.step": 1},
    ):
        async with trace_span(
            "retrieval", "rag_search", **{"rag.query": "退货政策", "rag.top_k": 3}
        ) as span:
            await asyncio.sleep(0.03)
            span.set_attribute("rag.doc_ids", ["doc-7", "doc-9"])
            span.set_attribute("rag.rerank_scores", [0.91, 0.87])
        async with trace_span(
            "judge", "best_of_n_judge", **{"judge.model": "deepseek-chat"}
        ) as span:
            await asyncio.sleep(0.02)
            span.set_attribute("judge.winner", "candidate-2")


async def remote_mcp_call() -> None:
    async with trace_span("tool", "http:mcp_server", kind="CLIENT") as span:
        headers = inject({})
        span.set_attribute("http.traceparent", headers.get("traceparent"))
        await asyncio.sleep(0.01)
        # 模拟独立部署的 MCP Server：解析请求头后开 SERVER Span
        with server_context(headers):
            async with trace_span("tool", "mcp:query_db", kind="SERVER") as server_span:
                await asyncio.sleep(0.02)
                server_span.set_attribute("tool.result", "ok")


def backpressure_demo() -> None:
    print("== 背压保护：队列满直接丢弃 ==")
    exporter = SpanExporter(MemorySpanSink(), queue_maxsize=2)
    for index in range(5):
        exporter.enqueue_nowait(
            SpanRecord(
                trace_id="t" * 32,
                span_id=f"{index:016x}",
                span_type="tool",
                name=f"overflow-{index}",
                start_time=0.0,
            )
        )
    print(f"入队 5 条，队列容量 2 -> dropped = {exporter.dropped}")
    print()


def print_tree(
    tree: dict[str | None, list[SpanRecord]],
    parent: str | None = None,
    indent: int = 0,
) -> None:
    for span in tree.get(parent, []):
        print(
            "  " * indent
            + f"[{span.span_type}/{span.kind}] {span.name} "
            f"status={span.status} {span.duration_ms}ms "
            f"span={span.span_id} parent={span.parent_span_id}"
        )
        print_tree(tree, span.span_id, indent + 1)


async def main() -> None:
    store = InMemoryExternalStore(session_id="demo-session")
    sink = MemorySpanSink()
    exporter = SpanExporter(
        sink, batch_size=5, flush_interval=0.3, external_store=store
    )
    set_default_exporter(exporter)
    exporter.start()

    run_id = new_trace_id()
    init_trace_context(run_id)

    async with trace_span(
        "agent",
        "master_agent",
        **{"qiagent.session_id": "demo-session", "qiagent.step": 0},
    ) as root:
        await llm_step()
        await asyncio.gather(tool_ok(), tool_bad(), return_exceptions=True)
        await asyncio.create_task(sub_agent())
        try:
            await tool_timeout()
        except TimeoutError:
            pass
        task = asyncio.create_task(tool_cancelled())
        await asyncio.sleep(0.02)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        await remote_mcp_call()
        root.set_attribute("qiagent.final_answer", "已查询数据库并汇总回答")

    await exporter.aclose()

    print("== 调用树（由落盘 Span 按 parent_span_id 重构） ==")
    print(f"trace_id = run_id = {run_id}")
    print_tree(group_by_parent(sink.spans))
    print()

    trace_ids = {span.trace_id for span in sink.spans}
    print(f"全部 {len(sink.spans)} 条 Span 共享同一 trace_id: {trace_ids == {run_id}}")
    print()

    print("== 大字段截断 + 脱敏（导出后的 llm.prompt） ==")
    llm_span = next(span for span in sink.spans if span.span_type == "llm")
    prompt = llm_span.attributes["gen_ai.prompt"]
    print(prompt[:120] + " ...... " + prompt[-90:])
    print(f"外置存储对象数: {len(store.objects)}")
    full = next(iter(store.objects.values()))
    print(f"外置完整内容已脱敏: {'sk-***' in full and '***phone***' in full}")
    print(f"first_token 事件: {[event.name for event in llm_span.events]}")
    print()

    backpressure_demo()
    set_default_exporter(None)


if __name__ == "__main__":
    asyncio.run(main())