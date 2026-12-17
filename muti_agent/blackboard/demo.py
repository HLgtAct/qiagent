"""Deterministic walkthrough of the Redis blackboard.

Run with: python -m muti_agent.blackboard.demo

No Redis server, API key, or third-party package is required: ``FakeRedis``
implements the command subset the blackboard actually sends, and the child is a
plain async function instead of an LLM.
"""

from __future__ import annotations

import asyncio

from muti_agent.blackboard import (
    BestOfNPolicy,
    BlackboardFacade,
    BlackboardHandoff,
    DistributedLock,
    FakeRedis,
    HealthPolicy,
    HydrationPolicy,
    InMemoryBlackboard,
    InMemoryObjectStore,
    InMemorySnapshotStore,
    MemoryTraceSink,
    MissingRefError,
    ObservationDenoiser,
    PlanStateMachine,
    RedisBlackboard,
    Slot,
    SnapshotService,
    TraceExporter,
    fold_and_commit,
    run_child_with_blackboard,
)

TRACE_ID = "trace_demo_001"


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def pseudo_random_text(size: int) -> str:
    """Deterministic, poorly-compressible text for the spill demo."""

    state = 0x2545F491
    digits = "0123456789abcdef"
    chars: list[str] = []
    for _ in range(size):
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        chars.append(digits[state & 0xF])
    return "".join(chars)


async def main() -> None:
    redis = FakeRedis()
    objects = InMemoryObjectStore()
    primary = RedisBlackboard(redis, TRACE_ID, object_store=objects)
    facade = BlackboardFacade(primary, policy=HealthPolicy(cooldown_s=0.0))
    handoff = BlackboardHandoff(facade)
    denoiser = ObservationDenoiser(facade)

    section("1. 入口消噪：超长工具结果溢写 raw_obs")
    long_page = "\n".join(
        f"第{index}段：产品页面原文，包含价格、库存、交付条款与售后说明。" * 3
        for index in range(1, 61)
    )
    observation = await denoiser.denoise(tool_name="web_fetch", content=long_page)
    if observation.ref is None:
        raise RuntimeError("demo expects the observation to be denoised")
    print(f"原文 {observation.original_chars} 字 -> 注入 {len(observation.content)} 字")
    print(f"句柄 {observation.ref.handle}")
    print(observation.content[:160].replace("\n", " ") + " ...")
    assert len(await facade.read(observation.ref)) == len(long_page)
    print("回读黑板原文长度校验通过")
    page_handle = f"bb://{observation.ref.slot.member}"  # unpinned: resolve latest

    section("2. 出口折叠：子 Agent 只交回句柄和摘要")
    evidence = {
        "source_url": "https://example.com/q3-report",
        "revenue": "12.4 亿元",
        "growth": "+18%",
        "raw_obs": observation.ref.handle,
    }
    envelope = await handoff.inbound(
        slot=Slot("evidence", "ev_01"),
        output=evidence,
        summary="2026Q3 报告：营收 12.4 亿元，同比 +18%，毛利率 42%。",
        source="research_agent",
        kind="json",
        score=86,
    )
    print(envelope.to_json())

    section("3. Master 只读摘要：上下文中只有句柄")
    for summary in await handoff.master_view(limit=5):
        print(f"{summary.handle}  {summary.kind:<5s}  {summary.summary}")

    section("4. 并发写同一槽位：INCR 分配版本，永不覆盖")
    async def write_draft(index: int):
        await asyncio.sleep(0.01 * index)
        return await fold_and_commit(
            facade,
            Slot("drafts", "summary"),
            f"草稿正文 {index}",
            summary=f"第 {index} 版摘要",
            source=f"writer_{index}",
            kind="text",
            score=60 + index * 5,
        )

    drafts = await asyncio.gather(*(write_draft(index) for index in range(1, 4)))
    print("版本:", [draft.ref_id for draft in drafts])
    print("最新版本:", await facade.latest_version(Slot("drafts", "summary")))

    section("5. 下游注水：两次 Pipeline 批量解析 bb://")
    payload = {
        "task_objective": "核对 Q3 财报并给出结论",
        "evidence": ["bb://evidence/ev_01"],
        "page": page_handle,
        "draft": drafts[1].ref_id,
    }
    redis.take_commands()
    hydration = await handoff.outbound(payload)
    commands = redis.take_commands()
    print(f"注入 {len(hydration.injected)} 个引用，约 {hydration.total_tokens} tokens")
    print("注水后 payload 的键:", sorted(hydration.payload.keys()))
    print(f"第一批 GET seq={commands.count('GET')} 次，第二批 HGET data={commands.count('HGET')} 次")
    print("命令序列:", commands)

    section("6. 双 Agent 交接：框架注水 -> 子 Agent -> 折叠回信封")
    async def child_agent(local_payload: dict) -> str:
        item = local_payload["evidence"][0]
        page = local_payload["page"]
        return (
            f"结论：营收 {item['revenue']}，同比 {item['growth']}；"
            f"已读原文 {len(page)} 字。"
        )

    round_trip = await run_child_with_blackboard(
        handoff,
        payload={
            "task_objective": "给出 Q3 结论",
            "evidence": ["bb://evidence/ev_01"],
            "page": page_handle,
        },
        child=child_agent,
        output_slot=Slot("drafts", "child_out"),
        summary="子 Agent 综合结论：增长由高端产品线驱动。",
        source="writer_agent",
        kind="text",
        score=91,
    )
    if round_trip.envelope is None:
        raise RuntimeError("handoff should fold the child output")
    print("回传信封:", round_trip.envelope.to_json())

    section("7. 超预算降级：只注入大纲与句柄")
    tight = BlackboardHandoff(
        facade, hydration_policy=HydrationPolicy(max_tokens_per_ref=200)
    )
    tight_result = await tight.outbound({"page": page_handle})
    print(
        "跳过:",
        [(item.ref.handle, item.reason, item.tokens) for item in tight_result.skipped],
    )
    print("page 字段前 200 字:\n" + str(tight_result.payload["page"])[:200])

    section("8. 虚假引用拦截")
    audit = await handoff.audit(
        f"结论见 {envelope.ref_id}，补充背景见 bb://evidence/ev_404。"
    )
    print("引用:", [ref.handle for ref in audit.refs])
    print("不存在的引用:", [ref.handle for ref in audit.dangling], "ok=", audit.ok)

    section("9. Critic 打分与 Best-of-N 降级")
    for index, score in enumerate((62, 88, 71), start=1):
        ref = await facade.write(
            Slot("drafts", "answer"),
            f"答案候选 {index}",
            summary=f"候选 {index}",
            source="writer_agent",
            kind="text",
        )
        await facade.set_score(ref, score)
    policy = BestOfNPolicy(pass_score=85, max_attempts=2)
    print("第 1 次 62 分后是否重写:", policy.should_rewrite(attempts=1, score=62))
    print("第 2 次 62 分后是否重写:", policy.should_rewrite(attempts=2, score=62))
    ranked, best_value = await policy.finalize_value(facade, Slot("drafts", "answer"))
    print(f"交付历史最高分: {ranked.ref.handle} score={ranked.score} value={best_value}")

    section("10. Lua 原子收敛：只有一条协程能推进计划")
    plan = PlanStateMachine(redis, TRACE_ID)
    required = {f"subtask_{index}" for index in range(1, 4)}

    async def finish(task_id: str) -> bool:
        await asyncio.sleep(0.01)
        return await plan.complete(task_id, required=required)

    flags = await asyncio.gather(*(finish(task_id) for task_id in sorted(required)))
    print("complete() 返回:", flags, "合计推进次数:", sum(flags))

    section("11. 分布式锁：SET NX PX + Lua 校验归属")
    shared = Slot("reports", "shared")
    holder = DistributedLock(redis, TRACE_ID, shared, ttl_ms=500, wait_ms=100)
    contender = DistributedLock(redis, TRACE_ID, shared, ttl_ms=500, wait_ms=50)
    async with holder:
        print("持有锁期间竞争者获取:", await contender.acquire())
        print("锁续期:", await holder.renew())
    print("释放后竞争者获取:", await contender.acquire())
    print("竞争者释放:", await contender.release())

    section("12. BigKey 防护：超阈值落对象存储")
    spill_board = RedisBlackboard(
        redis, "trace_demo_spill", object_store=objects, max_inline_bytes=256
    )
    big_text = pseudo_random_text(2_000)
    spill_ref = await spill_board.write(
        Slot("raw_obs", "big_doc"),
        big_text,
        summary="大对象溢写演示",
        source="web_fetch",
        kind="text",
    )
    spill_meta = await spill_board.meta(spill_ref)
    print(
        f"storage={spill_meta.storage} size={spill_meta.size_bytes}B "
        f"compressed={spill_meta.compressed_bytes}B"
    )
    print("对象地址:", spill_meta.object_url)
    print("对象存储累计字节:", objects.total_bytes)
    print("透明读取长度一致:", len(await spill_board.read(spill_ref)) == len(big_text))

    section("13. Redis 故障降级到进程内存")
    redis.inject_failure("模拟主从切换期间的连接中断")
    degraded_ref = await facade.write(
        Slot("evidence", "degraded"),
        {"note": "仅保存在本进程内存"},
        summary="降级期间写入",
        source="writer_agent",
        kind="json",
    )
    print("降级写入成功:", degraded_ref.handle, "degraded=", facade.degraded)
    print("降级读取:", await facade.read(degraded_ref))
    try:
        await facade.read(envelope.ref)
    except MissingRefError as exc:
        print("降级期间读不到 Redis 旧句柄（符合预期）:", exc)
    redis.reset_failures()
    print("恢复探测:", await facade.healthcheck(), "stats=", facade.stats.to_dict())
    print("恢复后旧句柄可读:", bool(await facade.read(envelope.ref)))
    print("恢复后降级句柄仍可读:", await facade.read(degraded_ref))

    section("14. HITL 暂停快照与回填")
    snapshots = InMemorySnapshotStore()
    service = SnapshotService(snapshots)
    snapshot = await service.pause(facade)
    print("快照版本数:", len(snapshot.slots))
    restored = InMemoryBlackboard("trace_demo_resumed")
    print("回填版本数:", await service.resume(restored, snapshot))
    restored_best = await BestOfNPolicy(pass_score=85).finalize(
        restored, Slot("drafts", "answer")
    )
    print("回填后最高分版本:", restored_best.ref.handle, restored_best.score)
    print("原句柄回填后仍指向同一内容:", await restored.read(envelope.ref) == evidence)

    section("15. 全链路轨迹导出")
    sink = MemoryTraceSink()
    record = await TraceExporter(primary, sink, include_payload=False).export()
    print(
        f"trace={record.trace_id} 槽位={len(record.slots)} 版本={record.version_count}"
    )
    for history in record.slots:
        print(
            f"  {history.slot.member}: latest=v{history.latest_version} "
            f"versions={len(history.versions)}"
        )

    section("16. 显式清理")
    await primary.purge()
    print("剩余活跃槽位:", await primary.list_slots())


if __name__ == "__main__":
    asyncio.run(main())
