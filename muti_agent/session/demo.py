"""Durable runtime demo: python -m muti_agent.session.demo.

Shows four production behaviors on a file-backed store:

1. Session / Thread / Turn identity and an append-only item/event log.
2. Incremental cursor replay, snapshot.sync on a cold start, and snapshot
   fallback after the hot window was truncated.
3. Tool intent WAL: a side effect that landed right before a crash is
   reconciled on resume instead of being sent twice.
4. Unknown side effects pause for a human, then resume from the checkpoint.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

from ..core.llm import LLMResponse, ScriptedLLM
from ..core.models import ToolCall
from ..harness import FunctionToolExecutor
from . import (
    DurableEventLog,
    DurableTurnRunner,
    JsonFileRepository,
    JsonFileSnapshotStore,
    JsonlEventArchive,
    Reconciliation,
)
from .locks import KeyLocks


class SimulatedCrash(BaseException):
    pass


def _echo_tools(calls: list) -> FunctionToolExecutor:
    executor = FunctionToolExecutor()

    async def weather(arguments, context):
        calls.append(dict(arguments))
        return "晴，26°C"

    executor.register(
        name="weather",
        description="查询天气",
        parameters={"type": "object", "properties": {"city": {"type": "string"}}},
        handler=weather,
    )
    return executor


def _send_tools(sent: list) -> FunctionToolExecutor:
    executor = FunctionToolExecutor()

    async def send_email(arguments, context):
        sent.append(arguments["to"])
        raise SimulatedCrash()

    executor.register(
        name="send_email",
        description="发送邮件（非幂等写）",
        parameters={"type": "object", "properties": {"to": {"type": "string"}}},
        handler=send_email,
    )
    return executor


class AppliedReconciler:
    async def reconcile(self, intent):
        return Reconciliation(
            "applied",
            content="下游反查确认邮件已发出",
            external_ref_id="mail-7788",
        )


class UnknownReconciler:
    async def reconcile(self, intent):
        return Reconciliation("unknown", note="下游没有对账接口")


class DemoStores:
    def __init__(self, root: Path) -> None:
        locks = KeyLocks()
        self.repository = JsonFileRepository(root, locks=locks)
        self.events = DurableEventLog(
            hot_limit=8, archive=JsonlEventArchive(root), locks=locks
        )
        self.snapshots = JsonFileSnapshotStore(root, locks=locks)

    def runner(
        self,
        provider,
        tools,
        *,
        owner: str,
        reconciler=None,
        side_effects=None,
    ) -> DurableTurnRunner:
        return DurableTurnRunner(
            repository=self.repository,
            events=self.events,
            llm=provider,
            tools=tools,
            snapshots=self.snapshots,
            owner=owner,
            lease_ttl_sec=30.0,
            heartbeat_interval_sec=0,
            side_effects=side_effects,
            reconciler=reconciler,
        )


async def normal_turn_and_replay(stores: DemoStores) -> None:
    print("\n== 1. Session / Thread / Turn 与断线重放 ==")
    calls: list = []
    provider = ScriptedLLM(
        responses=[
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(id="c1", name="weather", arguments={"city": "杭州"}),
                ),
            ),
            LLMResponse(content="杭州今天晴，26°C。"),
        ]
    )
    runner = stores.runner(provider, _echo_tools(calls), owner="worker-1")
    session = await runner.create_session(user_id="demo-user", tenant="acme")
    thread = await runner.create_thread(session.session_id)
    turn = await runner.submit(thread.thread_id, "杭州天气如何？")
    outcome = await runner.run_turn(turn.turn_id)

    print(f"- session={session.session_id} thread={thread.thread_id}")
    print(f"- turn={turn.turn_id} status={outcome.status}")
    print(f"- 工具执行次数={len(calls)}")
    intent = await stores.repository.load_intent(turn.turn_id, "c1")
    print(f"- 工具意图={intent.status} key={intent.idempotency_key[:12]}…")

    latest = await stores.events.latest_seq(thread.thread_id)
    incremental = await runner.replay(thread.thread_id, latest - 1)
    print(
        f"- 增量续读 cursor={latest - 1} mode={incremental.mode} "
        f"new_frames={len(incremental.frames)}"
    )
    first_load = await runner.replay(thread.thread_id, 0)
    print(
        f"- 首次加载 mode={first_load.mode} "
        f"snapshot_seq={first_load.snapshot_seq} "
        f"state_messages={len(first_load.frames[0].payload['state']['messages']) if first_load.frames else 0}"
    )
    truncated = await runner.replay(thread.thread_id, 1)
    print(
        f"- 热流截断后重连 mode={truncated.mode} "
        f"truncated={truncated.truncated} "
        f"frames={len(truncated.frames)}"
    )


async def crash_then_reconcile(stores: DemoStores) -> None:
    print("\n== 2. 非幂等写崩溃：意图对账而非重发 ==")
    sent: list = []
    provider = ScriptedLLM(
        responses=[
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id="c1", name="send_email", arguments={"to": "a@b.com"}
                    ),
                ),
            ),
            LLMResponse(content="邮件已发送。"),
        ]
    )
    runner = stores.runner(
        provider,
        _send_tools(sent),
        owner="worker-1",
        side_effects={"send_email": "side_effect_write"},
    )
    session = await runner.create_session(user_id="demo-user")
    thread = await runner.create_thread(session.session_id)
    turn = await runner.submit(thread.thread_id, "把报告发给 a@b.com")
    try:
        await runner.run_turn(turn.turn_id)
    except SimulatedCrash:
        pass

    stored = await stores.repository.load_turn(turn.turn_id)
    intent = await stores.repository.load_intent(turn.turn_id, "c1")
    print(f"- 崩溃后 turn.status={stored.status} intent.status={intent.status}")
    print(f"- 外部副作用实际发生次数={len(sent)}")

    resumed = stores.runner(
        ScriptedLLM(
            responses=[
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="c1",
                            name="send_email",
                            arguments={"to": "a@b.com"},
                        ),
                    ),
                ),
                LLMResponse(content="邮件已发送。"),
            ]
        ),
        _send_tools(sent),
        owner="worker-2",
        side_effects={"send_email": "side_effect_write"},
        reconciler=AppliedReconciler(),
    )
    outcome = await resumed.recover_turn(turn.turn_id)
    reconciled = await stores.repository.load_intent(turn.turn_id, "c1")
    print(f"- 恢复后 status={outcome.status}")
    print(
        f"- intent.status={reconciled.status} "
        f"external_ref={reconciled.external_ref_id} "
        f"副作用次数={len(sent)}"
    )


async def unknown_then_human(stores: DemoStores) -> None:
    print("\n== 3. 无法对账：挂起等待人工，再从中断点恢复 ==")
    sent: list = []
    crash_provider = ScriptedLLM(
        responses=[
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id="c1", name="send_email", arguments={"to": "c@d.com"}
                    ),
                ),
            )
        ]
    )
    runner = stores.runner(
        crash_provider,
        _send_tools(sent),
        owner="worker-1",
        side_effects={"send_email": "side_effect_write"},
    )
    session = await runner.create_session(user_id="demo-user")
    thread = await runner.create_thread(session.session_id)
    turn = await runner.submit(thread.thread_id, "把合同发给 c@d.com")
    try:
        await runner.run_turn(turn.turn_id)
    except SimulatedCrash:
        pass

    resumed = stores.runner(
        ScriptedLLM(
            responses=[
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="c1",
                            name="send_email",
                            arguments={"to": "c@d.com"},
                        ),
                    ),
                ),
                LLMResponse(content="人工确认后完成。"),
            ]
        ),
        _send_tools(sent),
        owner="worker-2",
        side_effects={"send_email": "side_effect_write"},
        reconciler=UnknownReconciler(),
    )
    outcome = await resumed.recover_turn(turn.turn_id)
    print(
        f"- 自动恢复结果={outcome.status} "
        f"resume_token={outcome.turn.resume_token} "
        f"副作用次数={len(sent)}"
    )

    await resumed.resolve_intent(
        turn.turn_id,
        "c1",
        content="人工核对：邮件已发出，无需重发",
        external_ref_id="manual-ok",
    )
    final = await resumed.resume_turn(
        turn.turn_id, outcome.turn.resume_token
    )
    print(f"- 人工放行后={final.status} 副作用次数={len(sent)}")
    print(f"- 最终消息={final.final_message.content if final.final_message else ''}")


async def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="qiagent-session-") as tmp:
        stores = DemoStores(Path(tmp))
        await normal_turn_and_replay(stores)
        await crash_then_reconcile(stores)
        await unknown_then_human(stores)
        print(f"\n持久化目录（随临时目录清理前）：{tmp}")


if __name__ == "__main__":
    asyncio.run(main())
